#!/usr/bin/env python3
"""
Python side of the pliman 4.0 vs. Python VIDEO benchmark (called by benchmark_video.R).

Runs the Ultralytics pipeline frame by frame over a video, either with tracking
(model.track, persist=True; --track 1) or detection only (model.predict; --track 0), and
times every stage of every frame:

  decode       cv2.VideoCapture.read()
  preprocess   Ultralytics' own timer (letterbox, tensor, transfer to the device)
  inference    Ultralytics' own timer (the network)
  postprocess  Ultralytics' own timer (selection of detections, rescaling of the boxes
               and, for segmentation models, assembly of the masks)
  tracking     rest of the model.track() / model.predict() call: the tracker update (a
               callback that runs after Ultralytics' post-processing timer, only with
               tracking) and building the Results object
  draw, write  with --time_write 1: annotation (--draw opencv: plain OpenCV, default;
               --draw ultralytics: Results.plot()) and cv2.VideoWriter.write() (mp4v)
  total        decode + the whole call (+ draw + write with --time_write 1)

The first `warmup` frames are tracked once, untimed (model set-up, CUDA kernels); the
tracker is then reset and the video is read again from the first frame. The result is
written as JSON (per-frame arrays) to --json_out.
"""

import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("YOLO_VERBOSE", "False")

import cv2  # noqa: E402
import numpy as np  # noqa: E402


# Colour palette (BGR) for the instances, cycled by detection index
_PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
            (10, 249, 72), (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0),
            (168, 153, 44), (255, 194, 0), (147, 69, 52), (255, 115, 100), (236, 24, 0),
            (255, 56, 132), (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255)]


def draw_opencv(frame, r, alpha=0.4, lwd=2, font_scale=0.6):
    """Annotates the frame in place with plain OpenCV, as pliman does: semi-transparent
    filled masks (no contours), boxes and a "label score" badge per object.

    Masks are drawn from their polygons in frame coordinates (Results.masks.xy), the
    usual fast OpenCV route; boxes and scores are moved to the host once per frame.
    """
    b = r.boxes
    if b is None or len(b) == 0:
        return frame
    xyxy = b.xyxy.cpu().numpy().astype(np.int32)
    conf = b.conf.cpu().numpy()
    cls = b.cls.cpu().numpy().astype(np.int32)
    names = r.names
    cols = [_PALETTE[i % len(_PALETTE)] for i in range(len(xyxy))]
    if r.masks is not None:
        overlay = frame.copy()
        for i, poly in enumerate(r.masks.xy):
            if len(poly) >= 3:
                cv2.fillPoly(overlay, [poly.astype(np.int32)], cols[i])
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0, dst=frame)
    for i, (x1, y1, x2, y2) in enumerate(xyxy):
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), cols[i], lwd, cv2.LINE_AA)
        txt = f"{names[int(cls[i])]} {conf[i]:.2f}"
        (tw, th), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = max(int(y1), th + bl + 2)
        cv2.rectangle(frame, (int(x1), ty - th - bl - 2), (int(x1) + tw + 4, ty), cols[i], -1)
        cv2.putText(frame, txt, (int(x1) + 2, ty - bl), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".pt weights")
    ap.add_argument("--task", default="detect", choices=["detect", "segment"])
    ap.add_argument("--video", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--track", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--json_out", required=True)
    ap.add_argument("--save_video", default="",
                    help="also write the annotated video (Results.plot()) to this .mp4; "
                         "drawing and encoding happen outside the timed intervals, unless "
                         "--time_write 1")
    ap.add_argument("--draw", default="opencv", choices=["opencv", "ultralytics"],
                    help="annotation: plain OpenCV (default; filled masks, boxes, labels) or "
                         "Ultralytics' Results.plot()")
    ap.add_argument("--time_write", type=int, default=0,
                    help="1: drawing (Results.plot()) and encoding (VideoWriter.write()) are "
                         "timed as part of every frame, and release() is reported")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    use_cuda = a.device == "cuda" and torch.cuda.is_available()
    if a.device == "cuda" and not use_cuda:
        raise RuntimeError("CUDA not available in PyTorch")

    def sync():
        if use_cuda:
            torch.cuda.synchronize()

    model = YOLO(a.model, task=a.task)
    # rect=False: square imgsz x imgsz letterbox, as in pliman
    kw = dict(imgsz=a.imgsz, conf=a.conf, device=0 if use_cuda else "cpu", verbose=False,
              rect=False)
    if a.track:
        kw.update(persist=True, tracker=a.tracker)
        call = model.track
    else:
        call = model.predict

    # ---- warm-up (untimed), then reset the tracker and start again from frame 1
    cap = cv2.VideoCapture(a.video)
    for _ in range(a.warmup):
        ok, frame = cap.read()
        if not ok:
            break
        call(frame, **kw)
    cap.release()
    for t in getattr(model.predictor, "trackers", []) or []:
        t.reset()
    try:
        from ultralytics.trackers.basetrack import BaseTrack
        BaseTrack.reset_id()
    except Exception:
        pass

    st = {k: [] for k in ("decode", "preprocess", "inference", "postprocess",
                          "tracking", "draw", "write", "total", "n_tracked")}
    ids = set()
    cap = cv2.VideoCapture(a.video)
    writer = None
    if a.save_video:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    t_start = time.perf_counter()
    n = 0
    while True:
        if a.max_frames and n >= a.max_frames:
            break
        t0 = time.perf_counter()
        ok, frame = cap.read()
        t1 = time.perf_counter()
        if not ok:
            break
        r = call(frame, **kw)[0]
        sync()
        t2 = time.perf_counter()
        sp = r.speed
        call_ms = (t2 - t1) * 1e3
        st["decode"].append(round((t1 - t0) * 1e3, 4))
        st["preprocess"].append(round(sp["preprocess"], 4))
        st["inference"].append(round(sp["inference"], 4))
        st["postprocess"].append(round(sp["postprocess"], 4))
        st["tracking"].append(round(call_ms - sp["preprocess"] - sp["inference"] - sp["postprocess"], 4))
        st["total"].append(round((t2 - t0) * 1e3, 4))
        b = r.boxes
        st["n_tracked"].append(0 if b is None else int(len(b)))
        if b is not None and b.id is not None:
            ids.update(int(v) for v in b.id.cpu().numpy())
        if writer is not None:
            t3 = time.perf_counter()
            img = draw_opencv(frame, r) if a.draw == "opencv" else r.plot()
            t4 = time.perf_counter()
            writer.write(img)
            t5 = time.perf_counter()
            if a.time_write:
                st["draw"].append(round((t4 - t3) * 1e3, 4))
                st["write"].append(round((t5 - t4) * 1e3, 4))
                st["total"][-1] = round((t5 - t0) * 1e3, 4)
        n += 1
    wall = (time.perf_counter() - t_start) * 1e3
    cap.release()
    release_ms = 0.0
    if writer is not None:
        t6 = time.perf_counter()
        writer.release()
        release_ms = (time.perf_counter() - t6) * 1e3

    if not a.time_write:
        del st["draw"], st["write"]
    out = {"times": st, "frames": n, "wall_ms": round(wall, 2), "unique_ids": len(ids),
           "release_ms": round(release_ms, 3),
           "torch": torch.__version__, "cuda": bool(use_cuda)}
    with open(a.json_out, "w") as fh:
        json.dump(out, fh)
    print("OK", n, "frames")


if __name__ == "__main__":
    main()
