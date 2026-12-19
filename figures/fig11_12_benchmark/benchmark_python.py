#!/usr/bin/env python3
"""
Python side of the pliman 4.0 vs. Python benchmark (called by benchmark_pliman_vs_python.R).

Stacks, each run on the same image, model and device as pliman:

* "ort"         : onnxruntime with the SAME .onnx file used by pliman and the same execution
                  provider (CPU or CUDA); pre- and post-processing in NumPy/OpenCV. Because the
                  network runs in the same engine, differences come from the code around it.
* "ultralytics" : Ultralytics PyTorch pipeline (.pt weights). Square 640 x 640 letterbox
                  (rect=False), as in pliman, and full-resolution masks (retina_masks=True).
* "torch"       : RMBG-1.4 in PyTorch (reference implementation), for salient segmentation.

For each stack the script returns, as one JSON object on stdout:
  "times": per-iteration times (ms) of each stage (preprocess, inference, postprocess, total);
  "detections": the result of one extra (untimed) run, for the agreement analysis
                (boxes in original-image pixels, class id, score); and, with --dump_mask,
                a 16-bit PNG label image (0 = background, k = object k) or binary mask.
The image is decoded once, before timing (file I/O excluded).
"""

import argparse
import json
import os
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import cv2  # noqa: E402

STAGES = ("preprocess", "inference", "postprocess", "total")


def letterbox_square(img, size):
    """Ultralytics-style square letterbox: keep aspect ratio, pad with 114 to size x size."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = size - nw, size - nh
    left, top = pad_w // 2, pad_h // 2
    out = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, left, top


def make_session(onnx_path, device, threads):
    if device == "cuda":
        import torch  # noqa: F401  (loads the CUDA 12 / cuDNN 9 DLLs shipped with PyTorch)
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads > 0:
        so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, so, providers=prov)
    if device == "cuda" and "CUDAExecutionProvider" not in sess.get_providers():
        raise RuntimeError("CUDAExecutionProvider not available in onnxruntime")
    return sess


def time_loop(run_once, n, warmup):
    """run_once() -> (pre, infer, post, result). Returns per-stage lists and the last result."""
    for _ in range(warmup):
        run_once()
    times = {s: [] for s in STAGES}
    res = None
    for _ in range(n):
        a, b, c, res = run_once()
        times["preprocess"].append(round(a, 4))
        times["inference"].append(round(b, 4))
        times["postprocess"].append(round(c, 4))
        times["total"].append(round(a + b + c, 4))
    return times, res


def dets_json(boxes, cls, score):
    return {"xmin": [round(float(v), 2) for v in boxes[:, 0]],
            "ymin": [round(float(v), 2) for v in boxes[:, 1]],
            "xmax": [round(float(v), 2) for v in boxes[:, 2]],
            "ymax": [round(float(v), 2) for v in boxes[:, 3]],
            "class_id": [int(v) for v in cls], "score": [round(float(v), 4) for v in score]}


# ----------------------------------------------------------------------------- ORT: YOLO
def ort_yolo(onnx_path, img, task, device, threads, n, warmup, conf=0.25, size=640):
    sess = make_session(onnx_path, device, threads)
    in_name = sess.get_inputs()[0].name
    H, W = img.shape[:2]

    def run_once():
        t0 = time.perf_counter()
        lb, r, px, py = letterbox_square(img, size)
        x = np.ascontiguousarray(lb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        t1 = time.perf_counter()
        outs = sess.run(None, {in_name: x})
        t2 = time.perf_counter()
        out0 = outs[0][0]
        if out0.shape[0] == 300 and out0.shape[1] in (6, 38):
            # end-to-end export (NMS inside the model): [300, x1 y1 x2 y2 score class (+32)]
            det = out0[out0[:, 4] >= conf]
            boxes, score, cls = det[:, :4].copy(), det[:, 4], det[:, 5].astype(int)
            coef_start = 6
        else:
            # raw head [4 + n_classes (+32), 8400]: decode, then class-aware NMS
            pred = out0.T
            n_cls = pred.shape[1] - 4 - (32 if task == "segment" else 0)
            cs = pred[:, 4:4 + n_cls]
            cls = cs.argmax(1)
            score = cs[np.arange(cs.shape[0]), cls]
            keep = score >= conf
            pred, cls, score = pred[keep], cls[keep], score[keep]
            xywh = pred[:, :4]
            boxes = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                              xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)
            idx = cv2.dnn.NMSBoxesBatched(
                [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes],
                score.tolist(), cls.tolist(), conf, 0.45)
            idx = np.asarray(idx, dtype=int).reshape(-1)
            det, boxes, score, cls = pred[idx], boxes[idx], score[idx], cls[idx]
            coef_start = 4 + n_cls
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) / r).clip(0, W)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) / r).clip(0, H)
        labels = None
        if task == "segment" and len(outs) > 1:
            labels = np.zeros((H, W), dtype=np.uint16)   # one label image, as in pliman
            if det.shape[0] > 0:
                proto = outs[1][0]                         # [32, 160, 160]
                c, ph, pw = proto.shape
                m = 1.0 / (1.0 + np.exp(-(det[:, coef_start:coef_start + c] @ proto.reshape(c, -1))))
                m = m.reshape(-1, ph, pw)
                s = ph / size                              # remove the letterbox padding
                m = m[:, int(py * s):int(round((size - py) * s)), int(px * s):int(round((size - px) * s))]
                for k in range(m.shape[0]):
                    mk = cv2.resize(m[k], (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
                    x1, y1, x2, y2 = boxes[k].astype(int)
                    crop = np.zeros_like(mk)
                    crop[y1:y2, x1:x2] = mk[y1:y2, x1:x2]
                    labels[crop & (labels == 0)] = k + 1
        t3 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (boxes, cls, score, labels)

    times, (boxes, cls, score, labels) = time_loop(run_once, n, warmup)
    return times, dets_json(boxes, cls, score), labels


# ----------------------------------------------------------------------- Ultralytics: YOLO
def ultra_yolo(pt_path, img_rgb, task, device, threads, n, warmup, conf=0.25, size=640):
    import torch
    from ultralytics import YOLO
    if threads > 0:
        torch.set_num_threads(threads)
    use_cuda = device == "cuda" and torch.cuda.is_available()
    model = YOLO(pt_path, task="segment" if task == "segment" else "detect")
    bgr = np.ascontiguousarray(img_rgb[:, :, ::-1])   # Ultralytics expects BGR arrays
    kw = dict(imgsz=size, conf=conf, device=0 if use_cuda else "cpu", verbose=False, rect=False)
    if task == "segment":
        kw["retina_masks"] = True                     # full-resolution masks, as pliman

    def run_once():
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = model.predict(bgr, **kw)[0]
        if use_cuda:
            torch.cuda.synchronize()
        tot = (time.perf_counter() - t0) * 1e3
        sp = r.speed
        # Ultralytics times its own stages; the remainder (Python overhead) goes to postprocess
        post = tot - sp["preprocess"] - sp["inference"]
        return sp["preprocess"], sp["inference"], post, r

    times, r = time_loop(run_once, n, warmup)
    b = r.boxes
    boxes = b.xyxy.cpu().numpy() if b is not None else np.zeros((0, 4))
    cls = b.cls.cpu().numpy().astype(int) if b is not None else np.zeros(0, int)
    score = b.conf.cpu().numpy() if b is not None else np.zeros(0)
    labels = None
    if task == "segment":
        H, W = img_rgb.shape[:2]
        labels = np.zeros((H, W), dtype=np.uint16)
        if r.masks is not None:
            md = r.masks.data.cpu().numpy() > 0.5
            if md.shape[1:] != (H, W):
                md = np.stack([cv2.resize(m.astype(np.uint8), (W, H)) > 0 for m in md])
            for k in range(md.shape[0]):
                labels[md[k] & (labels == 0)] = k + 1
    return times, dets_json(boxes, cls, score), labels


# ------------------------------------------------------------------- salient (RMBG-1.4)
def salient_pre(img):
    x = cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = x - 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def salient_post(pred, H, W):
    # Same post-processing as pliman: the network output (a probability map) is resized to
    # the original image and thresholded at 0.5; all foreground regions are kept.
    pred = np.squeeze(pred).astype(np.float32)
    if pred.min() < 0 or pred.max() > 1:
        pred = 1.0 / (1.0 + np.exp(-pred))
    return cv2.resize(pred, (W, H), interpolation=cv2.INTER_LINEAR) >= 0.5


def ort_salient(onnx_path, img, device, threads, n, warmup):
    sess = make_session(onnx_path, device, threads)
    in_name = sess.get_inputs()[0].name
    H, W = img.shape[:2]

    def run_once():
        t0 = time.perf_counter(); x = salient_pre(img)
        t1 = time.perf_counter(); out = sess.run(None, {in_name: x})[0]
        t2 = time.perf_counter(); mask = salient_post(out, H, W)
        t3 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, mask

    times, mask = time_loop(run_once, n, warmup)
    return times, None, mask.astype(np.uint16)


def torch_salient(img, device, threads, n, warmup):
    import torch
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    if threads > 0:
        torch.set_num_threads(threads)
    use_cuda = device == "cuda" and torch.cuda.is_available()
    dev = torch.device("cuda:0" if use_cuda else "cpu")
    cls = get_class_from_dynamic_module("briarmbg.BriaRMBG", "briaai/RMBG-1.4")
    model = cls()
    model.load_state_dict(load_file(hf_hub_download("briaai/RMBG-1.4", "model.safetensors")))
    model.eval().to(dev)
    H, W = img.shape[:2]

    def sync():
        if use_cuda:
            torch.cuda.synchronize()

    @torch.inference_mode()
    def run_once():
        t0 = time.perf_counter()
        x = torch.from_numpy(salient_pre(img)).to(dev)
        sync(); t1 = time.perf_counter()
        out = model(x)[0][0]
        sync(); t2 = time.perf_counter()
        mask = salient_post(out.cpu().numpy(), H, W)
        t3 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, mask

    times, mask = time_loop(run_once, n, warmup)
    return times, None, mask.astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["salient", "detect", "segment"])
    ap.add_argument("--stack", required=True, choices=["ort", "ultralytics", "torch"])
    ap.add_argument("--model", required=True, help=".onnx (ort) or .pt (ultralytics) file")
    ap.add_argument("--image", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--dump_mask", default="", help="write the label image / mask to this PNG")
    ap.add_argument("--json_out", default="",
                    help="also write the JSON result to this file (stdout lines may be split by the caller)")
    a = ap.parse_args()

    img = cv2.cvtColor(cv2.imread(a.image, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    if a.task == "salient":
        f = ort_salient if a.stack == "ort" else torch_salient
        times, dets, mask = (f(a.model, img, a.device, a.threads, a.n, a.warmup) if a.stack == "ort"
                             else f(img, a.device, a.threads, a.n, a.warmup))
    elif a.stack == "ort":
        times, dets, mask = ort_yolo(a.model, img, a.task, a.device, a.threads, a.n, a.warmup)
    else:
        times, dets, mask = ultra_yolo(a.model, img, a.task, a.device, a.threads, a.n, a.warmup)

    if a.dump_mask and mask is not None:
        cv2.imwrite(a.dump_mask, mask.astype(np.uint16))
    result = json.dumps({"times": times, "detections": dets})
    if a.json_out:
        with open(a.json_out, "w") as fh:
            fh.write(result)
    print(result)


if __name__ == "__main__":
    main()
