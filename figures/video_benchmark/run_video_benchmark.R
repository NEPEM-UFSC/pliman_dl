# Runs the pliman 4.0 vs. Python (Ultralytics) VIDEO benchmark and writes every output
# used by the manuscript to the figures/video_benchmark/ folder:
#   video_benchmark_results.rds  everything (per-frame times, stage means, runs, info)
#   video_benchmark_frames.csv   time of every frame of every run
#   video_benchmark_runs.csv     one row per run (frames, mean, median, FPS)
#   video_benchmark_stages.csv   mean time per frame of each stage
#   video_benchmark_info.txt     software and hardware (for the Methods)
#   fig_video_benchmark.pdf/.png time per frame split into stages (Figure)
#   video_benchmark_table.tex    stages, mean, median [IQR] and FPS (Table)
#
# Design: toras.mp4 (719 frames, 1920 x 1080), two custom models trained on log ends:
# "wood_log_model" (detection, YOLO26m) and "wood_log_seg_model" (instance segmentation);
# ONNX in pliman, best.pt in Ultralytics, 640 x 640 input. Conditions (video_bench_plan()):
#   GPU (CUDA): detection and segmentation, with tracking (pliman "ocsort_byte" vs.
#               Ultralytics ByteTrack) and without, whole video;
#   CPU:        the same four conditions, first 240 frames (the network takes ~0.45-0.8 s
#               per frame on both sides, so the whole video would add hours).
# With the segmentation model pliman builds the masks of every frame, as Ultralytics does.
# No drawing, encoding or display. Runs alternate between the two sides.
#
# Before running: install the current pliman, restart R, close other R sessions that use
# the GPU (4 GB cards), keep the computer plugged in, with no other heavy programs open.

source("D:/pliman4/paper/figures/video_benchmark/benchmark_video.R")

# ---------------------------------------------------------------- 1. quick test
# 1 run per side, few frames; outputs are written to this folder with the prefix "test_"
# (test_video_benchmark_*, fig_test_video_benchmark.pdf/.png), so the final files are not
# touched. A few minutes.
vb <- benchmark_video(runs = 3L, max_frames = 100L)
save_video_benchmark_outputs(vb)    # grava video_benchmark_* e fig_video_benchmark.pdf/.png
print(vb$runs)
SA
print(plot_video_stages(vb, file = "fig_video_benchmark.pdf"))


# ---------------------------------------------------------------- 2. real benchmark
# GPU: whole video, 4 conditions; CPU: 240 frames, 4 conditions; 3 runs per side.
# About 1 h 30 min (GPU ~25 min, CPU ~65 min). Run after the test looks right.
# Smaller CPU part: plan = video_bench_plan(cpu_frames = 120L) (about 1 h).
# For GPU only: plan = video_bench_plan(cpu = FALSE).
#
# vb <- benchmark_video(runs = 3L)
# save_video_benchmark_outputs(vb)
# print(vb$runs)

# ---------------------------------------------------------------- 2b. end-to-end (writing)
# Decoding -> inference -> post-processing -> writing the annotated video (drawing +
# encoding), no tracking, detection and segmentation models, CPU and GPU. Each side uses
# its own writer: pliman the native encoder (Media Foundation, H.264 on Windows); Python
# annotates with plain OpenCV (filled masks with alpha 0.4 from Results.masks.xy, boxes,
# "label score" badges, as pliman draws) and encodes with cv2.VideoWriter ("mp4v").
# py_draw = "ultralytics" uses Results.plot() instead (much slower with masks: ~0.9 s per
# frame on the GPU), e.g. as a sensitivity analysis.
# Outputs: video_write_benchmark_* and fig_video_write_benchmark.pdf/.png (CPU/GPU in rows,
# detection/segmentation in columns).
# Quick test:
vbw_test <- benchmark_video(runs = 1L, max_frames = 30L, plan = video_write_plan(cpu_frames = 15L))
save_video_benchmark_outputs(vbw_test, prefix = "test_video_write_benchmark")
plot_video_write_stages(vb, file = "t.pdf")
# Real run: GPU whole video, CPU 240 frames, 3 runs per side. About 45 min (GPU ~13 min,
# CPU ~30 min); video_write_plan(cpu_frames = 120L) halves the CPU part.
# vbw <- benchmark_video(runs = 3L, plan = video_write_plan())
# save_video_benchmark_outputs(vbw)

# ---------------------------------------------------------------- 3. annotated videos
# Untimed. Same settings as the benchmark, on the GPU, written to figures/video_benchmark/video_compare/:
# pliman_detect.mp4, pliman_track.mp4, python_detect.mp4, python_track.mp4 and, for the
# segmentation model, the same names with the prefix seg_.
# For the test, max_frames = 60; use max_frames = NULL for the whole video.
vids <- annotate_video_both(max_frames = 60L)
vids_seg <- annotate_video_both(model = "wood_log_seg_model", task = "segment", max_frames = 60L)
str(vids); str(vids_seg)
