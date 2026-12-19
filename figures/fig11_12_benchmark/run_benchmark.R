# Runs the full pliman 4.0 vs. Python benchmark and writes every output used by the
# manuscript (Case Study 6) to the figures/fig11_12_benchmark/ folder:
#   benchmark_times.csv        every iteration, stage and configuration
#   benchmark_stages.csv       median time of each stage
#   benchmark_agreement.csv    agreement of detections/masks between pliman and Python
#   benchmark_class_counts.csv objects per class found by each stack
#   benchmark_info.txt         software and hardware (for the Methods)
#   fig_benchmark.pdf          boxplots (Figure)
#   fig_benchmark_stages.pdf   time per image split into stages, in ms (Figure)
#   benchmark_table.tex        median [IQR] times (Table, \input{} by the manuscript)
#   agreement_table.tex        agreement table (\input{} by the manuscript)
#
# Before running: close other R sessions that use the GPU (4 GB cards) and keep the
# computer plugged in, with no other heavy programs open.
#
#   Rscript D:/pliman4/paper/figures/fig11_12_benchmark/run_benchmark.R

source("D:/pliman4/paper/figures/fig11_12_benchmark/benchmark_pliman_vs_python.R")

res <- benchmark_pliman_vs_python(
  tasks   = c("salient", "detect", "segment"),
  models  = list(salient = "rmbg-1.4",
                 detect  = c("yolo26n", "yolo26x"),
                 segment = c("yolo26n-seg", "yolo26x-seg")),
  devices = c("cpu", "cuda"),
  stacks  = "ultralytics",           # pliman R functions vs. Ultralytics / PyTorch
  img_path = system.file("tmp_images", "farm.jpg", package = "pliman"),
  n = 500,
  warmup = 5
)

save_benchmark_outputs(res)
print(res$times)
