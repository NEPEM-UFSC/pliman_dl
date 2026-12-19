# Video benchmark: pliman 4.0 vs. Ultralytics on the same video, model and hardware.
#
# Both sides run a detection or an instance segmentation model, with or without
# multi-object tracking, frame by frame over the video, without drawing, encoding or
# displaying frames, and every stage of every frame is timed. The conditions (task,
# device, tracking, number of frames) are rows of `plan` (see video_bench_plan()).
# With a segmentation model, pliman builds the masks of every frame
# (options(pliman.video_compute_masks = TRUE)), as Ultralytics does.
#
#   pliman  video_detect_dl(track = TRUE), default tracker ("ocsort_byte").
#           tracking comes from the function's own stage timer ($timings); decoding
#           (read_native_video_frame_cpp()) is timed for every frame through trace(), and
#           pre-processing and inference are read, for every frame,
#           from the C++ kernel (run_yolo_cpp()) through trace(), in the same run, and
#           post-processing is the rest of the kernel call. The R layer is the rest of
#           the time of each frame (output tables, loop bookkeeping).
#   Python  Ultralytics model.track(persist = TRUE, tracker = "bytetrack.yaml") on frames
#           read with OpenCV (benchmark_video_python.py).
#
# Same network on both sides (ONNX export in pliman, original .pt in Ultralytics), square
# 640 x 640 letterbox, network confidence 0.1 and tracking threshold 0.25 (the defaults
# of Ultralytics' model.track(); pliman runs the network at 0.1 when the tracker uses
# low-score detections). Runs alternate between the two sides (P, Y, Y, P, P, Y) so that
# drifts in the speed of the computer do not favour either side.
#
#   source("figures/video_benchmark/benchmark_video.R")   # from the book root
#   vb <- benchmark_video()
#   save_video_benchmark_outputs(vb)

suppressPackageStartupMessages(library(pliman))
source("figures/fig11_12_benchmark/benchmark_pliman_vs_python.R")

.vb_rec <- new.env()

.vb_trace_on <- function() {
  ns <- asNamespace("pliman")
  suppressMessages(trace("run_yolo_cpp", where = ns, print = FALSE,
    tracer = quote(.vb_rec$t0 <- pliman:::pliman_clock_ms_cpp()),
    exit = quote({
      .vb_t1 <- pliman:::pliman_clock_ms_cpp()
      .vb_r <- returnValue()
      .vb_k <- length(.vb_rec$end) + 1L
      .vb_rec$end[.vb_k] <- .vb_t1
      .vb_rec$kernel[.vb_k] <- .vb_t1 - .vb_rec$t0
      .vb_tm <- .vb_r$timing_ms
      .vb_rec$pre[.vb_k] <- .vb_tm[["session"]] + .vb_tm[["preprocess"]]
      .vb_rec$inf[.vb_k] <- .vb_tm[["inference"]]
      .vb_rec$ndet[.vb_k] <- nrow(.vb_r$boxes)
      # width of the input: the 64 x 64 blank warm-up call of video_detect_dl() is dropped later
      .vb_rec$w[.vb_k] <- orig_w
    })))
  # decoding of every frame (the first read also opens the stream, ~140 ms, so the total
  # of $timings divided by the frames would inflate the mean of short runs)
  suppressMessages(trace("read_native_video_frame_cpp", where = ns, print = FALSE,
    tracer = quote(.vb_rec$d0 <- pliman:::pliman_clock_ms_cpp()),
    exit = quote(.vb_rec$dec[length(.vb_rec$dec) + 1L] <- pliman:::pliman_clock_ms_cpp() - .vb_rec$d0)))
  # drawing, encoding of every frame and closing the writer (flushes the encoder)
  for (fn in c("draw_yolo_detections_bgr_cpp", "write_native_video_frame_cpp",
               "close_native_video_writer_cpp")) {
    slot <- c(draw_yolo_detections_bgr_cpp = "draw", write_native_video_frame_cpp = "write",
              close_native_video_writer_cpp = "close")[[fn]]
    suppressMessages(trace(fn, where = ns, print = FALSE,
      tracer = bquote(.vb_rec[[.(paste0(slot, "0"))]] <- pliman:::pliman_clock_ms_cpp()),
      exit = bquote(.vb_rec[[.(slot)]] <- c(.vb_rec[[.(slot)]],
                    pliman:::pliman_clock_ms_cpp() - .vb_rec[[.(paste0(slot, "0"))]]))))
  }
}
.vb_trace_off <- function() {
  suppressMessages(untrace("run_yolo_cpp", where = asNamespace("pliman")))
  for (fn in c("read_native_video_frame_cpp", "draw_yolo_detections_bgr_cpp",
               "write_native_video_frame_cpp", "close_native_video_writer_cpp")) {
    suppressMessages(untrace(fn, where = asNamespace("pliman")))
  }
}
.vb_reset <- function() {
  for (v in c("end", "kernel", "pre", "inf", "ndet", "w", "dec", "draw", "write", "close")) assign(v, numeric(0), envir = .vb_rec)
}

.vb_run_pliman <- function(video, model_file, device, conf, tracker, warmup, max_frames = NULL,
                           track = TRUE, write = FALSE) {
  engine <- if (device == "cpu") "cpu" else "gpu"
  # segmentation models: build the masks of every frame even though nothing is drawn
  op <- options(pliman.video_compute_masks = TRUE)
  on.exit(options(op), add = TRUE)
  args <- list(video = video, model = model_file, conf_threshold = conf, track = track,
               show = FALSE, save_video = FALSE, return_data = TRUE,
               verbose = FALSE, telemetry = "none", engine = engine)
  # `tracker` turns tracking on, so it is passed only when tracking
  if (track) args$tracker <- tracker
  # write = TRUE: draw boxes (and masks) on every frame and encode the annotated video
  if (write) {
    out_mp4 <- tempfile(fileext = ".mp4")
    on.exit(unlink(out_mp4), add = TRUE)
    args$save_video <- TRUE
    args$output <- out_mp4
    args$show_id <- track
  }
  invisible(do.call(video_detect_dl, c(args, list(max_frames = warmup))))   # untimed
  if (!is.null(max_frames)) args$max_frames <- max_frames
  .vb_reset()
  .vb_trace_on()
  on.exit(.vb_trace_off(), add = TRUE)
  t0 <- pliman:::pliman_clock_ms_cpp()
  res <- do.call(video_detect_dl, args)
  wall <- pliman:::pliman_clock_ms_cpp() - t0
  tm <- res$timings
  per <- function(s) tm$seconds[tm$stage == s] * 1000
  # keep only the calls on video frames (drop the blank warm-up inference, 64 px wide)
  keep <- .vb_rec$w > 64
  for (v in c("end", "kernel", "pre", "inf", "ndet")) assign(v, .vb_rec[[v]][keep], envir = .vb_rec)
  nf <- length(.vb_rec$end)
  # time from one frame to the next, from frame 3 on: the first interval also holds the
  # set-up done once on the first pass of the loop (frames 1-2 are dropped on both sides;
  # diff() gives the times of frames 2..n, so its first value is dropped)
  frame_ms <- diff(.vb_rec$end)[-1]
  post <- .vb_rec$kernel - .vb_rec$pre - .vb_rec$inf
  # stage means per frame; the R layer is the rest of the mean frame time
  k <- -(1:2)                                        # frames 1-2 dropped, as frame_ms
  dec <- .vb_rec$dec[seq_len(min(nf, length(.vb_rec$dec)))]   # one read per frame
  st <- c(decode = mean(dec[k]), preprocess = mean(.vb_rec$pre[k]),
          inference = mean(.vb_rec$inf[k]), postprocess = mean(post[k]),
          tracking = if (track) per("track") / nf else 0)
  flush <- 0
  if (write) {
    st["draw"] <- mean(.vb_rec$draw[seq_len(nf)][k])
    st["write"] <- mean(.vb_rec$write[seq_len(nf)][k])
    # closing the writer flushes the encoder once: spread over the frames
    flush <- sum(.vb_rec$close) / nf
  } else {
    st[c("draw", "write")] <- 0
  }
  st["rlayer"] <- mean(frame_ms) - sum(st)
  st["write"] <- st["write"] + flush
  list(frame_ms = frame_ms + flush, stages = st, frames = nf, wall_ms = wall,
       counted = if (track) length(unique(res$detections$id)) else NA_integer_, timings = tm,
       ndet = mean(.vb_rec$ndet))
}

.vb_run_python <- function(py, py_script, video, pt_file, device, warmup, tracker_yaml,
                           max_frames = NULL, track = TRUE, conf = 0.25, task = "detect",
                           write = FALSE, draw = "opencv") {
  json <- tempfile(fileext = ".json")
  out_mp4 <- tempfile(fileext = ".mp4")
  on.exit(unlink(out_mp4), add = TRUE)
  args <- c(shQuote(py_script), "--model", shQuote(pt_file), "--video", shQuote(video),
            "--device", device, "--task", task,
            "--tracker", tracker_yaml, "--track", as.integer(track),
            # model.track() runs the network at 0.1 (low-score pass); detection alone at conf
            "--conf", if (track) "0.1" else conf,
            "--imgsz", "640", "--warmup", warmup, "--json_out", shQuote(json),
            if (!is.null(max_frames)) c("--max_frames", max_frames),
            if (write) c("--save_video", shQuote(out_mp4), "--time_write", "1", "--draw", draw))
  out <- suppressWarnings(system2(py, args, stdout = TRUE, stderr = TRUE))
  if (!file.exists(json)) cli::cli_abort(c("Python run failed:", utils::tail(out, 5)))
  d <- jsonlite::fromJSON(json)
  t <- d$times
  flush <- if (write) d$release_ms / d$frames else 0  # release() spread over the frames
  frame_ms <- t$total[-(1:2)] + flush                 # frames 1-2 dropped, as in pliman
  m <- function(x) mean(x[-(1:2)])
  # without tracking, the rest of the call (building the Results object) is part of the
  # post-processing; with tracking it holds the tracker update
  rest <- m(t$tracking)
  st <- c(decode = m(t$decode), preprocess = m(t$preprocess), inference = m(t$inference),
          postprocess = m(t$postprocess) + if (track) 0 else rest,
          tracking = if (track) rest else 0,
          draw = if (write) m(t$draw) else 0, write = if (write) m(t$write) + flush else 0,
          rlayer = 0)
  list(frame_ms = frame_ms, stages = st, frames = d$frames, wall_ms = d$wall_ms,
       counted = if (track) d$unique_ids else NA_integer_, ndet = mean(t$n_tracked))
}

# Conditions of the benchmark, one row each: task ("detect", "segment"), device ("cuda",
# "cpu"), tracking (TRUE/FALSE) and frames (NA = whole video).
#   default: both models, with and without tracking, on the GPU over the whole video and
#   on the CPU over the first `cpu_frames` frames (on the CPU the network takes ~0.45-0.8 s
#   per frame on both sides, so the whole video would add hours without changing the
#   comparison). A smaller CPU grid: e.g. cpu_tasks = "segment", cpu_tracks = TRUE.
video_bench_plan <- function(tasks = c("detect", "segment"), gpu_tracks = c(TRUE, FALSE),
                             cpu = TRUE, cpu_tasks = c("detect", "segment"),
                             cpu_tracks = c(TRUE, FALSE), cpu_frames = 240L) {
  g <- expand.grid(task = tasks, device = "cuda", track = gpu_tracks, frames = NA_integer_,
                   stringsAsFactors = FALSE)
  if (isTRUE(cpu)) {
    g <- rbind(g, expand.grid(task = cpu_tasks, device = "cpu", track = cpu_tracks,
                              frames = as.integer(cpu_frames), stringsAsFactors = FALSE))
  }
  g$write <- FALSE
  g
}

# Plan of the end-to-end benchmark (Figure: decoding -> inference -> post-processing ->
# writing): both models on the CPU and the GPU, without tracking, drawing and encoding the
# annotated video on both sides. GPU over the whole video, CPU over `cpu_frames` frames.
video_write_plan <- function(tasks = c("detect", "segment"), devices = c("cuda", "cpu"),
                             track = FALSE, cpu_frames = 240L) {
  g <- expand.grid(task = tasks, device = devices, track = track, stringsAsFactors = FALSE)
  g$frames <- ifelse(g$device == "cpu", as.integer(cpu_frames), NA_integer_)
  g$write <- TRUE
  g
}

benchmark_video <- function(
    video = file.path(Sys.getenv("PLIMANDL_DATA", "data"), "toras.mp4"),
    models = c(detect = "wood_log_model", segment = "wood_log_seg_model"),
    plan = video_bench_plan(),
    workdir = Sys.getenv("PLIMANDL_DATA", "data"),
    tracker = "ocsort_byte",
    tracker_yaml = "bytetrack.yaml",
    conf = 0.25,
    runs = 3L,
    # more warm-up frames than min_frames (20), so that the first confirmation of a
    # track, which loads R code once per session, happens before timing
    warmup = 30L,
    max_frames = NULL,        # caps every row of `plan` (quick tests)
    # annotation on the Python side when writing: plain OpenCV (default, filled masks with
    # alpha 0.4, boxes, "label score" badges, as pliman draws) or "ultralytics" (Results.plot())
    py_draw = c("opencv", "ultralytics"),
    python_bin = NULL,
    py_script = "figures/video_benchmark/benchmark_video_python.py") {

  # yolo_results() looks for "<model>" (the training results folder) in the working
  # directory, as when the model was trained from the data folder
  py_draw <- match.arg(py_draw)
  old_wd <- setwd(workdir)
  on.exit(setwd(old_wd), add = TRUE)
  plan <- plan[plan$task %in% names(models), , drop = FALSE]
  if (is.null(plan$write)) plan$write <- FALSE
  files <- lapply(names(models), function(tk) {
    mf <- normalizePath(yolo_results(models[[tk]])$model_file, winslash = "/")
    pt <- sub("\\.onnx$", ".pt", mf)
    if (!file.exists(pt)) cli::cli_abort("No .pt next to {.path {mf}}.")
    list(onnx = mf, pt = pt)
  })
  names(files) <- names(models)
  py <- .bench_python(python_bin)
  if (!nzchar(py)) cli::cli_abort("No Python with torch, ultralytics and cv2 found.")
  torch_lib <- .torch_lib_dir(py)

  info <- list(
    video = basename(video),
    model = vapply(files, `[[`, "", "onnx"), runs = runs, warmup = warmup, tracker = tracker,
    tracker_python = tracker_yaml, py_draw = py_draw,
    R = R.version.string, pliman = as.character(utils::packageVersion("pliman")),
    python = .python_versions(py),
    cpu = tryCatch(trimws(system2("powershell", c("-NoProfile", "-Command",
      shQuote("(Get-CimInstance Win32_Processor | Select -First 1).Name")), stdout = TRUE)[1]),
      error = function(e) NA_character_),
    gpu = tryCatch({ g <- pliman_gpu_info(); g$name[order(!g$is_dedicated, -g$vram_mb)][1] },
                   error = function(e) NA_character_),
    os = utils::sessionInfo()$running, plan = plan)
  cli::cli_h1("Video benchmark: pliman vs. Python (PyTorch)")
  cli::cli_alert_info("{info$video} | {nrow(plan)} condition{?s} | {runs} runs per side")

  order_ <- rep(c("pliman", "Python", "Python", "pliman"), length.out = 2L * runs)
  frames <- list(); stages <- list(); runs_tab <- list()
  # GPU rows first, so that the CUDA provider is set once
  plan <- plan[order(plan$device != "cuda"), , drop = FALSE]
  cur_dev <- ""
  for (pi in seq_len(nrow(plan))) {
    tk <- plan$task[pi]; dev <- plan$device[pi]; trk <- plan$track[pi]
    wr <- isTRUE(plan$write[pi])
    mf <- files[[tk]]$onnx; pt <- files[[tk]]$pt
    nfr <- plan$frames[pi]
    nfr <- if (is.na(nfr)) max_frames else if (is.null(max_frames)) nfr else min(nfr, max_frames)
    if (dev != cur_dev) {
      pliman_clear_sessions()
      if (dev == "cuda") pliman_gpu_provider("cuda", cuda_path = torch_lib) else pliman_gpu_provider("auto")
      cur_dev <- dev
    }
    rr <- c(pliman = 0L, Python = 0L)
    for (side in order_) {
      rr[side] <- rr[side] + 1L
      cli::cli_progress_step("{tk} | {toupper(dev)} | track = {trk} | {side} | run {rr[side]}")
      r <- if (side == "pliman") {
        .vb_run_pliman(video, mf, dev, conf, tracker, warmup, nfr, track = trk, write = wr)
      } else {
        pliman_clear_sessions(); gc(verbose = FALSE)
        .vb_run_python(py, py_script, video, pt, dev, warmup, tracker_yaml, nfr,
                       track = trk, conf = conf, task = tk, write = wr, draw = py_draw)
      }
      key <- data.frame(task = tk, device = dev, track = trk, write = wr, side = side,
                        run = rr[side])
      frames[[length(frames) + 1L]] <- cbind(key, frame = seq_along(r$frame_ms) + 2L,
                                             ms = unname(r$frame_ms), row.names = NULL)
      stages[[length(stages) + 1L]] <- cbind(key, stage = names(r$stages),
                                             ms = unname(r$stages), row.names = NULL)
      runs_tab[[length(runs_tab) + 1L]] <- cbind(key,
        frames = r$frames, wall_s = r$wall_ms / 1000, mean_ms = mean(r$frame_ms),
        median_ms = stats::median(r$frame_ms), fps = 1000 / mean(r$frame_ms),
        ids = r$counted, boxes_per_frame = r$ndet, row.names = NULL)
    }
  }
  pliman_clear_sessions()
  pliman_gpu_provider("auto")
  rt <- do.call(rbind, runs_tab)
  info$video <- sprintf("%s (frames per run: %s; frames 1-2 not timed)", info$video,
                        paste(sort(unique(rt$frames)), collapse = ", "))
  list(frames = do.call(rbind, frames), stages = do.call(rbind, stages),
       runs = rt, info = info)
}

# ------------------------------------------------------------------ outputs
.vb_stage_lab <- c(decode = "Decoding", preprocess = "Pre-processing", inference = "Inference",
                   postprocess = "Post-processing", tracking = "Tracking",
                   draw = "Drawing", write = "Writing (encoding)",
                   rlayer = "R layer (output tables)")
.vb_stage_cols <- c("Decoding" = "#8AB17D", "Pre-processing" = "#3A7FC1", "Inference" = "#C4C4C4",
                    "Post-processing" = "#E0892B", "Tracking" = "#D1495B",
                    "Drawing" = "#F2C14E", "Writing (encoding)" = "#2A9D8F",
                    "Writing (drawing + encoding)" = "#2A9D8F",
                    "R layer (output tables)" = "#6A3D9A")

# mean time per frame of each stage (over all runs), per device and side
video_stage_table <- function(vb) {
  a <- stats::aggregate(ms ~ task + device + track + side + stage, vb$stages, mean)
  a$stage <- factor(a$stage, levels = names(.vb_stage_lab))
  a[order(a$task, a$device, -a$track, a$side, a$stage), ]
}

# per-frame totals pooled over runs: mean, median [IQR], frames per second
video_time_table <- function(vb) {
  d <- vb$frames
  k <- unique(d[, c("task", "device", "track", "side")])
  out <- do.call(rbind, lapply(seq_len(nrow(k)), function(i) {
    sel <- function(x) x$task == k$task[i] & x$device == k$device[i] & x$track == k$track[i] &
      x$side == k$side[i]
    x <- d$ms[sel(d)]
    q <- stats::quantile(x, c(0.25, 0.5, 0.75))
    rm <- vb$runs[sel(vb$runs), ]
    data.frame(task = k$task[i], device = k$device[i], track = k$track[i], side = k$side[i],
               frames = length(x),
               mean = mean(x), median = q[[2]], q1 = q[[1]], q3 = q[[3]],
               fps = 1000 / mean(x), run_means = paste(sprintf("%.1f", rm$mean_ms), collapse = ", "))
  }))
  out[order(out$task, match(out$device, c("cuda", "cpu")), -out$track, out$side), ]
}

# CPU and GPU in rows (one y scale per row, shared by all its panels, so that the
# conditions of a device can be compared directly); task and tracking in columns.
plot_video_stages <- function(vb, file = NULL, width = 7.2, height = 4.5) {
  d <- video_stage_table(vb)
  d <- d[d$ms != 0, ]
  d$stage <- factor(.vb_stage_lab[as.character(d$stage)], levels = rev(.vb_stage_lab))
  d$device <- factor(.dev_lab[d$device], levels = .dev_lab[c("cpu", "cuda")])
  d$task <- factor(ifelse(d$task == "segment", "Instance segmentation", "Detection"),
                   levels = c("Detection", "Instance segmentation"))
  d$side <- factor(ifelse(d$side == "pliman", "pliman", "Python\n(PyTorch)"),
                   levels = c("pliman", "Python\n(PyTorch)"))
  d$track <- factor(ifelse(d$track, "With tracking", "No tracking"),
                    levels = c("No tracking", "With tracking"))
  tot <- stats::aggregate(ms ~ task + device + track + side, d, sum)
  tot$lab <- sprintf("%.0f ms\n(%.1f fps)", tot$ms, 1000 / tot$ms)
  p <- ggplot2::ggplot(d, ggplot2::aes(x = side, y = ms, fill = stage)) +
    ggplot2::geom_col(width = 0.62, colour = "white", linewidth = 0.25) +
    ggplot2::geom_text(data = tot, ggplot2::aes(x = side, y = ms, label = lab),
                       inherit.aes = FALSE, vjust = -0.25, size = 2.4, colour = "grey15",
                       lineheight = 0.9) +
    ggh4x::facet_nested(device ~ task + track, scales = "free_y") +
    ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = c(0, 0.16))) +
    ggplot2::scale_fill_manual(values = .vb_stage_cols, name = NULL,
                               breaks = unname(.vb_stage_lab)) +
    ggplot2::labs(x = NULL, y = "Time per frame (ms; mean over frames and runs)") +
    ggplot2::theme_bw(base_size = 8) +
    ggplot2::theme(legend.position = "bottom",
                   legend.key.size = ggplot2::unit(3, "mm"),
                   strip.background = ggplot2::element_rect(fill = "grey92"),
                   panel.grid.major.x = ggplot2::element_blank(),
                   panel.grid.minor = ggplot2::element_blank()) +
    ggplot2::guides(fill = ggplot2::guide_legend(nrow = 1))
  if (!is.null(file)) ggplot2::ggsave(file, p, width = width, height = height, device = grDevices::cairo_pdf)
  invisible(p)
}

# End-to-end figure (video_write_plan()): CPU and GPU in rows, detection and instance
# segmentation in columns; each bar splits the mean time per frame into decoding,
# pre-processing, inference, post-processing, writing (drawing + encoding the annotated
# frame, including the final flush of the encoder) and, for pliman, the R layer.
.vb_write_lab <- c(decode = "Decoding", preprocess = "Pre-processing", inference = "Inference",
                   postprocess = "Post-processing", tracking = "Tracking",
                   write = "Writing (drawing + encoding)", rlayer = "R layer (output tables)")

plot_video_write_stages <- function(vb, file = NULL, width = 6.6, height = 4.6,
                                    tasks = c(detect = "Detection",
                                              segment = "Instance segmentation")) {
  d <- video_stage_table(vb)
  d$stage <- as.character(d$stage)
  d$stage[d$stage == "draw"] <- "write"                 # drawing + encoding = writing
  d <- stats::aggregate(ms ~ task + device + track + side + stage, d, sum)
  d <- d[d$ms != 0, ]
  d$stage <- factor(.vb_write_lab[d$stage], levels = rev(.vb_write_lab))
  d$device <- factor(c(cpu = "CPU", cuda = "GPU (CUDA)")[d$device], levels = c("CPU", "GPU (CUDA)"))
  d$task <- factor(tasks[d$task], levels = unname(tasks))
  d$side <- factor(ifelse(d$side == "pliman", "pliman", "Python\n(PyTorch)"),
                   levels = c("pliman", "Python\n(PyTorch)"))
  tot <- stats::aggregate(ms ~ task + device + side, d, sum)
  tot$lab <- ifelse(tot$ms >= 100, sprintf("%.0f", tot$ms), sprintf("%.1f", tot$ms))
  p <- ggplot2::ggplot(d, ggplot2::aes(x = side, y = ms, fill = stage)) +
    ggplot2::geom_col(width = 0.62, colour = "white", linewidth = 0.25) +
    ggplot2::geom_text(data = tot, ggplot2::aes(x = side, y = ms, label = lab),
                       inherit.aes = FALSE, vjust = -0.4, size = 2.6, colour = "grey15") +
    ggh4x::facet_grid2(device ~ task, scales = "free_y") +
    ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = c(0, 0.12))) +
    ggplot2::scale_fill_manual(values = c(.vb_stage_cols,
                                          "Writing (drawing + encoding)" = "#2A9D8F"),
                               name = NULL, breaks = unname(.vb_write_lab)) +
    ggplot2::labs(x = NULL, y = "Time per frame (ms)") +
    ggplot2::theme_bw(base_size = 9) +
    ggplot2::theme(legend.position = "bottom",
                   legend.key.size = ggplot2::unit(3, "mm"),
                   strip.background = ggplot2::element_rect(fill = "grey92"),
                   panel.grid.major.x = ggplot2::element_blank(),
                   panel.grid.minor = ggplot2::element_blank()) +
    ggplot2::guides(fill = ggplot2::guide_legend(nrow = 2, byrow = TRUE))
  if (!is.null(file)) ggplot2::ggsave(file, p, width = width, height = height, device = grDevices::cairo_pdf)
  invisible(p)
}

# prefix = "video_benchmark" (tracking benchmark) or "video_write_benchmark" (end-to-end
# benchmark with writing; its figure is drawn with plot_video_write_stages())
save_video_benchmark_outputs <- function(vb, dir = "figures/video_benchmark",
                                         prefix = NULL) {
  wr <- isTRUE(any(vb$runs$write))
  if (is.null(prefix)) prefix <- if (wr) "video_write_benchmark" else "video_benchmark"
  fp <- function(x) file.path(dir, paste0(prefix, x))
  saveRDS(vb, fp("_results.rds"))
  utils::write.csv(vb$frames, fp("_frames.csv"), row.names = FALSE)
  utils::write.csv(vb$runs, fp("_runs.csv"), row.names = FALSE)
  st <- video_stage_table(vb)
  utils::write.csv(st, fp("_stages.csv"), row.names = FALSE)
  fig <- file.path(dir, paste0("fig_", prefix, ".pdf"))
  p <- if (wr) plot_video_write_stages(vb, fig) else plot_video_stages(vb, fig)
  # PNG copy of the figure (same size as the PDF), for slides and quick viewing
  sz <- if (wr) c(6.6, 4.6) else c(7.2, 5.2)
  ggplot2::ggsave(sub("[.]pdf$", ".png", fig), p, width = sz[1], height = sz[2], dpi = 300)
  print(p)   # also show the figure in the Plots pane
  tt <- video_time_table(vb)
  stw <- stats::reshape(st, idvar = c("task", "device", "track", "side"), timevar = "stage",
                        direction = "wide")
  f <- function(x) sprintf("%.1f", x)
  rows <- vapply(seq_len(nrow(tt)), function(i) {
    s <- stw[stw$task == tt$task[i] & stw$device == tt$device[i] & stw$track == tt$track[i] &
               stw$side == tt$side[i], ]
    g <- function(k) { v <- s[[paste0("ms.", k)]]; if (is.null(v) || v <= 0) "--" else f(v) }
    paste0(if (tt$task[i] == "segment") "Segmentation" else "Detection", " & ",
           .dev_lab[[tt$device[i]]], " & ",
           if (tt$track[i]) "yes" else "no", " & ",
           if (tt$side[i] == "pliman") "\\textbf{pliman}" else "Python (PyTorch)", " & ",
           g("decode"), " & ", g("preprocess"), " & ", g("inference"), " & ",
           g("postprocess"), " & ", g("tracking"), " & ",
           if (wr) paste0(g("draw"), " & ", g("write"), " & ") else "", g("rlayer"), " & ",
           f(tt$mean[i]), " & ", f(tt$median[i]), " [", f(tt$q1[i]), "--", f(tt$q3[i]), "] & ",
           f(tt$fps[i]), " \\\\")
  }, character(1))
  writeLines(c(paste0("\\begin{tabular}{llll", strrep("r", if (wr) 11 else 9), "}"), "\\toprule",
               paste0("Task & Device & Tracking & Side & Decoding & Pre-proc. & Inference & Post-proc. & ",
                      "Tracking & ", if (wr) "Drawing & Writing & " else "",
                      "R layer & Mean & Median [IQR] & FPS \\\\"),
               "\\midrule", rows, "\\bottomrule", "\\end{tabular}"),
             fp("_table.tex"))
  i <- vb$info
  writeLines(c(sprintf("Video: %s | runs per side: %d (alternating) | warm-up frames: %d",
                       i$video, i$runs, i$warmup),
               sprintf("Model (%s): %s", names(i$model), i$model),
               sprintf("Plan: %s", apply(i$plan, 1, paste, collapse = " ")),
               sprintf("Trackers: pliman %s | Ultralytics %s", i$tracker, i$tracker_python),
               sprintf("Python annotation (writing runs): %s | writers: pliman native (Media Foundation, H.264), Python cv2.VideoWriter (mp4v)",
                       if (is.null(i$py_draw)) "opencv" else i$py_draw),
               sprintf("CPU: %s", i$cpu), sprintf("GPU: %s", i$gpu), sprintf("OS: %s", i$os),
               sprintf("%s | pliman %s", i$R, i$pliman), i$python),
             fp("_info.txt"))
  invisible(tt)
}

# ------------------------------------------------------------ annotated videos (untimed)
# Writes the annotated video of each side, with the same settings as the benchmark, so
# that the detections and identities of pliman and Ultralytics can be compared visually.
# Not timed: drawing and encoding are not part of the benchmark.
#   <out_dir>/pliman_detect.mp4, pliman_track.mp4, python_detect.mp4, python_track.mp4
#   (task = "segment": the same names with the prefix seg_)
annotate_video_both <- function(
    video = file.path(Sys.getenv("PLIMANDL_DATA", "data"), "toras.mp4"),
    model = "wood_log_model",
    task = c("detect", "segment"),
    workdir = Sys.getenv("PLIMANDL_DATA", "data"),
    out_dir = "figures/video_benchmark/video_compare",
    device = "cuda",
    tracks = c(TRUE, FALSE),
    tracker = "ocsort_byte",
    tracker_yaml = "bytetrack.yaml",
    conf = 0.25,
    max_frames = NULL,
    python_bin = NULL,
    py_script = "figures/video_benchmark/benchmark_video_python.py") {
  task <- match.arg(task)
  old_wd <- setwd(workdir)
  on.exit(setwd(old_wd), add = TRUE)
  model_file <- normalizePath(yolo_results(model)$model_file, winslash = "/")
  pt_file <- sub("[.]onnx$", ".pt", model_file)
  py <- .bench_python(python_bin)
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  out_dir <- normalizePath(out_dir, winslash = "/")
  if (device == "cuda") pliman_gpu_provider("cuda", cuda_path = .torch_lib_dir(py))
  on.exit(pliman_gpu_provider("auto"), add = TRUE)
  engine <- if (device == "cpu") "cpu" else "gpu"
  out <- list()
  for (trk in tracks) {
    tag <- paste0(if (task == "segment") "seg_" else "", if (trk) "track" else "detect")
    f_pl <- file.path(out_dir, paste0("pliman_", tag, ".mp4"))
    f_py <- file.path(out_dir, paste0("python_", tag, ".mp4"))
    cli::cli_progress_step("pliman | {tag}")
    args <- list(video = video, model = model_file, conf_threshold = conf, track = trk,
                 output = f_pl, show = FALSE, verbose = FALSE, engine = engine,
                 show_id = trk, telemetry = "simple")
    if (trk) args$tracker <- tracker
    if (!is.null(max_frames)) args$max_frames <- max_frames
    r <- do.call(video_detect_dl, args)
    pliman_clear_sessions(); gc(verbose = FALSE)
    cli::cli_progress_step("Python | {tag}")
    json <- tempfile(fileext = ".json")
    a <- c(shQuote(py_script), "--model", shQuote(pt_file), "--video", shQuote(video),
           "--device", device, "--task", task, "--tracker", tracker_yaml, "--track", as.integer(trk),
           "--conf", if (trk) "0.1" else conf, "--imgsz", "640", "--warmup", "0",
           "--json_out", shQuote(json), "--save_video", shQuote(f_py),
           if (!is.null(max_frames)) c("--max_frames", max_frames))
    o <- suppressWarnings(system2(py, a, stdout = TRUE, stderr = TRUE))
    if (!file.exists(f_py)) cli::cli_alert_warning("Python video not written: {utils::tail(o, 3)}")
    out[[tag]] <- list(pliman = f_pl, python = f_py,
                       pliman_ids = length(unique(r$detections$id)),
                       python_ids = if (file.exists(json)) jsonlite::fromJSON(json)$unique_ids else NA)
  }
  cli::cli_alert_success("Annotated videos in {.path {out_dir}}")
  invisible(out)
}
