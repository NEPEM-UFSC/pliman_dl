# ==============================================================================
# CROSS-LANGUAGE BENCHMARK: PLIMAN 4.0 (R/C++) VS. PYTHON
# Data, figure and tables for Case Study 6 of the pliman 4.0 manuscript
# ==============================================================================
#
# Usage (from R, with pliman installed):
#   source("D:/pliman4/paper/figures/fig11_12_benchmark/benchmark_pliman_vs_python.R")
#   res <- benchmark_pliman_vs_python()        # several hours with n = 500
#   save_benchmark_outputs(res)                # CSV files, figure and LaTeX tables
#
# Comparison reported in the paper: what a user runs on each side, i.e. the pliman R
# functions vs. the reference Python implementations (Ultralytics for YOLO26, the
# official PyTorch model for RMBG-1.4), on the CPU and on the GPU (CUDA). The runtimes
# differ (ONNX Runtime vs. PyTorch), so this is a practical rather than a strictly
# controlled comparison; the conditions below remove every other difference.
#
# Conditions (both sides):
#   * same image, decoded once before timing (file I/O excluded);
#   * same input size: square 640 x 640 letterbox for YOLO (Ultralytics rect = FALSE),
#     1024 x 1024 for RMBG-1.4;
#   * same output: full-resolution masks for YOLO segmentation (Ultralytics retina_masks);
#   * same device: CPU (each runtime's default threads) and NVIDIA CUDA, with the CUDA
#     and cuDNN libraries shipped with PyTorch also used by pliman's ONNX Runtime;
#   * same warm-up and number of timed iterations; every iteration is kept.
#
# Stacks:
#   pliman (R function)   image_detect_dl() / image_segment_dl() / image_binary_dl()
#   Python Ultralytics    PyTorch .pt weights (YOLO); "Python PyTorch" for RMBG-1.4
#   pliman (C++ kernel)   run_yolo_cpp(); timed only to split the R function into
#                         stages (pre-processing, inference, post-processing, R layer)
# Optional, not reported: "ort" (Python onnxruntime with the same .onnx files) and
# "dml" (DirectML, pliman only).
#
# Agreement: for each configuration, the objects found by pliman are compared with those
# of each Python stack: counts per class, and objects matched one-to-one within the same
# class by bounding-box IoU >= 0.5 (greedy, highest IoU first). For matched pairs, the
# box IoU and (segmentation) the mask IoU are reported. For RMBG-1.4, the IoU of the
# foreground masks is reported.
# ==============================================================================

library(pliman)

.bench_python <- function(python_bin = NULL) {
  ok <- function(py) {
    if (is.null(py) || !nzchar(py) || !file.exists(py)) return(FALSE)
    out <- suppressWarnings(tryCatch(
      system2(py, c("-c", shQuote("import torch, ultralytics, cv2; print('OK')")),
              stdout = TRUE, stderr = FALSE), error = function(e) character()))
    any(grepl("^OK", out))
  }
  if (!is.null(python_bin) && ok(python_bin)) return(normalizePath(python_bin, winslash = "/"))
  cand <- unique(c(Sys.which(c("python", "python3", "py")),
                   tryCatch(pliman:::.find_python_exec(), error = function(e) character())))
  cand <- cand[nzchar(cand) & file.exists(cand)]
  for (p in cand) if (ok(p)) return(normalizePath(p, winslash = "/"))
  ""
}

# CUDA 12 / cuDNN 9 libraries shipped with PyTorch, used by pliman's CUDA build of
# ONNX Runtime so that both sides use the same CUDA libraries.
.torch_lib_dir <- function(python_bin) {
  out <- suppressWarnings(tryCatch(system2(python_bin, c("-c", shQuote(
    "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")),
    stdout = TRUE, stderr = FALSE), error = function(e) character()))
  out <- utils::tail(out, 1L)
  if (length(out) == 1L && dir.exists(out)) normalizePath(out, winslash = "/") else NULL
}

.python_versions <- function(py) {
  # onnxruntime is optional (only for stacks = "ort")
  code <- paste0("import sys, importlib.util, torch, ultralytics, cv2, numpy; ",
                 "ov = __import__('onnxruntime').__version__ if importlib.util.find_spec('onnxruntime') else 'NA'; ",
                 "print(sys.version.split()[0], torch.__version__, ov, ",
                 "ultralytics.__version__, cv2.__version__, numpy.__version__)")
  v <- suppressWarnings(system2(py, c("-c", shQuote(code)), stdout = TRUE, stderr = FALSE))
  v <- strsplit(utils::tail(v, 1L), " ")[[1]]
  stats::setNames(v, c("python", "torch", "onnxruntime", "ultralytics", "opencv", "numpy"))
}

# ---------------------------------------------------------------- agreement helpers
.box_iou <- function(a, b) {
  # a, b: data frames with xmin, ymin, xmax, ymax; returns |a| x |b| IoU matrix
  if (nrow(a) == 0L || nrow(b) == 0L) return(matrix(0, nrow(a), nrow(b)))
  ix <- pmax(0, outer(a$xmax, b$xmax, pmin) - outer(a$xmin, b$xmin, pmax))
  iy <- pmax(0, outer(a$ymax, b$ymax, pmin) - outer(a$ymin, b$ymin, pmax))
  inter <- ix * iy
  aa <- (a$xmax - a$xmin) * (a$ymax - a$ymin)
  ab <- (b$xmax - b$xmin) * (b$ymax - b$ymin)
  inter / (outer(aa, ab, "+") - inter)
}

# one-to-one greedy matching within each class; returns matched index pairs and IoUs
.match_objects <- function(a, b, thr = 0.5) {
  out <- data.frame(ia = integer(0), ib = integer(0), iou = numeric(0))
  for (cl in union(a$class_id, b$class_id)) {
    ia <- which(a$class_id == cl); ib <- which(b$class_id == cl)
    if (!length(ia) || !length(ib)) next
    m <- .box_iou(a[ia, , drop = FALSE], b[ib, , drop = FALSE])
    repeat {
      if (!length(m) || max(m) < thr) break
      k <- which(m == max(m), arr.ind = TRUE)[1, ]
      out <- rbind(out, data.frame(ia = ia[k[1]], ib = ib[k[2]], iou = m[k[1], k[2]]))
      m[k[1], ] <- -1; m[, k[2]] <- -1
    }
  }
  out
}

# label image from a Python PNG (16-bit, rows = y) to pliman's [x, y] layout
.read_py_labels <- function(path) {
  if (!file.exists(path)) return(NULL)
  m <- png::readPNG(path)
  if (length(dim(m)) == 3L) m <- m[, , 1]
  t(round(m * 65535))
}

.mask_iou <- function(a, b) {
  u <- sum(a | b)
  if (u == 0) NA_real_ else sum(a & b) / u
}

.agreement <- function(pl, py, task, model, device, stack, coco) {
  if (task == "salient") {
    return(list(summary = data.frame(
      task, model, device, stack, n_pliman = 1L, n_python = 1L, matched = 1L,
      only_pliman = 0L, only_python = 0L, box_iou = NA_real_,
      mask_iou = .mask_iou(pl$mask, py$labels > 0), stringsAsFactors = FALSE),
      counts = NULL))
  }
  a <- pl$boxes; b <- py$boxes
  mt <- .match_objects(a, b)
  mask_iou <- NA_real_
  if (task == "segment" && !is.null(pl$labels) && !is.null(py$labels) && nrow(mt) > 0L) {
    mask_iou <- mean(vapply(seq_len(nrow(mt)), function(i) {
      .mask_iou(pl$labels == a$id[mt$ia[i]], py$labels == mt$ib[i])
    }, numeric(1)), na.rm = TRUE)
  }
  cls <- sort(union(a$class_id, b$class_id))
  counts <- data.frame(task = task, model = model, device = device, stack = stack,
                       class = coco[cls + 1L],
                       n_pliman = as.integer(table(factor(a$class_id, levels = cls))),
                       n_python = as.integer(table(factor(b$class_id, levels = cls))),
                       stringsAsFactors = FALSE)
  list(summary = data.frame(
    task, model, device, stack, n_pliman = nrow(a), n_python = nrow(b), matched = nrow(mt),
    only_pliman = nrow(a) - nrow(mt), only_python = nrow(b) - nrow(mt),
    box_iou = if (nrow(mt)) mean(mt$iou) else NA_real_, mask_iou = mask_iou,
    stringsAsFactors = FALSE), counts = counts)
}

#' Benchmark pliman 4.0 against Python on the same models, image and hardware
#'
#' @param tasks `"salient"`, `"detect"`, `"segment"`.
#' @param models Named list of models per task.
#' @param devices `"cpu"` and `"cuda"` (pliman and Python); `"dml"` (pliman only) is optional.
#' @param img_path Test image; defaults to pliman's `farm.jpg`.
#' @param threads CPU threads; `0` = each runtime's default (all physical cores).
#' @param n,warmup Timed and untimed iterations per configuration.
#' @param stacks Python stacks: `"ultralytics"` (PyTorch; default) and/or `"ort"`.
#' @return A list with `times` (one row per iteration and stage), `agreement`,
#'   `class_counts` and `info` (software and hardware).
benchmark_pliman_vs_python <- function(
    tasks   = c("salient", "detect", "segment"),
    models  = list(salient = "rmbg-1.4",
                   detect  = c("yolo26n", "yolo26x"),
                   segment = c("yolo26n-seg", "yolo26x-seg")),
    devices = c("cpu", "cuda"),
    img_path = NULL,
    threads = 0L,
    n = 500L,
    warmup = 10L,
    stacks = "ultralytics",
    python_bin = NULL,
    py_script = "D:/pliman4/paper/figures/fig11_12_benchmark/benchmark_python.py") {

  if (is.null(img_path)) img_path <- system.file("tmp_images", "farm.jpg", package = "pliman")
  im  <- image_import(img_path)
  mat <- unclass(im)
  attributes(mat) <- list(dim = dim(im))
  w <- dim(mat)[1]; h <- dim(mat)[2]
  py <- .bench_python(python_bin)
  if (!nzchar(py)) cli::cli_abort("No Python with torch, ultralytics and cv2 found.")
  torch_lib <- .torch_lib_dir(py)
  coco <- pliman:::.coco_classes
  tmp_dir <- file.path(tempdir(), "pliman_bench")
  dir.create(tmp_dir, showWarnings = FALSE)

  info <- list(
    image = sprintf("%s (%d x %d px)", basename(img_path), w, h), n = n, warmup = warmup,
    R = R.version.string, pliman = as.character(utils::packageVersion("pliman")),
    python = .python_versions(py),
    cpu = tryCatch(trimws(system2("powershell", c("-NoProfile", "-Command",
      shQuote("(Get-CimInstance Win32_Processor | Select -First 1).Name")), stdout = TRUE)[1]),
      error = function(e) NA_character_),
    gpu = tryCatch({ g <- pliman_gpu_info(); g$name[order(!g$is_dedicated, -g$vram_mb)][1] },
                   error = function(e) NA_character_),
    os = utils::sessionInfo()$running)

  cli::cli_h1("pliman 4.0 vs. Python")
  cli::cli_alert_info("Image: {info$image} | {n} iterations (+{warmup} warm-up)")
  cli::cli_alert_info("Python: {.path {py}}")

  ms <- function() pliman:::pliman_clock_ms_cpp()
  times <- list(); agree <- list(); counts <- list()
  add_times <- function(task, model, device, stack, stage_list) {
    times[[length(times) + 1L]] <<- do.call(rbind, lapply(names(stage_list), function(s) {
      data.frame(task = task, model = model, device = device, stack = stack, stage = s,
                 iter = seq_along(stage_list[[s]]), ms = stage_list[[s]],
                 stringsAsFactors = FALSE)
    }))
  }
  timed <- function(f) {
    for (i in seq_len(warmup)) f()
    tot <- numeric(n); res <- NULL
    for (i in seq_len(n)) { t0 <- ms(); res <- f(); tot[i] <- ms() - t0 }
    list(total = tot, result = res)
  }

  for (dev in devices) {
    engine <- if (dev == "cpu") "cpu" else "gpu"
    if (dev == "cuda") pliman_gpu_provider("cuda", cuda_path = torch_lib)
    if (dev == "dml")  pliman_gpu_provider("dml")
    for (task in tasks) for (model in models[[task]]) {
      cli::cli_h2("{task} | {model} | {toupper(dev)}")
      pliman_clear_sessions()
      pl <- list()

      if (task == "salient") {
        tr <- timed(function() image_binary_dl(im, model = model, engine = engine, threads = threads,
                                               fill_hull = FALSE, min_area = 1, plot = FALSE,
                                               verbose = FALSE))  # keep all regions, as Python
        add_times(task, model, dev, "pliman (R function)", list(total = tr$total))
        pl$mask <- image_data(tr$result) > 0
        model_file <- pliman_download_model(model, verbose = FALSE)
        # stages of the R function: pre-processing and inference are timed on their own
        # with the same internal calls (1024 x 1024, mean 0.5, sd 1); post-processing is
        # the rest of the total (computed on the medians in plot_benchmark_stages())
        mat_s <- image_data(im)
        pre_f <- function() pliman:::.preprocess_nchw(mat_s, 1024L, c(0.5, 0.5, 0.5), c(1, 1, 1))
        inf_f <- function(tz) pliman:::.run_onnx_inference(tz, model_file, 1024L, threads, engine)
        for (i in seq_len(warmup)) inf_f(pre_f())
        pre <- inf <- numeric(n)
        for (i in seq_len(n)) {
          t0 <- ms(); tz <- pre_f(); t1 <- ms(); inf_f(tz); t2 <- ms()
          pre[i] <- t1 - t0; inf[i] <- t2 - t1
        }
        add_times(task, model, dev, "pliman (R function)", list(preprocess = pre, inference = inf))
      } else {
        rt <- pliman:::.resolve_yolo_runtime(model, imgsz = NULL, threads = threads, engine = engine)
        model_file <- rt$model_file
        seg <- task == "segment"
        # (a) C++ kernel, per stage
        k <- function() pliman:::run_yolo_cpp(mat, w, h, 0.25, 0.45, rt$model_file, rt$lib_path,
                                              rt$threads, rt$use_gpu, rt$device_id,
                                              need_masks = seg, target_size = rt$target_size)
        for (i in seq_len(warmup)) k()
        st <- list(preprocess = numeric(n), inference = numeric(n),
                   postprocess = numeric(n), total = numeric(n))
        for (i in seq_len(n)) {
          t0 <- ms(); r <- k(); tt <- ms() - t0
          tm <- r$timing_ms
          st$preprocess[i]  <- tm[["session"]] + tm[["preprocess"]]
          st$inference[i]   <- tm[["inference"]]
          st$postprocess[i] <- tt - st$preprocess[i] - st$inference[i]   # rest of the call
          st$total[i] <- tt
        }
        add_times(task, model, dev, "pliman (C++ kernel)", st)
        # (b) the R function a user calls (segmentation also computes contours and traits)
        f <- if (seg) {
          function() image_segment_dl(im, model = rt$model_file, type = "highlight",
                                      threads = threads, engine = engine, plot = FALSE, verbose = FALSE)
        } else {
          function() image_detect_dl(im, model = rt$model_file, threads = threads, engine = engine,
                                     plot = FALSE, verbose = FALSE)
        }
        tr <- timed(f)
        add_times(task, model, dev, "pliman (R function)", list(total = tr$total))
        b <- if (seg) tr$result$results else as.data.frame(tr$result)
        pl$boxes <- data.frame(id = b$id, xmin = b$xmin, ymin = b$ymin, xmax = b$xmax,
                               ymax = b$ymax, class_id = as.integer(b$class_id))
        if (seg) pl$labels <- image_data(tr$result$labels)
      }

      pliman_clear_sessions()   # free GPU memory before the Python processes
      gc(verbose = FALSE)
      if (dev == "dml") next     # no DirectML in the Python stacks

      for (stk in stacks) {
        py_stack <- if (task == "salient" && stk == "ultralytics") "torch" else stk
        mf <- if (stk == "ort" || task == "salient") model_file else pliman:::.resolve_yolo_pt(model)
        label <- c(ort = "Python onnxruntime", ultralytics = "Python Ultralytics",
                   torch = "Python PyTorch")[[py_stack]]
        cli::cli_progress_step("{label}")
        dump <- file.path(tmp_dir, paste(task, model, dev, py_stack, "mask.png", sep = "_"))
        json_file <- sub("mask[.]png$", "result.json", dump)
        unlink(c(dump, json_file))
        args <- c(shQuote(py_script), "--task", task, "--stack", py_stack,
                  "--model", shQuote(normalizePath(mf, winslash = "/")),
                  "--image", shQuote(normalizePath(img_path, winslash = "/")),
                  "--device", dev, "--threads", threads, "--n", n, "--warmup", warmup,
                  "--dump_mask", shQuote(dump), "--json_out", shQuote(json_file))
        out <- suppressWarnings(system2(py, args, stdout = TRUE, stderr = TRUE))
        # The JSON is read from a file: system2() splits stdout lines longer than
        # ~8 KB, which truncates the result when n is large (e.g. n = 500)
        d <- if (file.exists(json_file)) {
          tryCatch(jsonlite::fromJSON(json_file), error = function(e) NULL)
        }
        if (is.null(d)) {
          cli::cli_alert_warning("{label} failed: {utils::tail(out, 2L)}")
          next
        }
        add_times(task, model, dev, label, d$times)
        pyr <- list(labels = .read_py_labels(dump))
        if (!is.null(d$detections)) pyr$boxes <- as.data.frame(d$detections)
        ag <- .agreement(pl, pyr, task, model, dev, label, coco)
        agree[[length(agree) + 1L]] <- ag$summary
        if (!is.null(ag$counts)) counts[[length(counts) + 1L]] <- ag$counts
      }
    }
  }
  pliman_gpu_provider("auto")
  list(times = do.call(rbind, times), agreement = do.call(rbind, agree),
       class_counts = do.call(rbind, counts), info = info)
}

# ============================================================ outputs for the paper
# The paper compares what a user actually runs on each side: the pliman R function
# (image_binary_dl(), image_detect_dl(), image_segment_dl()) and the reference Python
# implementation (Ultralytics for YOLO26, the official PyTorch model for RMBG-1.4), on
# the CPU and on the GPU (CUDA). The pliman C++ kernel is timed only to split the R
# function into stages; the onnxruntime stack and DirectML can still be measured
# (arguments `stacks` and `devices`) but are left out of the figures and tables.
.shown_stacks  <- c("pliman (R function)", "Python Ultralytics", "Python PyTorch")
.shown_devices <- c("cpu", "cuda")
.side       <- function(stack) ifelse(grepl("^pliman", stack), "pliman", "Python")
.task_lab   <- c(salient = "Salient", detect = "Detection", segment = "Instance segmentation")
.dev_lab    <- c(cpu = "CPU", cuda = "GPU (CUDA)", dml = "GPU (DirectML)")
.side_cols  <- c(pliman = "#3A7FC1", Python = "#E0892B")

.shown <- function(d) {
  d <- d[d$stack %in% .shown_stacks & d$device %in% .shown_devices, , drop = FALSE]
  d$side <- factor(.side(d$stack), levels = c("pliman", "Python"))
  d
}

.model_label <- function(task, model) paste0(.task_lab[task], "\n", model)

# Nested strips (ggh4x): task on top, spanning its models, and model below it; devices on
# the rows (CPU above, GPU below). Every panel keeps its own y scale, because the models
# differ in speed by two orders of magnitude.
.bench_facets <- function(d) {
  d$task_f  <- factor(.task_lab[as.character(d$task)], levels = .task_lab)
  d$model_f <- factor(d$model, levels = unique(d$model[order(match(d$task, names(.task_lab)), d$model)]))
  d
}
.bench_facet_layer <- function() {
  ggh4x::facet_nested(device ~ task_f + model_f, scales = "free_y", independent = "y",
                      nest_line = ggplot2::element_line(colour = "grey40", linewidth = 0.3))
}

#' Boxplot of the total time per image (all iterations): rows = device, columns = task / model
plot_benchmark <- function(res, file = NULL, width = 7.2, height = 3.8) {
  d <- .shown(res$times[res$times$stage == "total", ])
  lv <- unique(.model_label(d$task, d$model)[order(match(d$task, names(.task_lab)), d$model)])
  d$panel  <- factor(.model_label(d$task, d$model), levels = lv)
  d <- .bench_facets(d)
  d$device <- factor(.dev_lab[d$device], levels = .dev_lab[.shown_devices])
  p <- ggplot2::ggplot(d, ggplot2::aes(x = side, y = ms, fill = side)) +
    ggplot2::geom_boxplot(outlier.size = 0.4, linewidth = 0.3, width = 0.6) +
    .bench_facet_layer() +
    ggplot2::expand_limits(y = 0) +
    ggplot2::scale_fill_manual(values = .side_cols, name = NULL,
                               labels = c(pliman = "pliman (R function)",
                                          Python = "Python (Ultralytics / PyTorch)")) +
    ggplot2::labs(x = NULL, y = "Time per image (ms)") +
    ggplot2::theme_bw(base_size = 8) +
    ggplot2::theme(axis.text.x = ggplot2::element_blank(),
                   axis.ticks.x = ggplot2::element_blank(),
                   legend.position = "bottom",
                   strip.background = ggplot2::element_rect(fill = "grey92"),
                   panel.grid.minor = ggplot2::element_blank())
  if (!is.null(file)) ggplot2::ggsave(file, p, width = width, height = height, device = grDevices::cairo_pdf)
  p
}

# Median time of each stage. For the pliman R function, the stages are those of the
# C++ kernel it calls (YOLO) or of its internal calls (RMBG), and the rest of its median
# total is the "R layer" (output objects and, for instance segmentation, the contours
# and 36 shape descriptors of each object).
benchmark_stage_medians <- function(res) {
  d <- res$times
  a <- stats::aggregate(ms ~ task + model + device + stack + stage, d, stats::median)
  key <- function(x) paste(x$task, x$model, x$device, x$stack)
  out <- a[a$stage %in% c("preprocess", "inference", "postprocess"), ]
  tot <- a[a$stage == "total", ]
  # pliman R function, YOLO: kernel stages + residual
  rf <- tot[tot$stack == "pliman (R function)" & tot$task != "salient", ]
  for (i in seq_len(nrow(rf))) {
    kk <- sub("R function", "C++ kernel", key(rf[i, ]))
    k  <- out[out$stack == "pliman (C++ kernel)" & key(out) == kk, ]
    kt <- tot[tot$stack == "pliman (C++ kernel)" & key(tot) == kk, "ms"]
    if (!nrow(k) || !length(kt)) next
    k$stack <- "pliman (R function)"
    out <- rbind(out, k, transform(rf[i, ], stage = "rlayer", ms = max(0, rf$ms[i] - kt)))
  }
  # pliman R function, salient: post-processing = total - (pre + inference)
  rs <- tot[tot$stack == "pliman (R function)" & tot$task == "salient", ]
  for (i in seq_len(nrow(rs))) {
    s <- out[key(out) == key(rs[i, ]), ]
    out <- rbind(out, transform(rs[i, ], stage = "postprocess", ms = max(0, rs$ms[i] - sum(s$ms))))
  }
  out[out$stack != "pliman (C++ kernel)", ]
}

#' Stacked bars in milliseconds: the height of each bar is the median time per image,
#' split into the stages that make it up, so pliman and Python can be compared both in
#' total and stage by stage. Same layout as plot_benchmark(): rows = device, columns = task and
#' model, one y scale per panel.
plot_benchmark_stages <- function(res, file = NULL, width = 7.2, height = 4.0) {
  d <- .shown(benchmark_stage_medians(res))
  # bar height = median of the total time (as in the boxplots and table). The stage
  # medians do not have to add up to it exactly, so they are rescaled to that total.
  tm <- .shown(res$times[res$times$stage == "total", ])
  tot <- stats::aggregate(ms ~ task + model + device + side, tm, stats::median)
  key <- function(x) paste(x$task, x$model, x$device, x$side)
  ssum <- tapply(d$ms, key(d), sum)
  d$ms <- d$ms * tot$ms[match(key(d), key(tot))] / ssum[key(d)]
  lv <- unique(.model_label(tm$task, tm$model)[order(match(tm$task, names(.task_lab)), tm$model)])
  dev_lv <- .dev_lab[.shown_devices]
  for (nm in c("d", "tot")) {
    x <- get(nm)
    x$panel  <- factor(.model_label(x$task, x$model), levels = lv)
    x <- .bench_facets(x)
    x$device <- factor(.dev_lab[as.character(x$device)], levels = dev_lv)
    assign(nm, x)
  }
  stage_lab <- c(preprocess = "Pre-processing", inference = "Inference",
                 postprocess = "Post-processing",
                 rlayer = "R layer (output objects, contours, traits)")
  # first level is drawn on top of the stack: pre-processing at the base
  d$stage <- factor(stage_lab[d$stage], levels = rev(stage_lab))
  tot$lab <- ifelse(tot$ms >= 100, sprintf("%.0f", tot$ms), sprintf("%.1f", tot$ms))
  cols <- c("Pre-processing" = "#3A7FC1", "Inference" = "#C4C4C4",
            "Post-processing" = "#E0892B",
            "R layer (output objects, contours, traits)" = "#6A3D9A")
  p <- ggplot2::ggplot(d, ggplot2::aes(x = side, y = ms, fill = stage)) +
    ggplot2::geom_col(width = 0.62, colour = "white", linewidth = 0.25) +
    ggplot2::geom_text(data = tot, ggplot2::aes(x = side, y = ms, label = lab),
                       inherit.aes = FALSE, vjust = -0.45, size = 2.3, colour = "grey15") +
    .bench_facet_layer() +
    ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = c(0, 0.14))) +
    ggplot2::expand_limits(y = 0) +
    ggplot2::scale_fill_manual(values = cols, name = NULL, breaks = unname(stage_lab)) +
    ggplot2::labs(x = NULL, y = sprintf("Time per image (ms; median of %s iterations)",
                                        if (is.null(res$info$n)) "all" else res$info$n)) +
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

# median [IQR] of the total time per model and device, and the Python/pliman ratio
benchmark_time_table <- function(res) {
  d <- .shown(res$times[res$times$stage == "total", ])
  key <- unique(d[, c("task", "model", "device")])
  key <- key[order(match(key$task, names(.task_lab)), key$model,
                   match(key$device, .shown_devices)), ]
  fmt <- function(x) sprintf("%.0f [%.0f--%.0f]", stats::median(x), stats::quantile(x, 0.25),
                             stats::quantile(x, 0.75))
  get <- function(i, s) d$ms[d$task == key$task[i] & d$model == key$model[i] &
                               d$device == key$device[i] & d$side == s]
  key$pliman <- vapply(seq_len(nrow(key)), function(i) {
    x <- get(i, "pliman"); if (length(x)) fmt(x) else "--" }, character(1))
  key$python <- vapply(seq_len(nrow(key)), function(i) {
    x <- get(i, "Python"); if (length(x)) fmt(x) else "--" }, character(1))
  key$ratio <- vapply(seq_len(nrow(key)), function(i) {
    a <- get(i, "pliman"); b <- get(i, "Python")
    if (length(a) && length(b)) sprintf("%.2f", stats::median(b) / stats::median(a)) else "--"
  }, character(1))
  rownames(key) <- NULL
  key
}

# median of each stage (all stacks, including those not shown), for the text
benchmark_stage_table <- function(res) {
  a <- benchmark_stage_medians(res)
  stats::reshape(a, idvar = c("task", "model", "device", "stack"), timevar = "stage",
                 direction = "wide")
}

#' Write CSV files, figures and LaTeX tables used by the manuscript
save_benchmark_outputs <- function(res, dir = "D:/pliman4/paper/figures/fig11_12_benchmark") {
  utils::write.csv(res$times, file.path(dir, "benchmark_times.csv"), row.names = FALSE)
  utils::write.csv(res$agreement, file.path(dir, "benchmark_agreement.csv"), row.names = FALSE)
  utils::write.csv(res$class_counts, file.path(dir, "benchmark_class_counts.csv"), row.names = FALSE)
  utils::write.csv(benchmark_stage_table(res), file.path(dir, "benchmark_stages.csv"), row.names = FALSE)
  saveRDS(res, file.path(dir, "benchmark_results.rds"))
  plot_benchmark(res, file.path(dir, "fig_benchmark.pdf"))
  plot_benchmark_stages(res, file.path(dir, "fig_benchmark_stages.pdf"))

  # Table: total time per image, and how many times slower Python was
  tt <- benchmark_time_table(res)
  rows <- vapply(seq_len(nrow(tt)), function(i) {
    paste0(.task_lab[[tt$task[i]]], " & \\texttt{", tt$model[i], "} & ",
           .dev_lab[[tt$device[i]]], " & ", tt$pliman[i], " & ", tt$python[i], " & ",
           tt$ratio[i], " \\\\")
  }, character(1))
  writeLines(c(
    "\\begin{tabular}{lllrrr}", "\\toprule",
    "Task & Model & Device & \\textbf{pliman} (R function) & Python (Ultralytics / PyTorch) & Ratio \\\\",
    "\\midrule", rows, "\\bottomrule", "\\end{tabular}"),
    file.path(dir, "benchmark_table.tex"))

  # Table: agreement between pliman and Python
  ag <- .shown(res$agreement)
  ag <- ag[order(match(ag$task, names(.task_lab)), ag$model, match(ag$device, .shown_devices)), ]
  f2 <- function(x) ifelse(is.na(x), "--", sprintf("%.3f", x))
  rows <- vapply(seq_len(nrow(ag)), function(i) {
    paste0("\\texttt{", ag$model[i], "} & ", .dev_lab[[ag$device[i]]], " & ",
           ag$n_pliman[i], " & ", ag$n_python[i], " & ", ag$matched[i], " & ",
           ag$only_pliman[i], " & ", ag$only_python[i], " & ", f2(ag$box_iou[i]), " & ",
           f2(ag$mask_iou[i]), " \\\\")
  }, character(1))
  writeLines(c(
    "\\begin{tabular}{llrrrrrrr}", "\\toprule",
    "Model & Device & $n_{\\mathrm{pliman}}$ & $n_{\\mathrm{Python}}$ & Matched & Only pliman & Only Python & Box IoU & Mask IoU \\\\",
    "\\midrule", rows, "\\bottomrule", "\\end{tabular}"),
    file.path(dir, "agreement_table.tex"))

  # software and hardware, for the Methods
  inf <- res$info
  writeLines(c(
    paste("Image:", inf$image), paste("Iterations:", inf$n, "| warm-up:", inf$warmup),
    paste("CPU:", inf$cpu), paste("GPU:", inf$gpu), paste("OS:", inf$os),
    paste(inf$R, "| pliman", inf$pliman),
    paste(names(inf$python), inf$python, collapse = " | ")),
    file.path(dir, "benchmark_info.txt"))
  invisible(NULL)
}
