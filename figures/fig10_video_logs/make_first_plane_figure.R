# Figure "Restricting detection to the first plane" (fig:first_plane) of Case Study 5,
# and the numbers quoted in the text.
#
# Writes to figures/fig10_video_logs/:
#   fig_first_plane.jpg          panels (a)-(d), frame 665 of toras.mp4
#   first_plane_frames.csv       detections without / with first_plane in single frames
#   first_plane_video.csv        detections per frame from 18 to 22 s, without / with the filter
#
#   Rscript figures/fig10_video_logs/make_first_plane_figure.R   (from the book root)
suppressPackageStartupMessages(library(pliman))
# Paths are relative to the root of the book repository: run this script from there.
# Videos, datasets and trained models are read from PLIMANDL_DATA (default: data/).
data_dir <- Sys.getenv("PLIMANDL_DATA", "data")
fig_dir <- normalizePath("figures/fig10_video_logs", winslash = "/")  # before setwd()
setwd(data_dir)

model_det <- yolo_results("wood_log_model")$model_file   # custom detector of log ends
conf <- 0.36                                             # confidence threshold used throughout

# 1. One frame, its depth map and the detections without and with the filter
frame <- frame_to_img("toras.mp4", frames = 665)

# Depth map coloured as in Marigold (matplotlib "Spectral"): near = red, far = purple
depth <- image_depth_dl(frame, plot = FALSE, col_palette = "spectral")
det_all <- image_detect_dl(frame, model = model_det,
                           conf_threshold = conf,
                           plot = T,
                           verbose = FALSE,
                           show_text = T)
det_fp  <- image_detect_dl(frame,
                           model = model_det,
                           conf_threshold = conf,
                           plot = T,
                           verbose = FALSE,
                           show_text = FALSE,
                           first_plane = TRUE)
# Boxes kept by the filter, and the median disparity inside the central half of each box
kept <- paste(det_all$xmin, det_all$ymin) %in% paste(det_fp$xmin, det_fp$ymin)
D <- attr(depth, "depth")
disp <- vapply(seq_len(nrow(det_all)), function(i) {
  b <- det_all[i, ]
  qx <- (b$xmax - b$xmin) / 4; qy <- (b$ymax - b$ymin) / 4
  stats::median(D[max(1, round(b$xmin + qx)):min(nrow(D), round(b$xmax - qx)),
                  max(1, round(b$ymin + qy)):min(ncol(D), round(b$ymax - qy))])
}, numeric(1))

# 2. Figure, saved with image_combine(): each panel is a plot() call of a result
# One colour per group in every panel: cyan = front plane (kept), magenta = behind
# (discarded). Both stand out on the wood of the photos and on the red-to-blue depth
# scale of panel (b).
col_front <- "#00E5FF"; col_back <- "#FF00FF"
col_box <- ifelse(kept, col_front, col_back)
hist_df <- data.frame(disp = disp, group = factor(ifelse(kept, "front plane", "behind"),
                                                  levels = c("front plane", "behind")))
p_hist <- ggplot2::ggplot(hist_df, ggplot2::aes(disp, fill = group)) +
  ggplot2::geom_histogram(bins = 60, colour = "white", linewidth = 0.2) +
  ggplot2::scale_fill_manual(values = c("front plane" = col_front, behind = col_back), name = NULL) +
  ggplot2::labs(x = "Median disparity inside each box (relative)", y = "Detections") +
  ggplot2::theme_classic(base_size = 13) +
  ggplot2::theme(legend.position = c(0.85, 0.8),
                 plot.margin = ggplot2::margin(28, 8, 4, 4))

image_combine(
  plot(det_all, show_text = FALSE, rainbow = TRUE, lwd = 3, col = col_box),
  plot(det_all, img = depth, show_text = FALSE, rainbow = TRUE, lwd = 3, col = col_box),
  plot(det_fp, show_text = FALSE, rainbow = FALSE, lwd = 3, col = col_front),
  p_hist,
  ncol = 2,
  labels = c(sprintf("(a) All detections (n = %d): front plane (cyan) and behind (magenta)", nrow(det_all)),
             "(b) Depth Anything V2 disparity (red = near, purple = far)",
             sprintf("(c) first_plane = TRUE (n = %d)", nrow(det_fp)),
             "(d) Disparity of the detected log ends"),
  cex = 1.1, mar = 0.3,
  file = file.path(fig_dir, "fig_first_plane.jpg"), width = 3000, height = 1700, dpi = 200
)

# 3. Numbers quoted in the text
# Single frames: the frame of the figure and frames in which the camera sees one face of
# the stack (0, 5, 10 and 15 s at 29.97 frames per second)
frames <- frame_to_img("toras.mp4", frames = c(1, 150, 300, 450, 665))
tab <- do.call(rbind, lapply(names(frames), function(nm) {
  n_all <- nrow(image_detect_dl(frames[[nm]], model = model_det, conf_threshold = conf,
                                plot = FALSE, verbose = FALSE))
  n_fp <- nrow(image_detect_dl(frames[[nm]], model = model_det, conf_threshold = conf,
                               plot = FALSE, verbose = FALSE, first_plane = TRUE))
  data.frame(frame = nm, detections = n_all, first_plane = n_fp)
}))
print(tab)
write.csv(tab, file.path(fig_dir, "first_plane_frames.csv"), row.names = FALSE)

# Video segment from 18 to 22 s, without and with the filter
vid <- do.call(rbind, lapply(c(FALSE, TRUE), function(fp) {
  r <- video_detect_dl("toras.mp4", model = model_det, conf_threshold = conf,
                       start_time = 18, end_time = 22, show = FALSE, verbose = FALSE,
                       first_plane = fp)
  per <- table(r$detections$frame)
  data.frame(first_plane = fp, frame = as.integer(names(per)), detections = as.integer(per))
}))
print(aggregate(detections ~ first_plane, vid, median))
write.csv(vid, file.path(fig_dir, "first_plane_video.csv"), row.names = FALSE)
