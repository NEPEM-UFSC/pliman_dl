# Figure of Case Study 5 (and Supplementary Material, "Rendering options in one frame"):
# the same frame of toras.mp4 rendered in six ways (a)-(f), plus the temporal dynamics (g).
#
# Writes to figures/fig10_video_logs/:
#   toras_det.mp4, toras_box.mp4, toras_points.mp4,
#   toras_trail.mp4, toras_heatmap.mp4, toras_seg.mp4      annotated videos
#   fig_video_logs.png         panels (a)-(f), same frame of each video, and
#                              (g) log abundance over time spanning both columns
#   case_video_logs.rds        the six results of video_detect_dl()
#
# Run in R / RStudio (each video takes about 1 min on the GPU):
#   source("figures/fig10_video_logs/make_video_logs_figure.R")   # from the book root
# After the first run, only the assembly (step 3) needs to be repeated to try another
# frame: set `remake_videos <- FALSE` and change `frame`.

library(pliman)
# Paths are relative to the root of the book repository: run this script from there.
# Videos, datasets and trained models are read from PLIMANDL_DATA (default: data/).
fig_dir <- normalizePath("figures/fig10_video_logs", winslash = "/")  # absolute: still valid after setwd()
root    <- normalizePath(Sys.getenv("PLIMANDL_DATA", "data"), winslash = "/")
setwd(root)                                           # yolo_results() looks here
video   <- file.path(root, "toras.mp4")
model_det     <- yolo_results("wood_log_model")$model_file   # detection model
model_seg <- yolo_results("wood_log_seg_model")$model_file


mos <- image_input(file.path(fig_dir, "toras_mos.jpg"))
plot(mos)

det <-
  image_detect_sahi(mos,
                    model = model_det,
                    conf_threshold = 0.7,
                    plot = FALSE,
                    show_box = FALSE,
                    show_point = TRUE,
                    save_image = TRUE,
                    point_size = 0.85,
                    first_plane = TRUE,
                    output = file.path(fig_dir, "toras_mos_det.jpg"),
                    show_text = FALSE)

rev <- image_review_dl(det)
plot(rev)



video_detect(
  video = video,
  model = model_det,
  conf_threshold = 0.8,
  output = file.path(fig_dir, "toras_first_plane_count.mp4"),
  stabilize = FALSE,
  first_plane = TRUE,
  first_plane_every = 2,
  show_point = TRUE,
  roi = c(0.7, 1),
  roi_orientation = "vertical",
  text_size_roi = 2,
  count_line = 0.7,
  count_line_orientation = "vertical",
  roi_label = "WOOD LOG SEGMENTER",
  text_size_telemetry = 1.8,
  hud_pos = "top-left",
  telemetry = "detailed",
  track = TRUE,
  min_frames = 3
)

frame         <- 410                                         # frame shown in every panel
remake_videos <- TRUE

# ------------------------------------------------------------------ 1. settings
# common to every panel
base <- list(video = video, model = model_det, conf_threshold = 0.40,
             engine = "gpu", show = FALSE, show_text = FALSE, show_class = FALSE,
             hide_counted = FALSE, lwd = 3, bitrate = 50, stabilize = FALSE)                           # keep counted logs visible
# region of interest, counting gate and tracking (panels b-f)
gate <- list(roi = c(0.7, 1), roi_orientation = "vertical",
             roi_label = "WOOD LOG DETECTOR", text_size_roi = 2, count_line = 0.7,
             count_line_orientation = "vertical", track = TRUE, min_frames = 3L, stabilize = FALSE)

panels <- list(
  # (a) detection only, whole frame, thin boxes
  det     = list(output = file.path(fig_dir, "toras_det.mp4"), track = FALSE,
                 telemetry = "none"),
  # (b) region of interest, counting gate and detailed vertical telemetry HUD, thin boxes
  box     = c(gate, list(output = file.path(fig_dir, "toras_box.mp4"),
                         # HUD moved below the panel letter; at 2.5 the card is taller
                         # than the 1080-px frame and gets clipped (ROI OCC overlaps FLOW TREND)
                         telemetry = "detailed",
                         hud_pos = "0.01,0.11",
                         text_size_telemetry = 1.8)),
  # (c) centroids coloured by identity; counted logs flash
  points  = c(gate, list(output = file.path(fig_dir, "toras_points.mp4"),
                         show_box = FALSE, show_point = TRUE, point_radius = 8,
                         flash_counted = TRUE, telemetry = "none")),
  # (d) trajectories (motion trails) of the tracked logs
  trail   = c(gate, list(output = file.path(fig_dir, "toras_trail.mp4"),
                         show_box = FALSE, show_point = TRUE, point_radius = 6,
                         trail = TRUE, telemetry = "none")),
  # (e) spatial density heatmap (heatmap_alpha = 0.75 by default) + centroids inside ROI
  heatmap = c(gate, list(output = file.path(fig_dir, "toras_heatmap.mp4"),
                         heatmap = TRUE, show_box = FALSE, show_point = TRUE,
                         point_radius = 8, telemetry = "none")),
  # (f) instance segmentation masks (model_seg) + tracked masks inside ROI
  seg     = c(gate, list(model = model_seg,
                         output = file.path(fig_dir, "toras_seg.mp4"),
                         mask = TRUE, alpha = 0.55,
                         show_box = FALSE, show_point = FALSE,
                         roi_label = "WOOD LOG SEGMENTER",
                         hud_pos = "0.01,0.11",
                         text_size_telemetry = 1.8,
                         telemetry = "detailed")),
  segheat     = c(gate, list(model = model_seg,
                             output = file.path(fig_dir, "toras_first_plane.mp4"),
                             stabilize = FALSE,
                             first_plane = TRUE,
                             first_plane_every = 2,
                             mask = TRUE,
                             alpha = 0.55,
                             show_box = FALSE,
                             show_point = FALSE,
                             roi_label = "WOOD LOG SEGMENTER",
                             hud_pos = "0.01,0.11",
                             text_size_telemetry = 1.8,
                             telemetry = "detailed",
                             track = TRUE,
                             heatmap = TRUE))
)

# ------------------------------------------------------------------ 2. annotated videos
rds <- file.path(fig_dir, "case_video_logs.rds")
if (remake_videos || !file.exists(rds)) {
  runs <- list()
  for (nm in names(panels)) {
    cli::cli_h2("Panel {nm}")
    # Merge base and panel-specific arguments so panels$seg overrides `model = model_seg`
    call_args <- utils::modifyList(base, panels[[nm]])
    runs[[nm]] <- do.call(video_detect_dl, call_args)
  }
  saveRDS(runs, rds)
} else {
  runs <- readRDS(rds)
}
cli::cli_alert_info("Logs counted (panel c): {runs$points$total_counted}")

# ------------------------------------------------------------------ 3. figure
videos <- list.files(pattern = ".mp4", path = fig_dir, full.names = TRUE)
imgs <- lapply(videos, function(p) frame_to_img(p, frames = frame))
image_combine(imgs)

# (a)-(f) in a 3 x 2 grid and (g) the abundance over time spanning both columns.
# The file size follows the frames; for the journal column use width = 17, units = "cm", dpi = 600.
image_combine(imgs, plot(runs$points, type = "abundance"),
              design = "AB\nCD\nFE\nGG",
              heights = c(1, 1, 1, 0.85),
              tag_levels = "a",
              cex = 1.2,
              mar = 0.05,
              width = 17,
              units = "cm",
              file = file.path(fig_dir, "fig_video_logs.png"),
              dpi = 600)
