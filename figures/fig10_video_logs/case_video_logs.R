# Case Study 5: counting logs in stacks with video_detect_dl() (toras.mp4).
# Writes to figures/fig10_video_logs/:
#   toras_tracked.mp4        annotated video (default tracker)
#   case_video_logs.rds      result of the annotated run and of every tracker
#   case_video_trackers.csv  counts, identities and time per frame of each tracker
#   fig_video_logs.jpg       three frames of the annotated video (Figure)
#
#   Rscript figures/fig10_video_logs/case_video_logs.R   (from the book root)
suppressPackageStartupMessages(library(pliman))
# Paths are relative to the root of the book repository: run this script from there.
# Videos, datasets and trained models are read from PLIMANDL_DATA (default: data/).
data_dir <- Sys.getenv("PLIMANDL_DATA", "data")
fig_dir <- normalizePath("figures/fig10_video_logs", winslash = "/")  # before setwd()
setwd(data_dir)

res <- yolo_results("wood_log_model")        # custom detector trained on log ends

common <- list(
  video                  = "toras.mp4",
  model                  = res$model_file,
  conf_threshold         = 0.30,
  roi                    = c(0.5, 1),          # right half of the frame, cropped before inference
  roi_orientation        = "vertical",
  count_line             = 0.5,                # vertical gate at the centre of the frame
  count_line_orientation = "vertical",
  track                  = TRUE,
  min_frames             = 10L,
  engine                 = "gpu",
  show                   = FALSE,
  verbose                = FALSE
)

# 1. Annotated video with the default tracker ("ocsort_byte")
logs <- do.call(video_detect_dl, c(common, list(
  output              = file.path(fig_dir, "toras_tracked.mp4"),
  roi_label           = "WOOD LOG DETECTOR",
  hud_pos             = "top-left",
  trail               = FALSE,
  show_box            = FALSE,                 # centroids only: legible in dense stacks
  show_point          = TRUE,
  point_radius        = 8,
  show_text           = FALSE,
  show_class          = FALSE,
  text_size_objects   = 2,
  text_size_telemetry = 1.5,
  text_size_roi       = 2,
  telemetry           = "detailed"
)))
print(logs)

# 2. Every tracker on the same video (no drawing or encoding)
trk <- c("ocsort_byte", "ocsort", "bytetrack", "sort", "simple")
runs <- lapply(trk, function(tn) {
  r <- do.call(video_detect_dl, c(common, list(tracker = tn, save_video = FALSE,
                                               telemetry = "none")))
  tm <- r$timings
  data.frame(tracker = tn, counted = r$total_counted,
             forward = r$forward_count %||% 0L, backward = r$backward_count %||% 0L,
             identities = length(unique(r$detections$id)),
             infer_ms = tm$ms_per_frame[tm$stage == "infer"],
             track_ms = tm$ms_per_frame[tm$stage == "track"],
             total_ms = tm$ms_per_frame[tm$stage == "total"])
})
tab <- do.call(rbind, runs)
print(tab, row.names = FALSE)
utils::write.csv(tab, file.path(fig_dir, "case_video_trackers.csv"), row.names = FALSE)
saveRDS(list(annotated = logs, trackers = tab), file.path(fig_dir, "case_video_logs.rds"))
