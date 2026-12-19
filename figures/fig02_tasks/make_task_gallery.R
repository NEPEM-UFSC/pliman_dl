# Thumbnails of every image task of pliman 4.0 on the same scene (farm.jpg),
# used by Figure_tasks.tex (flowchart of task functions).
#
# Output: figures/fig02_tasks/<n>_<task>.png (one PNG per task, same aspect ratio as the
#         input) and summary.txt (counts quoted in the text)
#
# Run:  Rscript D:/pliman4/paper/figures/fig02_tasks/make_task_gallery.R

suppressMessages(library(pliman))

if (!exists("out_dir")) out_dir <- "D:/pliman4/paper/figures/fig02_tasks"
farm <- image_import(file.path("D:/pliman4/paper/figures/fig02_tasks", "farm.jpg"))
W <- dim(farm)[1]; H <- dim(farm)[2]           # EBImage: dim[1] = width
thumb_w <- 900
thumb_h <- round(thumb_w * H / W)

save_thumb <- function(name, expr) {
  f <- file.path(out_dir, paste0(name, ".png"))
  png(f, width = thumb_w, height = thumb_h, res = 150)
  par(mar = c(0, 0, 0, 0))
  on.exit(dev.off())
  force(expr)
  cli::cli_alert_success("{.file {f}}")
}

log <- character()
add_log <- function(...) log <<- c(log, paste0(...))

# 0. Input -------------------------------------------------------------------
save_thumb("0_input", plot(farm))

# 1. Salient segmentation ----------------------------------------------------
sal <- image_segment_dl(farm, model = "rmbg-1.4", plot = FALSE)
save_thumb("1_salient", plot(sal))
add_log("salient (rmbg-1.4): foreground mask")

# 2. Object detection --------------------------------------------------------
det <- image_detect_dl(farm, model = "yolo26x", plot = FALSE)
save_thumb("2_detection", plot(det, show_text = FALSE))
add_log("detection (yolo26x): ", nrow(det), " objects")

# 3. Instance segmentation ---------------------------------------------------
seg <- image_segment_dl(farm, model = "yolo26x-seg",
                        box_threshold = 0.30, plot = FALSE)
save_thumb("3_instance", plot(seg, show_id = FALSE, show_class = FALSE,
                              show_conf = FALSE))
add_log("instance (yolo26x-seg): ", nrow(seg$results), " objects")

# 4. Semantic segmentation ---------------------------------------------------
sem <- image_segment_dl(farm, model = "yolo26x-sem", plot = FALSE)
save_thumb("4_semantic", plot(sem, rainbow = FALSE, show_text = FALSE))
add_log("semantic (yolo26x-sem): ",
        length(unique(as.vector(sem$semantic_map))), " classes")

# 5. Panoptic segmentation ---------------------------------------------------
pan <- image_panoptic_dl(farm, model = "mask2former-swin-t", plot = FALSE)
save_thumb("5_panoptic", plot(pan, type = "instance", show_text = FALSE,
                              border_width = 0.6))
add_log("panoptic (mask2former-swin-t): ", nrow(pan$segments), " segments, ",
        sum(pan$segments$is_thing), " things, ",
        sum(!pan$segments$is_thing), " stuff")

# 6. Prompted segmentation ---------------------------------------------------
pro <- image_segment_dl(farm, model = "grounded-sam", prompt = "dog",
                        bbox = TRUE, plot = FALSE)
save_thumb("6_prompted", plot(pro))
add_log("prompted (grounded-sam, 'dog'): ", nrow(pro$results), " objects")

# 7. Pose estimation ---------------------------------------------------------
save_thumb("7_pose", pose <- image_pose_dl(farm, model = "yolo26x-pose",
                                           show_text = FALSE, plot = TRUE,
                                           bbox = FALSE,
                                           kpt_radius = 2.5))
add_log("pose (yolo26x-pose): ", nrow(pose$boxes), " people, 17 keypoints each")

# 8. Monocular depth estimation ---------------------------------------------
dep <- image_depth_dl(farm, model = "depth-anything-v2", plot = T)
save_thumb("8_depth", plot(dep))
add_log("depth (depth-anything-v2): relative depth map, ",
        paste(dim(attr(dep, "depth")), collapse = " x "), " px")

writeLines(log, file.path(out_dir, "summary.txt"))
cat(log, sep = "\n")
