# One part of a flax photo during yolo_dataset_review(model = "sam3", revise_tiles = TRUE):
# labels already in the file (cyan) and objects added in the session (thicker line).
# Uses the drawing code of the editor, so the figure shows what the user sees.
library(pliman)
ns <- asNamespace("pliman")
# Paths are relative to the root of the book repository: run this script from there.
# Videos, datasets and trained models are read from PLIMANDL_DATA (default: data/).
data_dir <- Sys.getenv("PLIMANDL_DATA", "data")
# The flax dataset (fundo_complexo_justo) and its labels before the review are on Zenodo.
photo  <- file.path(data_dir, "fundo_complexo_justo/images/train/img_961.jpg")
before <- file.path(data_dir, "fundo_complexo_justo_before_review/labels/train/img_961.txt")
after  <- file.path(data_dir, "fundo_complexo_justo/labels/train/img_961.txt")

im <- image_import(photo)
W <- dim(im)[1]; H <- dim(im)[2]
read_boxes <- function(f) {
  z <- read.table(f)
  data.frame(index = seq_len(nrow(z)),
             xmin = (z[, 2] - z[, 4] / 2) * W, ymin = (z[, 3] - z[, 5] / 2) * H,
             xmax = (z[, 2] + z[, 4] / 2) * W, ymax = (z[, 3] + z[, 5] / 2) * H,
             class_id = 0L, class_name = "capsule", conf = 1)
}
old <- read_boxes(before)
now <- read_boxes(after)
xy <- c("xmin", "ymin", "xmax", "ymax")
added <- vapply(seq_len(nrow(now)), function(i) {
  !any(ns$.sam3_rv_overlap(as.numeric(now[i, xy]), old[, xy])$iou > 0.3)
}, logical(1))
now$conf[added] <- 0.6                # conf < 1: found by SAM 3
part <- ns$.sam3_rv_tiles(W, H, c(2L, 2L), 60)[[1]]

png("fig_revise_tiles.png", 1500, 1590, res = 165)
ns$.yolo_render_edit_canvas(im, now, list(), "img_961", "train", "detect", rainbow = TRUE,
                            show_points = FALSE, show_labels = FALSE, show_indices = FALSE,
                            mark_new = TRUE, view = part$crop)
co <- part$core + 0.5
rect(co[1], co[3], co[2], co[4], border = "#FFFF00", lty = 2)
mtext("Part 1 of 4", side = 3, line = 0.3, col = "#CC6600", font = 2)
dev.off()
cat(nrow(old), "labels,", sum(added), "added\n")
