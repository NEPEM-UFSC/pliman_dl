# Helpers for the augmentation gallery (Chapter 7, "Augmentation").
#
# aug_run()      copies the four-photo flax dataset (data/flax_aug) to a temporary folder,
#                runs yolo_dataset_augment() with only the operators given in `...`, and
#                returns the augmented image of one photo with the labels the function wrote.
# aug_scramble() the same for yolo_dataset_scramble(), which writes new negative images.
# aug_panel()    draws the original and the augmented images side by side, each with its
#                YOLO boxes, so the effect on the pixels and on the labels is visible.

aug_src <- get_data("flax_aug")      # 4 photos of flax capsules, 800 x 800 px, reviewed labels
aug_all <- c("img_801", "img_865", "img_907", "img_794")

aug_read <- function(img, lbl) {
  im <- jpeg::readJPEG(img)
  ln <- if (file.exists(lbl)) readLines(lbl, warn = FALSE) else character()
  ln <- ln[nzchar(trimws(ln))]
  bx <- if (length(ln)) utils::read.table(text = ln)[, 2:5] else
    data.frame(V2 = numeric(), V3 = numeric(), V4 = numeric(), V5 = numeric())
  names(bx) <- c("x", "y", "w", "h")
  list(img = im, boxes = bx, file = basename(img))
}

aug_copy <- function(photos) {
  tmp <- tempfile("aug_")
  for (d in c("images/train", "labels/train")) {
    dir.create(file.path(tmp, d), recursive = TRUE)
    ext <- if (startsWith(d, "images")) ".jpg" else ".txt"
    file.copy(file.path(aug_src, d, paste0(photos, ext)), file.path(tmp, d))
  }
  file.copy(file.path(aug_src, "data.yaml"), tmp)
  tmp
}

# Every operator is off unless given in `...` (rotate is on by default in the function).
# max_ops = c(99, 99) applies all the operators that were switched on.
aug_run <- function(..., photo = "img_801", photos = photo, seed = 1) {
  tmp <- aug_copy(photos)
  on.exit(unlink(tmp, recursive = TRUE))
  args <- utils::modifyList(list(rotate = FALSE, max_ops = c(99, 99)), list(...))
  do.call(yolo_dataset_augment,
          c(list(data = tmp, copies = 1L, seed = seed, verbose = FALSE,
                 progress = FALSE), args))
  out <- list.files(file.path(tmp, "images/train"),
                    pattern = paste0("^", photo, "_aug"), full.names = TRUE)[1]
  aug_read(out, file.path(tmp, "labels/train", sub("\\.jpg$", ".txt", basename(out))))
}

aug_scramble <- function(..., photo = "img_801", seed = 1) {
  tmp <- aug_copy(photo)
  on.exit(unlink(tmp, recursive = TRUE))
  yolo_dataset_scramble(tmp, n = 1, train_prop = 1, seed = seed, verbose = FALSE, ...)
  out <- list.files(tmp, pattern = "^scramble_.*\\.jpg$", recursive = TRUE,
                    full.names = TRUE)[1]
  lbl <- sub("\\.jpg$", ".txt", sub("/images/", "/labels/", out))
  aug_read(out, lbl)
}

aug_original <- function(photo = "img_801") {
  aug_read(file.path(aug_src, "images/train", paste0(photo, ".jpg")),
           file.path(aug_src, "labels/train", paste0(photo, ".txt")))
}

# zoom = c(x1, x2, y1, y2), fractions of width and height from the top-left corner;
# used only for operators that keep the geometry (noise, blur, cutout).
aug_plot1 <- function(x, title, col = "#FFD60A", zoom = NULL) {
  im <- x$img; b <- x$boxes
  if (!is.null(zoom)) {
    W0 <- dim(im)[2]; H0 <- dim(im)[1]
    c1 <- max(1, round(zoom[1] * W0)); c2 <- round(zoom[2] * W0)
    r1 <- max(1, round(zoom[3] * H0)); r2 <- round(zoom[4] * H0)
    im <- im[r1:r2, c1:c2, , drop = FALSE]
    sx <- W0 / (c2 - c1 + 1); sy <- H0 / (r2 - r1 + 1)
    b$x <- (b$x - (c1 - 1) / W0) * sx; b$w <- b$w * sx
    b$y <- (b$y - (r1 - 1) / H0) * sy; b$h <- b$h * sy
    b <- b[b$x + b$w / 2 > 0 & b$x - b$w / 2 < 1 & b$y + b$h / 2 > 0 & b$y - b$h / 2 < 1, ]
  }
  W <- dim(im)[2]; H <- dim(im)[1]
  plot.new(); plot.window(c(0, W), c(0, H), asp = 1, xaxs = "i", yaxs = "i")
  rasterImage(im, 0, 0, W, H)
  rect(0, 0, W, H, border = "grey75", lwd = 0.6)
  if (nrow(b)) rect((b$x - b$w / 2) * W, (1 - b$y - b$h / 2) * H,
                    (b$x + b$w / 2) * W, (1 - b$y + b$h / 2) * H,
                    border = col, lwd = if (is.null(zoom)) 1 else 1.6)
  title(main = title, font.main = 1, cex.main = 1.05, line = 0.4)
  mtext(if (is.null(zoom)) sprintf("%d boxes", nrow(x$boxes)) else "zoomed detail",
        side = 1, line = 0.2, cex = 0.8, col = "grey35")
}

# panels: named list of results; the names are the panel titles.
aug_panel <- function(panels, photo = "img_801", ncol = NULL, original = TRUE,
                      zoom = NULL) {
  if (original) panels <- c(list(Original = aug_original(photo)), panels)
  if (is.null(ncol)) ncol <- min(length(panels), 3L)
  op <- par(mfrow = c(ceiling(length(panels) / ncol), ncol),
            mar = c(1.25, 0.3, 1.6, 0.3))
  on.exit(par(op))
  for (i in seq_along(panels))
    aug_plot1(panels[[i]], names(panels)[i], zoom = zoom,
              col = if (i == 1 && original) "#00E5FF" else "#FFD60A")
}

# Readable title from the operator tag that yolo_dataset_augment() writes in the file
# name, e.g. "img_801_aug3_rot_12_bright.jpg" -> "rotate -12° + bright".
aug_ops_title <- function(file) {
  tag <- sub("^.*_aug[0-9]+_?", "", sub("\\.jpg$", "", file))
  tag <- gsub("rot_([0-9]+)", "rotate -\\1\u00b0", tag)
  tag <- gsub("rot([0-9]+)", "rotate \\1\u00b0", tag)
  tag <- gsub("cutout_object|cutout_image", "cutout", tag)
  tag <- gsub("scale([0-9])([0-9]+)", "scale \\1.\\2", tag)
  tag <- sub("^fliph", "flip h", sub("^flipv", "flip v", tag))
  tag <- gsub("_fliph", "_flip h", gsub("_flipv", "_flip v", tag))
  gsub("_", " + ", tag)
}
