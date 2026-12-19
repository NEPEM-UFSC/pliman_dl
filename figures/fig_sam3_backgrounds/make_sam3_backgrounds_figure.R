DIR <- "D:/pliman4/paper/figures/fig_sam3_backgrounds"
# Figure: SAM 3 on four backgrounds (box or point exemplars, detect or segment) and the
# estimated labeling time per capsule. Data from measure_sam3_backgrounds.R and
# estimate_time_per_capsule.R (data/).
suppressMessages(devtools::load_all("D:/Desktop/pliman", quiet = TRUE))
R <- readRDS(file.path(DIR, "data/fig4.rds")); D <- readRDS(file.path(DIR, "data/fig4_time.rds"))
bg_en <- c(grama = "Grass", solo = "Soil", "solo com plantas" = "Soil with\nweeds", granito = "Granite")
J <- jsonlite::fromJSON(file.path(DIR, "data/photos.json"), simplifyVector = FALSE); names(J) <- basename(vapply(J, `[[`, "", "f"))
w <- 400; pad <- 14; lab_w <- 150; cap <- 58; top <- 135; bottom <- 210
TEAL <- "#00c2a8"; RED <- "#ff3b30"; ORANGE <- "#ff8c1a"; YEL <- "#ffd60a"
iou <- function(a, b) { iw <- max(0, min(a[3], b[3]) - max(a[1], b[1])); ih <- max(0, min(a[4], b[4]) - max(a[2], b[2]))
  u <- (a[3]-a[1])*(a[4]-a[2]) + (b[3]-b[1])*(b[4]-b[2]) - iw*ih; if (u > 0) iw*ih/u else 0 }
match <- function(pb, gb) { used <- rep(FALSE, nrow(gb)); ok <- rep(FALSE, nrow(pb))
  for (i in order(-pb$score)) { v <- sapply(seq_len(nrow(gb)), function(k) if (used[k]) 0 else iou(unlist(pb[i, c("xmin","ymin","xmax","ymax")]), gb[k, ]))
    if (max(v) >= 0.5) { used[which.max(v)] <- TRUE; ok[i] <- TRUE } }; list(ok = ok, missed = which(!used)) }
cells <- lapply(R, function(r) { im <- image_import(r$f); W <- dim(im)[1]; H <- dim(im)[2]; h <- round(H * w / W)
  sm <- image_resize(im, width = w, height = h); d <- image_data(sm); rgb <- aperm(array(as.integer(d) / 255, dim(d))[, , 1:3], c(2, 1, 3))
  x <- J[[basename(r$f)]]; g <- do.call(rbind, lapply(x$gt, unlist)); gb <- cbind((g[,1]-g[,3]/2)*W, (g[,2]-g[,4]/2)*H, (g[,1]+g[,3]/2)*W, (g[,2]+g[,4]/2)*H)
  list(W = W, H = H, h = h, rgb = rgb, gb = gb, ix = round(seq(1, W, length.out = w)), iy = round(seq(1, H, length.out = h))) })
mask_img <- function(L, cl, ok) { L <- matrix(as.integer(L), nrow(L)); L <- t(L[cl$ix, cl$iy]); m <- L > 0
  e <- m & (cbind(L[, -1], 0) != L | cbind(0, L[, -ncol(L)]) != L | rbind(L[-1, ], 0) != L | rbind(0, L[-nrow(L), ]) != L)
  bad <- m & (L %in% which(!ok)); out <- cl$rgb
  for (k in 1:3) { ch <- out[, , k]; ct <- col2rgb(TEAL)[k] / 255; cr <- col2rgb(RED)[k] / 255
    ch[m & !bad] <- 0.4 * ch[m & !bad] + 0.6 * ct; ch[bad] <- 0.4 * ch[bad] + 0.6 * cr; ch[e] <- 1; out[, , k] <- ch }; out }
cols <- list(c("box", "detect"), c("box", "segment"), c("point", "detect"), c("point", "segment"))
col_lab <- c("Box · detect", "Box · segment", "Point · detect", "Point · segment")
TW <- lab_w + 4 * w + 5 * pad; TH <- top + sum(sapply(cells, `[[`, "h") + cap + pad) + bottom
for (dev_out in c("png", "pdf")) {
if (dev_out == "png") png(file.path(DIR, "fig_sam3_backgrounds.png"), width = TW, height = TH, res = 110, bg = "white") else
  grDevices::cairo_pdf(file.path(DIR, "fig_sam3_backgrounds.pdf"), width = TW / 110, height = TH / 110)
par(mar = c(0, 0, 0, 0), family = "sans"); plot.new(); plot.window(c(0, TW), c(0, TH), xaxs = "i", yaxs = "i")
text(pad, TH - 28, "SAM 3 (fp32, CUDA GPU) for labeling flax capsules on complex backgrounds", adj = 0, cex = 1.35, font = 2)
text(pad, TH - 56, "2 exemplars per photo (the same capsules given as boxes or as points) · i7-9750H + GTX 1650 4 GB · reference labels are boxes only", adj = 0, cex = 0.82, col = "grey30")
legend_y <- TH - 84; xx <- pad
for (it in list(list(TEAL, "true positive (IoU ≥ 0.5 with the reference)", 15), list(RED, "false positive", 15), list(YEL, "missed capsule", 0), list(ORANGE, "exemplar", 15))) {
  points(xx + 8, legend_y, pch = it[[3]], col = it[[1]], cex = 1.6, lwd = 2); text(xx + 20, legend_y, it[[2]], adj = 0, cex = 0.8); xx <- xx + 40 + strwidth(it[[2]], cex = 0.8) }
for (ci in 1:4) text(lab_w + pad + (ci - 1) * (w + pad) + w / 2, TH - top + 14, col_lab[ci], font = 2, cex = 1)
y <- TH - top
for (bi in seq_along(R)) {
  bg <- names(R)[bi]; r <- R[[bi]]; cl <- cells[[bi]]; f <- cl$W / w; y0 <- y - cl$h
  bl <- strsplit(bg_en[[bg]], "\n")[[1]]
  for (li in seq_along(bl)) text(pad, y0 + cl$h / 2 + 30 + (length(bl) - li) * 22, bl[li], adj = 0, font = 2, cex = 1.05)
  text(pad, y0 + cl$h / 2 + 6, basename(r$f), adj = 0, cex = 0.75, col = "grey35")
  text(pad, y0 + cl$h / 2 - 16, sprintf("%d capsules", r$ngt), adj = 0, cex = 0.8)
  text(pad, y0 + cl$h / 2 - 38, sprintf("encoder %.1f s", r$enc), adj = 0, cex = 0.8, col = "grey25")
  for (ci in 1:4) {
    md <- cols[[ci]][1]; tk <- cols[[ci]][2]; x <- r$res[[paste(md, tk)]]; x0 <- lab_w + pad + (ci - 1) * (w + pad)
    mt <- match(x$boxes, cl$gb)
    if (tk == "segment") rasterImage(mask_img(x$labels, cl, mt$ok), x0, y0, x0 + w, y0 + cl$h, interpolate = TRUE) else {
      rasterImage(cl$rgb, x0, y0, x0 + w, y0 + cl$h, interpolate = TRUE)
      b <- x$boxes; rect(x0 + b$xmin / f, y0 + cl$h - b$ymax / f, x0 + b$xmax / f, y0 + cl$h - b$ymin / f, border = ifelse(mt$ok, TEAL, RED), lwd = 1.6) }
    if (length(mt$missed)) { gm <- cl$gb[mt$missed, , drop = FALSE]
      rect(x0 + gm[, 1] / f - 3, y0 + cl$h - gm[, 4] / f - 3, x0 + gm[, 3] / f + 3, y0 + cl$h - gm[, 2] / f + 3, border = YEL, lwd = 2, lty = 2) }
    if (md == "box") { ex <- r$ex; rect(x0 + ex$xmin / f, y0 + cl$h - ex$ymax / f, x0 + ex$xmax / f, y0 + cl$h - ex$ymin / f, border = ORANGE, lwd = 2.5) } else
      points(x0 + r$pts[, 1] / f, y0 + cl$h - r$pts[, 2] / f, pch = 21, bg = ORANGE, col = "white", cex = 1.5, lwd = 1.5)
    dd <- D[D$bg == bg & D$mode == md & D$task == tk, ]
    text(x0, y0 - 16, sprintf("%d proposed · %d FP · %d missed", x$n, x$fp, x$fn), adj = 0, cex = 0.78, font = 2)
    text(x0, y0 - 37, sprintf("%.1f s/photo · %.2f s/capsule (proposal %.1f s)", dd$total, dd$per_cap, x$sec), adj = 0, cex = 0.74, col = "grey25")
  }
  y <- y0 - cap - pad
}
yb <- bottom - 22
text(pad, yb, "Estimated time per capsule (4 photos, 122 capsules):", adj = 0, font = 2, cex = 0.9)
k <- unique(D[, c("mode", "task")]); xx <- pad + 420
for (i in seq_len(nrow(k))) { s <- D[D$mode == k$mode[i] & D$task == k$task[i], ]
  text(xx, yb, sprintf("%s %s %.2f s", c(box = "box", point = "point")[k$mode[i]], k$task[i], sum(s$total) / sum(s$gt)), adj = 0, cex = 0.88); xx <- xx + 245 }
text(pad, yb - 26, "Reference: manual boxes, 3.24 s per capsule (effort log of 4 flax capsule photos, 80 boxes). Without encoding the next photos in the background, SAM 3 would take 1.11 to 1.19 s per capsule.", adj = 0, cex = 0.78, col = "grey20")
notes <- c(
  "Time per photo = human + machine + encoder wait. Human: 4.6 s per photo + 1.4 s per click (box = 2 clicks, point = 1) + 3.0 s per correction (false positive or missed capsule),",
  "    fitted to the effort logs of 65 photos labeled with PerSAM (R² = 0.92). Machine: the proposal (image features already cached) and one re-segmentation per kind of correction.",
  "Encoder wait: a background process encodes each photo while the previous one is reviewed; only the part longer than the human + machine time counts (fp32 encoder ~15 s on this GPU).",
  "The first photo of a session adds ~15 s for the encoder and ~10 s to start the background process. While the background process uses the GPU, each correction can take 1 to 2 s longer.",
  "False positives may include capsules missing from the reference. Segment is not scored on mask shape (the reference has boxes only).")
for (i in seq_along(notes)) text(pad, yb - 50 - (i - 1) * 20, notes[i], adj = 0, cex = 0.7, col = "grey40")
dev.off()
}
cat("ok", TW, TH, "\n")
