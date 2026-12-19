# SAM 3 (fp32, CUDA) on 4 backgrounds: box or point exemplars, detect or segment.
# Photos and reference boxes: data/photos.json (fundo_complexo set, read only).
DIR <- "D:/pliman4/paper/figures/fig_sam3_backgrounds"
suppressMessages(devtools::load_all("D:/Desktop/pliman", quiet = TRUE))
options(pliman.sam3_precision = "fp32")
J <- jsonlite::fromJSON(file.path(DIR, "data/photos.json"), simplifyVector = FALSE)
names(J) <- basename(vapply(J, `[[`, "", "f"))
sel <- c(grama = "img_925.jpg", solo = "img_808.jpg", "solo com plantas" = "img_893.jpg", granito = "img_814.jpg")
iou <- function(a, b) { iw <- max(0, min(a[3], b[3]) - max(a[1], b[1])); ih <- max(0, min(a[4], b[4]) - max(a[2], b[2]))
  u <- (a[3]-a[1])*(a[4]-a[2]) + (b[3]-b[1])*(b[4]-b[2]) - iw*ih; if (u > 0) iw*ih/u else 0 }
tp_of <- function(pb, gb) { if (!nrow(pb)) return(0); used <- rep(FALSE, nrow(gb)); tp <- 0
  for (i in order(-pb$score)) { v <- sapply(seq_len(nrow(gb)), function(k) if (used[k]) 0 else iou(unlist(pb[i, c("xmin","ymin","xmax","ymax")]), gb[k, ]))
    if (max(v) >= 0.5) { used[which.max(v)] <- TRUE; tp <- tp + 1 } }; tp }
tm <- function(expr) { t0 <- Sys.time(); v <- force(expr); list(v = v, s = as.numeric(difftime(Sys.time(), t0, units = "secs"))) }
out <- list()
for (bg in names(sel)) {
  x <- J[[sel[[bg]]]]; im <- image_import(x$f); W <- dim(im)[1]; H <- dim(im)[2]; m <- image_data(im)
  g <- do.call(rbind, lapply(x$gt, unlist)); gb <- cbind((g[,1]-g[,3]/2)*W, (g[,2]-g[,4]/2)*H, (g[,1]+g[,3]/2)*W, (g[,2]+g[,4]/2)*H)
  ei <- unlist(x$ex); ex <- data.frame(xmin = gb[ei,1], ymin = gb[ei,2], xmax = gb[ei,3], ymax = gb[ei,4]); pts <- cbind(g[ei,1]*W, g[ei,2]*H)
  r0 <- tm(.run_sam3(m, boxes = ex, engine = "gpu", verbose = FALSE, mask = FALSE))
  enc <- r0$v$timing[["vision"]]
  res <- list()
  for (mode in c("box", "point")) for (task in c("detect", "segment")) {
    call <- function() if (mode == "box") .run_sam3(m, boxes = ex, engine = "gpu", verbose = FALSE, mask = task == "segment") else
      .run_sam3(m, points = pts, engine = "gpu", verbose = FALSE, mask = task == "segment")
    invisible(call()); rr <- tm(call())   # second call: sessions warm, features cached
    n <- nrow(rr$v$boxes); tp <- tp_of(rr$v$boxes, gb)
    res[[paste(mode, task)]] <- list(mode = mode, task = task, sec = rr$s, n = n, tp = tp, fp = n - tp, fn = nrow(gb) - tp,
      labels = if (task == "segment") as.matrix(rr$v$labels) else NULL, boxes = rr$v$boxes, ex_used = rr$v$exemplar_boxes)
    cat(sprintf("%-17s %-5s %-7s n=%3d GT=%3d TP=%3d FP=%2d FN=%2d  %.2f s\n", bg, mode, task, n, nrow(gb), tp, n - tp, nrow(gb) - tp, rr$s))
  }
  cat(sprintf("%-17s encoder %.1f s (first call total %.1f s)\n", bg, enc, r0$s))
  out[[bg]] <- list(f = x$f, ngt = nrow(gb), ex = ex, pts = pts, enc = enc, first = r0$s, res = res)
}
saveRDS(out, file.path(DIR, "data/fig4.rds"))
