# Time per capsule: human time (fit_human_time.R) + machine time + encoder wait not hidden by
# the review of the previous photo.
DIR <- "figures/fig_sam3_backgrounds"   # run from the book root
R <- readRDS(file.path(DIR, "data/fig4.rds"))
rows <- list()
for (bg in names(R)) { r <- R[[bg]]
  for (k in names(r$res)) { x <- r$res[[k]]
    clicks <- if (x$mode == "box") 4 else 2
    corr <- x$fp + x$fn
    human <- 4.55 + 1.36 * clicks + 3.00 * corr
    rerun <- (x$fn > 0) * (x$sec + 0.4) + (x$fp > 0) * x$sec
    machine <- x$sec + rerun
    wait <- max(0, r$enc - (human + machine))
    tot <- human + machine + wait
    rows[[length(rows) + 1]] <- data.frame(bg = bg, mode = x$mode, task = x$task, gt = r$ngt, n = x$n, fp = x$fp, fn = x$fn,
      human = human, machine = machine, wait = wait, total = tot, per_cap = tot / r$ngt, no_prefetch = (human + machine + r$enc) / r$ngt)
  } }
d <- do.call(rbind, rows); d[, 8:13] <- round(d[, 8:13], 2); print(d, row.names = FALSE)
cat("\nPor método (soma das 4 fotos / soma das cápsulas):\n")
for (k in unique(paste(d$mode, d$task))) { s <- d[paste(d$mode, d$task) == k, ]
  cat(sprintf("%-14s %.2f s/cápsula (sem adiantamento %.2f) | espera do encoder total %.1f s\n", k, sum(s$total) / sum(s$gt), sum(s$no_prefetch * s$gt) / sum(s$gt), sum(s$wait))) }
saveRDS(d, file.path(DIR, "data/fig4_time.rds"))
