# Human time per action, fitted to the effort logs of the PerSAM study (65 photos).
# Effort logs are read from PLIMANDL_DATA (default: data/), run from the book root.
w <- file.path(Sys.getenv("PLIMANDL_DATA", "data"), "persam_effort/work")
m <- read.csv(file.path(w, "ds_manual/annotation_log.csv")); cat("manual: n", nrow(m), "s/caixa", round(sum(m$seconds)/sum(m$final), 2), "\n")
p <- rbind(read.csv(file.path(w, "ds_persam/annotation_log.csv")), read.csv(file.path(w, "ds_persam_0942/annotation_log.csv")))
p$human <- p$seconds - p$infer_sec; p$corr <- p$removed + p$added
print(p[, c("image","human","exemplar_clicks","corr","removed","added","threshold_changes","resamples","final")])
f <- lm(human ~ exemplar_clicks + corr + threshold_changes + resamples, p); print(round(coef(summary(f)), 2))
cat("R2", summary(f)$r.squared, "\n")
