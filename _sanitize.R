# Post-render step (see _quarto.yml): replace the home folder of the machine that
# rendered the book with "~" in the rendered pages and in the frozen outputs, so
# printed paths (model cache, session tables) do not expose a local user name.
home <- Sys.getenv(if (.Platform$OS.type == "windows") "USERPROFILE" else "HOME")
home <- normalizePath(home, winslash = "/", mustWork = FALSE)
if (nzchar(home) && home != "/") {
  pats <- unique(c(home, gsub("/", "\\\\", home, fixed = TRUE),
                   gsub("/", "\\\\\\\\", home, fixed = TRUE)))
  files <- c(list.files("_book", "\\.(html|json)$", recursive = TRUE, full.names = TRUE),
             list.files("_freeze", "\\.json$", recursive = TRUE, full.names = TRUE))
  for (f in files) {
    x <- readLines(f, warn = FALSE, encoding = "UTF-8")
    y <- x
    for (p in pats) y <- gsub(p, "~", y, fixed = TRUE)
    if (!identical(x, y)) writeLines(y, f, useBytes = TRUE)
  }
}
