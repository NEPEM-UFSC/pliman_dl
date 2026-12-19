# Shared setup sourced by every chapter of the book.
#
# Data: small images ship in data/. Videos, datasets and trained models are
# deposited on Zenodo and fetched on demand by get_data(). Set the environment
# variable PLIMANDL_DATA (or options(plimandl.data = ...)) to use a local copy.

.book_root <- normalizePath(
  if (file.exists("_quarto.yml")) "." else
    Sys.getenv("QUARTO_PROJECT_DIR", "."),
  winslash = "/", mustWork = FALSE
)

# Zenodo record holding the large assets (videos, datasets, trained models).
# Fill in once the deposit is published.
.zenodo_record <- Sys.getenv("PLIMANDL_ZENODO", "")

plimandl_data_dir <- function() {
  d <- getOption("plimandl.data", Sys.getenv("PLIMANDL_DATA", ""))
  if (!nzchar(d)) d <- file.path(.book_root, "data")
  normalizePath(d, winslash = "/", mustWork = FALSE)
}

#' Return the local path of a data asset, downloading it from Zenodo if needed.
get_data <- function(file) {
  dest <- file.path(plimandl_data_dir(), file)
  if (file.exists(dest)) return(dest)
  if (!nzchar(.zenodo_record)) {
    stop("'", file, "' is not in ", plimandl_data_dir(),
         ". Download it from the Zenodo record listed in the Preface, ",
         "or set PLIMANDL_DATA to a folder that holds it.", call. = FALSE)
  }
  url <- sprintf("https://zenodo.org/records/%s/files/%s?download=1",
                 .zenodo_record, utils::URLencode(basename(file)))
  dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
  utils::download.file(url, dest, mode = "wb", quiet = TRUE)
  man <- file.path(.book_root, "data_manifest.csv")
  if (file.exists(man)) {
    m <- utils::read.csv(man)
    ref <- m$md5[m$file == file]
    if (length(ref) == 1 && !identical(unname(tools::md5sum(dest)), ref)) {
      unlink(dest)
      stop("Checksum mismatch for '", file, "'.", call. = FALSE)
    }
  }
  dest
}

#' Path of a figure or script shipped with the book (created folders as needed).
fig_path <- function(x) {
  p <- file.path(.book_root, "figures", x)
  dir.create(dirname(p), recursive = TRUE, showWarnings = FALSE)
  p
}

#' Argument table of a pliman function, generated from its installed help page.
#'
#' The table is built from the Rd file, so it always matches the installed
#' version of pliman: names, defaults (from the function's formals) and the
#' documented description of every argument.
arg_table <- function(fun, pkg = "pliman", args = NULL) {
  rd_text <- function(x) {
    tag <- attr(x, "Rd_tag")
    if (is.character(x)) return(paste(x, collapse = ""))
    if (!is.null(tag) && tag %in% c("\\code", "\\verb")) return(paste0("`", paste(vapply(x, rd_text, ""), collapse = ""), "`"))
    if (!is.null(tag) && tag %in% c("\\emph", "\\strong", "\\bold")) return(paste0("*", paste(vapply(x, rd_text, ""), collapse = ""), "*"))
    if (!is.null(tag) && tag == "\\link") return(paste(vapply(x, rd_text, ""), collapse = ""))
    if (!is.null(tag) && tag == "\\item" && length(x) == 0) return("\n- ")
    paste(vapply(x, rd_text, ""), collapse = "")
  }
  db <- tools::Rd_db(pkg)
  hit <- NULL
  for (rd in db) {
    al <- unlist(lapply(rd[vapply(rd, function(e) identical(attr(e, "Rd_tag"), "\\alias"), TRUE)], rd_text))
    if (fun %in% trimws(al)) { hit <- rd; break }
  }
  if (is.null(hit)) {
    return(knitr::asis_output(sprintf(
      "\n> The argument table of `%s()` is generated from the installed help page; it requires a version of **%s** that documents this function.\n",
      fun, pkg)))
  }
  argsec <- hit[vapply(hit, function(e) identical(attr(e, "Rd_tag"), "\\arguments"), TRUE)][[1]]
  items <- argsec[vapply(argsec, function(e) identical(attr(e, "Rd_tag"), "\\item"), TRUE)]
  nm <- vapply(items, function(i) trimws(rd_text(i[[1]])), "")
  ds <- vapply(items, function(i) gsub("\\s+", " ", trimws(rd_text(i[[2]]))), "")
  f <- tryCatch(formals(getExportedValue(pkg, fun)), error = function(e) NULL)
  dflt <- vapply(nm, function(n) {
    parts <- trimws(strsplit(n, ",")[[1]])
    v <- vapply(parts, function(p) {
      if (is.null(f) || !p %in% names(f)) return("")
      # deparse() of an argument without default returns ""
      paste(deparse(f[[p]], width.cutoff = 500L), collapse = " ")
    }, "")
    paste(unique(v[nzchar(v)]), collapse = "; ")
  }, "")
  out <- data.frame(Argument = paste0("`", nm, "`"),
                    Default = ifelse(nzchar(dflt), paste0("`", gsub("`", "", dflt), "`"), ""),
                    Description = gsub("\\|", "\\\\|", ds), check.names = FALSE)
  if (!is.null(args)) out <- out[nm %in% args, , drop = FALSE]
  knitr::kable(out, row.names = FALSE,
               caption = sprintf("Arguments of `%s()` (generated from the help page of %s %s).",
                                 fun, pkg, as.character(utils::packageVersion(pkg))))
}

knitr::opts_chunk$set(
  comment = "#>", collapse = FALSE, dev = "png", dpi = 200,
  out.width = "100%", fig.align = "center", message = FALSE, warning = FALSE
)

.pliman_ok <- tryCatch({
  suppressPackageStartupMessages(library(pliman))
  TRUE
}, error = function(e) {
  # Without pliman the book still renders: chunks show their code but are not run.
  # Say so loudly: a silent fallback hides, e.g., Quarto picking another R version
  # (set QUARTO_R to the bin folder of the R that has pliman installed).
  warning("pliman could not be loaded in R ", getRversion(), " (",
          conditionMessage(e), "); chunks are shown but not run.", call. = FALSE)
  message("WARNING: pliman not loaded (R ", getRversion(), "): ", conditionMessage(e))
  FALSE
})
if (!.pliman_ok) knitr::opts_chunk$set(eval = FALSE)
