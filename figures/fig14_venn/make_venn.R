# Script to generate Figure_venn.pdf and Figure_venn.png for pliman 4.0 manuscript
# Run from the book root.
out_dir <- "figures/fig14_venn"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

draw_venn <- function() {
  par(mar = c(0.15, 0.15, 0.15, 0.15), bg = "white", family = "sans")
  plot(NULL, xlim = c(-4.85, 4.85), ylim = c(-4.75, 4.10), asp = 1,
       axes = FALSE, xlab = "", ylab = "")

  theta <- seq(0, 2 * pi, length.out = 360)
  r <- 2.88

  # Circle centers (equilateral layout around center (0, 0.05))
  cx <- c(-1.62,  1.62,  0.00)
  cy <- c( 0.98,  0.98, -1.62)

  cols_fill <- c(
    adjustcolor("#2B6CB0", alpha.f = 0.15),
    adjustcolor("#2F855A", alpha.f = 0.15),
    adjustcolor("#C05621", alpha.f = 0.15)
  )
  cols_border <- c("#2B6CB0", "#2F855A", "#C05621")

  for (i in 1:3) {
    polygon(cx[i] + r * cos(theta), cy[i] + r * sin(theta),
            col = cols_fill[i], border = cols_border[i], lwd = 2.4)
  }

  # 1. Domain Headers (strictly inside outer arcs, no line crossing)
  # Left circle top-left region
  text(-2.45, 2.55, "Native R & C++ Engine", col = "#1A4971", font = 2, cex = 0.84)
  text(-2.45, 2.22, "(Zero Python Dependency)", col = "#1A4971", font = 3, cex = 0.70)

  # Right circle top-right region
  text( 2.45, 2.55, "Turnkey Bioimage &", col = "#1C5E3C", font = 2, cex = 0.84)
  text( 2.45, 2.22, "Plant Phenotyping API", col = "#1C5E3C", font = 2, cex = 0.84)

  # Bottom circle bottom region (well above bottom arc at y = -4.50)
  text( 0.00, -3.12, "Modern Deep Learning & Foundation CV", col = "#8C3B14", font = 2, cex = 0.80)
  text( 0.00, -3.44, "(YOLO26, SAM 2.1, Grounded-SAM, PerSAM, OCR)", col = "#8C3B14", font = 3, cex = 0.65)

  # 2. Exclusive regions (strictly inside each single circle, outside the other two)
  text(-3.08, 1.05, "imager / magick\nClassical R stats", col = "#2D3748", cex = 0.74)
  text( 3.08, 1.05, "ImageJ / Fiji\nStandalone GUIs", col = "#2D3748", cex = 0.74)
  text( 0.00, -2.35, "Ultralytics / PyTorch\nkeras3 / rplatypus (R+Py)", col = "#2D3748", cex = 0.74)

  # 3. Pairwise intersections (strictly inside the lens of each pair, outside the 3rd circle)
  # A cap B (Top lens: x in [-1.05, 1.05], y in [1.26, 3.30])
  text(0.00, 2.32, "Classical R\nPhenotyping", col = "#111111", font = 2, cex = 0.73)
  text(0.00, 1.66, "pliman (v1-v3)\nFIELDimageR\nEBImage / biopixR", col = "#222222", cex = 0.66)

  # A cap C (Bottom-left lens: strictly inside left lens, away from outer arc)
  text(-1.72, -0.44, "Low-Level R\nRuntimes", col = "#111111", font = 2, cex = 0.70)
  text(-1.72, -1.03, "torch / torchvision\nnativeORT / onnxr\nimage.darknet", col = "#222222", cex = 0.64)

  # B cap C (Bottom-right lens: strictly inside right lens, away from outer arc)
  text( 1.72, -0.44, "Python-Backed\nDeep Learning", col = "#111111", font = 2, cex = 0.70)
  text( 1.72, -1.03, "PlantCV (Python)\nimageseg (R+Keras)\ngeosam (R+Py)", col = "#222222", cex = 0.64)

  # 4. Center badge (A cap B cap C: fits inside the central Reuleaux triangle)
  rect(-1.02, -0.18, 1.02, 0.74, col = adjustcolor("white", alpha.f = 0.97),
       border = "#1A365D", lwd = 2.0)
  text(0.00, 0.48, "pliman 4.0", col = "#1A4971", font = 2, cex = 0.94)
  text(0.00, 0.18, "Native C++ ONNX Runtime", col = "#222222", font = 2, cex = 0.57)
  text(0.00, -0.03, "+ Foundation CV + Phenomics", col = "#222222", font = 1, cex = 0.56)
}

pdf(file.path(out_dir, "Figure_venn.pdf"), width = 6.8, height = 6.2)
draw_venn()
dev.off()

png(file.path(out_dir, "Figure_venn.png"), width = 6.8, height = 6.2, units = "in", res = 350)
draw_venn()
dev.off()
cat("Generated Figure_venn.pdf and Figure_venn.png successfully.\n")
