# Native deep learning in R with pliman 4.0: supplementary book

Source of the supplementary book of the article *Native deep learning in R with
pliman 4.0* (Olivoto & Machado). The book documents every deep-learning module of
the [pliman](https://github.com/NEPEM-UFSC/pliman) R package: how the inference engine
works, what each function does, all of its arguments, and reproducible examples. It also
holds the full text of the seven case studies of the article, the benchmark protocol
against the reference Python implementations, and the reproducibility notes.

- Rendered book: <https://nepem-ufsc.github.io/pliman_dl/>
- Archived version (cite this): DOI to be added after the Zenodo deposit

## Building the book

Requirements: R (>= 4.4), [Quarto](https://quarto.org) (>= 1.5) and pliman (>= 4.0).

```r
install.packages("pliman")      # or remotes::install_github("NEPEM-UFSC/pliman")
pliman::onnx_setup()            # ONNX Runtime; GPU support depends on the hardware
```

```sh
quarto render
```

Quarto runs the R it finds first, which may not be the one that has pliman installed.
If several R versions are installed, point Quarto to the right one before rendering,
e.g. `QUARTO_R="C:/Program Files/R/R-4.5.1/bin" quarto render`. When pliman cannot be
loaded, the chapters warn and show their code without running it.

Small images are in `data/`. Videos and trained models are on Zenodo and are
downloaded on first use by `get_data()` (defined in `_common.R`), which checks the md5
sums listed in `data_manifest.csv`. To use a local copy, set the environment variable
`PLIMANDL_DATA` to the folder that holds the files.

Chunks are rendered with `freeze: auto`: the outputs stored in `_freeze/` are reused
until a chapter changes, so the book can be rebuilt without a GPU. Chunks that train
models, open interactive windows or take long are shown with `eval: false`.

## Layout

| File | Content |
|:---|:---|
| `index.qmd` | Preface, how to cite, map from the article to the book, data |
| `01-engine.qmd` | Inference engine, installation, model cache, execution providers |
| `02-salient.qmd` | Salient segmentation and background removal (Case Study 1) |
| `03-detection.qmd` | Object detection, oriented boxes, sliced inference (Case Study 2) |
| `04-segmentation.qmd` | Instance, semantic and panoptic segmentation (Case Study 3) |
| `05-prompted.qmd` | Prompt-based foundation segmentation (Case Study 4) |
| `06-review.qmd` | Reviewing predictions and building reference counts |
| `07-dataset.qmd` | Few-shot and SAM 3 annotation, dataset construction (Case Study 7) |
| `08-training.qmd` | Training, evaluation and sharing of custom models |
| `09-video.qmd` | Video, tracking, first-plane filter and mosaics (Case Study 5) |
| `10-auxiliary.qmd` | OCR, restoration, super-resolution, depth and other pipelines |
| `11-benchmark.qmd` | Benchmark against the Python implementations (Case Study 6) |
| `12-reproducibility.qmd` | Reporting, determinism, limitations, reference tables |

## License

Text: CC BY 4.0. Code: GPL (>= 3), as pliman.
