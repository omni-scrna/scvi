# scVI dimensionality reduction module

RDIMR (raw dimensionality reduction) stage for
[split-stages-plan](https://github.com/omni-scrna/split-stages-plan): trains an
scVI VAE on raw counts and writes its latent representation as an embedding,
so NNG and everything below it read it like any PCA arm.

    dimred.py --rawdata_h5ad FILE --filtered_cellids FILE --filtered_featureids FILE \
              --number_selected 2000 --n_components 10 --max_epochs 400 --random_seed 42 \
              --permutation_seed 0 \
              --output embedding_tsv=PATH --output loadings_tsv=PATH

Counts come from `layers['counts']` of `rawdata_h5ad`, restricted to the cells
and genes FILT kept; non-integer counts are refused. No NORM or FEAT stage is
involved: the module picks `--number_selected` seurat_v3 HVGs on those counts
itself (scvi-tools' recipe; 0 = all genes), so its gene set is its own, not
a FEAT arm's.

Outputs `embedding_tsv` (cells x n_components, columns PC1..PCk) and
`loadings_tsv` (genes x n_components, all NaN; scVI's decoder is a
nonlinear MLP and has no linear loadings).

## Measured on be1

omni, 4 threads, CPU, `--number_selected 2000 --n_components 10 --max_epochs 400
--random_seed 42`: 1715 cells x 2000 HVGs (of 18896 FILT genes), 2m01s wall,
0.84 GB peak RSS. Against the 8 cell-line labels: silhouette 0.253, k-means
(k=8) ARI 0.912; pc-scanpy (50 PCs, FEAT's 2000 genes) gives 0.265 / 0.896.

## Determinism

`--random_seed` goes to `scvi.settings.seed` (torch, numpy, and the train/val
split). `--permutation_seed` shuffles cell order before training (0 = identity). Unlike
arpack PCA this matters, because order sets minibatch composition. Rows
are restored to input order before writing, so the axis does not compound with
NNG's.

## Env

`pixi.toml` is where the deps get bumped; `pixi run export-env` regenerates
`envs/scvi.yml`, which is copied verbatim into the plan's `envs/scvi.yml` (the
file the benchmark pins). `pixi run test` runs `tests/smoke.py`, which covers
the output contract, the permutation round-trip and the counts guard.
