# scVI dimensionality reduction module

Dimensionality reduction stage for [split-stages-plan](https://github.com/omni-scrna/split-stages-plan):
trains an scVI VAE and writes its latent representation where the PCA arms write
their scores, so NNG and everything below it read it unchanged.

    dimred.py --output_dir DIR --name NAME \
              --normalized_selected_h5 FILE \
              --n_latent 10 --max_epochs 400 --random_seed 42 \
              [--permutation_seed 0]

Outputs `{name}_pcas.tsv` (cells x n_latent, columns PC1..PCk) and
`{name}_loadings.tsv` (genes x n_latent, all NaN; scVI's decoder is a
nonlinear MLP and has no linear loadings)

## The input has to be counts

scVI's likelihood is negative-binomial over UMI counts. The PCA stage's only
input is `normalized_selected_h5`, so the counts must come down that pipe:

    NORM  nr-counts  (flavor: counts, a passthrough)
    FEAT  fe-scanpy  (flavor: pearson_residuals -- selects on counts)
    PCA   dr-scvi

`load_counts()` refuses non-integer input rather than just trusting `exclude:`.

## Determinism

`--random_seed` goes to `scvi.settings.seed` (torch, numpy, and the train/val
split). `--permutation_seed` shuffles cell order before training. Unlike
arpack PCA this matters, because order sets minibatch composition. Rows
are restored to input order before writing, so the axis does not compound with
NNG's.

## Env

`pixi.toml` is where the deps get bumped; `pixi run export-env` regenerates
`envs/scvi.yml`, which is copied verbatim into the plan's `envs/scvi.yml` (the
file the benchmark pins). `pixi run test` runs `tests/smoke.py`, which covers
the output contract, the permutation round-trip and the counts guard.
