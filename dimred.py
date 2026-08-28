#!/usr/bin/env python3
"""PCA-stage module: scVI latent representation (scvi-tools).

Outputs
-------
  {output_dir}/{name}_pcas.tsv      cells x n_latent, columns PC1..PCk
  {output_dir}/{name}_loadings.tsv  genes x n_latent, ALL NaN -- see below

Same stage as the PCA arms, not a PCA: it is a dimensionality reduction that
feeds NNG through pcas_tsv, so the factors are named PC1..PCk and everything
downstream (NNG, the metrics stages, validators/five-pca) reads it unchanged.
Same trick pc-rcppml-nmf already uses.

INPUT MUST BE COUNTS
--------------------
scVI's likelihood is negative-binomial over UMI counts and it does its own
library-size handling inside the model, so feeding it log1pCP10k is not a
worse arm, it is a wrong one. The PCA stage's only input is
`normalized_selected_h5`, so the counts have to arrive through it: pair this
module with a NORM arm that passes counts through (`nr-counts`, flavor
`counts`) and a FEAT arm that selects on counts (`pearson_residuals`). The
guard in load_counts() enforces that rather than trusting the wiring -- an
`exclude:` typo would otherwise silently produce a plausible-looking embedding.

WHY NOT ADD `rawdata_h5ad` TO THE PCA STAGE INSTEAD: inputs are stage-level in
api 0.4.0, so every sibling PCA module (scanpy, scrapper, irlba, rcppml,
onlinepca.jl, rapids) would have to grow the flag or die on an unrecognised
argument. One NORM flavor is a two-line diff instead.

LOADINGS ARE NaN
----------------
The PCA stage declares loadings_tsv, and scVI has no linear gene->factor map
to put in it (the decoder is a nonlinear MLP). The file is written with the
right shape and NaN values so a consumer that actually needs loadings (INTG8)
fails on the numbers instead of silently using zeros. If gene loadings are
ever wanted from this family, the answer is scvi.model.LinearSCVI, which is a
different arm, not a flag on this one.
"""

import argparse
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp
import scvi

sys.path.insert(0, str(Path(__file__).parent / "src"))  # vendored `common` (src/common) + module-local writers
from common import cli  # noqa: E402
from writers import Embedding, Loadings, write_embeddings, write_loadings  # noqa: E402
from phases import phase  # noqa: E402
from obkit.logger import init_logger  # noqa: E402


def parse_args():
    # We own the parser; src/common/cli injects the shared contract (base args +
    # the PCA stage I/O from common/schema). Method params are hand-rolled and
    # required, so a run is reproducible from its invocation line.
    p = argparse.ArgumentParser(description="scVI dimensionality reduction module")
    cli.add_base_args(p)           # --output_dir, --name
    cli.add_stage_args(p, "PCA")   # --normalized_selected_h5
    p.add_argument("--n_latent", type=int, required=True,
                   help="latent dimensions (>= 10: validators/five-pca wants 10 columns)")
    p.add_argument("--max_epochs", type=int, required=True,
                   help="training epochs; scvi's own default is min(round(20000/n_cells*400), 400)")
    p.add_argument("--random_seed", type=int, required=True,
                   help="scvi.settings.seed -- torch, numpy and the train/val split")
    # Same convention as the scanpy fork's knn.py and sc3s' cluster.py: shuffle
    # the rows, 0 = identity. It is live here in a way it is not for arpack PCA:
    # cell order sets minibatch composition, so SGD walks a different path.
    # Rows are put back in input order before writing, so this axis stays
    # isolated to this stage instead of compounding with NNG's.
    p.add_argument("--permutation_seed", type=int, default=0,
                   help="shuffle cell order before training; 0 = identity (control)")
    return p.parse_args()


def load_counts(h5_path):
    """TENx-style h5 (genes x cells, CSC) -> AnnData (cells x genes, CSR)."""
    with h5py.File(h5_path, "r") as h5:
        g = h5["matrix"]
        X = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]),
                          shape=tuple(g["shape"][:]))
        genes = g["genes"][:].astype(str)
        cells = g["barcodes"][:].astype(str)

    adata = ad.AnnData(X=X.T.tocsr())
    adata.obs_names = cells
    adata.var_names = genes

    d = adata.X.data
    if d.size and not np.array_equal(d, np.rint(d)):
        raise SystemExit(
            f"{h5_path} holds non-integer values (min {d.min():.4g}, max {d.max():.4g}): "
            "scVI needs raw counts. Wire this module to a counts NORM arm "
            "(flavor 'counts'), not to log1pCP10k or Pearson residuals.")
    return adata


def main():
    args = parse_args()
    print(f"Full command: {' '.join(sys.argv)}")
    for k in ("output_dir", "name", "normalized_selected_h5", "n_latent",
              "max_epochs", "random_seed", "permutation_seed"):
        print(f"  {k}: {getattr(args, k)}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    init_logger(str(args.output_dir))

    with phase("load") as attrs:
        adata = load_counts(args.normalized_selected_h5)
        attrs["n_cells"] = adata.n_obs
        attrs["n_genes"] = adata.n_vars
    cell_ids = np.array(adata.obs_names)
    gene_ids = np.array(adata.var_names)
    print(f"  matrix (cells x genes): {adata.shape}")

    order = np.arange(adata.n_obs)
    if args.permutation_seed:
        order = np.random.default_rng(args.permutation_seed).permutation(adata.n_obs)
        adata = adata[order].copy()
        print(f"  permuted cell order with seed {args.permutation_seed}")

    with phase("train") as attrs:
        scvi.settings.seed = args.random_seed
        scvi.model.SCVI.setup_anndata(adata)
        model = scvi.model.SCVI(adata, n_latent=args.n_latent)
        # ponytail: CPU only. The box has one 8GB GPU that the rapids arms
        # serialize on; expose --accelerator if scVI ever needs it too.
        model.train(max_epochs=args.max_epochs, accelerator="cpu")
        latent = np.asarray(model.get_latent_representation(), dtype=np.float64)
        attrs["n_latent"] = args.n_latent
        attrs["max_epochs"] = args.max_epochs

    # undo the permutation: the file is always in input order
    embedding = np.empty_like(latent)
    embedding[order] = latent
    print(f"  embedding: {embedding.shape}")

    with phase("write"):
        col_names = [f"PC{i + 1}" for i in range(embedding.shape[1])]
        out = Path(args.output_dir)
        write_embeddings(Embedding(embedding, list(cell_ids), col_names),
                         out / f"{args.name}_pcas.tsv")
        write_loadings(Loadings(np.full((len(gene_ids), args.n_latent), np.nan),
                                list(gene_ids), col_names),
                       out / f"{args.name}_loadings.tsv")
    print(f"  wrote: {out}/{args.name}_pcas.tsv (and _loadings.tsv, NaN)")


if __name__ == "__main__":
    main()
