#!/usr/bin/env python3
"""RDIMR-stage module: scVI latent representation (scvi-tools).

Outputs
-------
  embedding_tsv  cells x n_latent, columns PC1..PCk
  loadings_tsv   genes x n_latent, ALL NaN -- see below

RDIMR is the stage for methods that take raw counts and do their own
normalization. scVI's likelihood is negative-binomial over UMI counts and it
handles library size inside the model, so it reads layers['counts'] from
rawdata_h5ad for the cells and genes FILT kept. Gene selection is the
module's own: seurat_v3 HVGs on those counts (--n_top_genes), which is
scvi-tools' recipe and needs no NORM stage. load_counts() refuses non-integer
input so a DATA module that stores something else in layers['counts'] fails
loudly.

The factors are named PC1..PCk so everything downstream (NNG, the metrics
stages, validators) reads the embedding unchanged.

LOADINGS shape
----------------
The stage declares loadings_tsv, and scVI has no linear gene->factor map
to put in it (the decoder is a nonlinear MLP). The file is written with the
right shape and NaN values so a consumer that actually needs loadings (INTG8)
fails on the numbers instead of silently using zeros. If gene loadings are
ever wanted from this family, the answer is scvi.model.LinearSCVI, which is a
different variant, not a flag on this one.
"""

import gzip
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
import scanpy as sc
import scvi
from obkit import cli
from obkit.logger import init_logger, phase

sys.path.insert(0, str(Path(__file__).parent / "src"))  # module-local writers
from writers import Embedding, Loadings, write_embeddings, write_loadings  # noqa: E402


def parse_args():
    return (
        cli.schema("src/common/schema/RDIMR.json")
        .params(
            n_latent=int,      # >= 10: validators/five-pca wants 10 columns
            n_top_genes=int,   # seurat_v3 HVGs to train on; 0 = all FILT-kept genes
            max_epochs=int,
            random_seed=int,   # scvi.settings.seed: torch, numpy and the train/val split
            # Same convention as the scanpy fork's knn.py and sc3s' cluster.py: shuffle
            # the rows, 0 = identity (control). It is live here in a way it is not for
            # arpack PCA: cell order sets minibatch composition, so SGD walks a
            # different path. Rows are put back in input order before writing, so this
            # axis stays isolated to this stage instead of compounding with NNG's.
            permutation_seed=int,
        )
        .outputs("embedding_tsv", "loadings_tsv")
        .parse()
    )


def read_ids(path):
    with gzip.open(path, "rt") as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_counts(h5ad_path, cellids_path, featureids_path):
    """Raw counts (cells x genes, CSR) for the cells and genes FILT kept."""
    cells, genes = read_ids(cellids_path), read_ids(featureids_path)

    a = ad.read_h5ad(h5ad_path)
    # DATA writes counts to layers['counts'] and leaves X empty
    X = a.layers["counts"] if "counts" in a.layers else a.X
    if X is None:
        raise SystemExit(f"{h5ad_path} has neither layers['counts'] nor X")
    for kind, want, have in (("cell", cells, a.obs_names), ("gene", genes, a.var_names)):
        missing = set(want) - set(have)
        if missing:
            raise SystemExit(f"{len(missing)} {kind} ids absent from {h5ad_path}, "
                             f"e.g. {sorted(missing)[:3]}")
    X = sp.csr_matrix(X)[a.obs_names.get_indexer(cells)][:, a.var_names.get_indexer(genes)]

    d = X.data
    if d.size and not np.array_equal(d, np.rint(d)):
        raise SystemExit(
            f"{h5ad_path} counts hold non-integer values (min {d.min():.4g}, "
            f"max {d.max():.4g}): scVI needs raw counts.")
    adata = ad.AnnData(X=X)
    adata.obs_names = cells
    adata.var_names = genes
    return adata


def main():
    args = parse_args()
    print(f"Full command: {' '.join(sys.argv)}")
    for k, v in vars(args).items():
        if k not in ("outputs", "from_files"):
            print(f"  {k}: {v}")
    for oid, path in args.outputs.items():
        print(f"  output {oid}: {path}")

    out = args.outputs["embedding_tsv"]
    loadings_out = args.outputs["loadings_tsv"]
    init_logger(dir=str(out.parent))   # obkit-events.jsonl next to the outputs

    with phase("load") as attrs:
        adata = load_counts(args.rawdata_h5ad, args.filtered_cellids,
                            args.filtered_featureids)
        attrs["n_cells"] = adata.n_obs
        attrs["n_genes"] = adata.n_vars

    if args.n_top_genes and args.n_top_genes < adata.n_vars:
        with phase("hvg") as attrs:
            sc.pp.highly_variable_genes(adata, flavor="seurat_v3",
                                        n_top_genes=args.n_top_genes, subset=True)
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
        write_embeddings(Embedding(embedding, list(cell_ids), col_names), out)
        write_loadings(Loadings(np.full((len(gene_ids), args.n_latent), np.nan),
                                list(gene_ids), col_names), loadings_out)
    print(f"  wrote: {out} and {loadings_out} (NaN)")


if __name__ == "__main__":
    main()
