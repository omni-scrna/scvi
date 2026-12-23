#!/usr/bin/env python3
"""End-to-end smoke test: synthesise the three RDIMR inputs (raw-count h5ad,
gzipped cell and feature ids), run dimred.py, check the output contract, the
HVG subset, the permutation convention, and that non-integer counts are refused.
Run from the module root: python tests/smoke.py
"""

import gzip
import subprocess
import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

N_CELLS, N_GENES, N_LATENT, N_HVG = 120, 60, 10, 30
rng = np.random.default_rng(0)
counts = rng.negative_binomial(2, 0.3, size=(N_CELLS, N_GENES))
cells = [f"cell{i}" for i in range(N_CELLS)]
genes = [f"gene{j}" for j in range(N_GENES)]


def write_ids(path, ids):
    with gzip.open(path, "wt") as f:
        f.write("\n".join(ids) + "\n")


def write_inputs(tmp, X, tag):
    # rawdata carries two extra cells and genes that the filter/selection drop,
    # so the subsetting is exercised too
    a = ad.AnnData(X=sparse.csr_matrix(np.zeros((N_CELLS + 2, N_GENES + 2))))
    a.obs_names = cells + ["dropA", "dropB"]
    a.var_names = genes + ["offA", "offB"]
    full = np.zeros((N_CELLS + 2, N_GENES + 2))
    full[:N_CELLS, :N_GENES] = X
    a.layers["counts"] = sparse.csr_matrix(full)
    a.write_h5ad(tmp / f"{tag}.h5ad")
    write_ids(tmp / "cellids.txt.gz", cells)
    write_ids(tmp / "featureids.txt.gz", genes)


def run(tmp, name, tag, *extra, n_top_genes=0, permutation_seed=0):
    return subprocess.run([sys.executable, "dimred.py",
                           "--output", f"embedding_tsv={tmp / f'{name}_embedding.tsv'}",
                           "--output", f"loadings_tsv={tmp / f'{name}_loadings.tsv'}",
                           "--rawdata_h5ad", str(tmp / f"{tag}.h5ad"),
                           "--filtered_cellids", str(tmp / "cellids.txt.gz"),
                           "--filtered_featureids", str(tmp / "featureids.txt.gz"),
                           "--number_selected", str(n_top_genes),
                           "--n_components", str(N_LATENT), "--max_epochs", "2",
                           "--random_seed", "42", "--permutation_seed", str(permutation_seed), *extra],
                          capture_output=True, text=True)


with tempfile.TemporaryDirectory() as t:
    tmp = Path(t)
    write_inputs(tmp, counts, "good")
    r = run(tmp, "test", "good")
    assert r.returncode == 0, r.stderr
    assert run(tmp, "perm", "good", permutation_seed=7).returncode == 0
    r = run(tmp, "hvg", "good", n_top_genes=N_HVG)
    assert r.returncode == 0, r.stderr

    # same layout src/writers.py gives every other PCA arm: a "cell_id" header
    # label followed by the factor names, one data field per header field.
    emb = pd.read_csv(Path(tmp) / "test_embedding.tsv", sep="\t", index_col=0)
    assert list(emb.columns) == [f"PC{i + 1}" for i in range(N_LATENT)], emb.columns
    assert list(emb.index) == cells, "rows must come back in input order"
    assert np.isfinite(emb.to_numpy()).all()

    perm = pd.read_csv(Path(tmp) / "perm_embedding.tsv", sep="\t", index_col=0)
    assert list(perm.index) == cells, "permutation must be undone before writing"

    load = pd.read_csv(Path(tmp) / "test_loadings.tsv", sep="\t", index_col=0)
    assert list(load.index) == genes
    assert load.isna().all().all(), "loadings are declared NaN, not zeros"

    hvg = pd.read_csv(tmp / "hvg_loadings.tsv", sep="\t", index_col=0)
    assert len(hvg) == N_HVG and set(hvg.index) <= set(genes), hvg.index

    # the guard: log1p'd input must be refused, not quietly modelled
    write_inputs(tmp, np.log1p(counts), "bad")
    r = run(tmp, "bad", "bad")
    assert r.returncode != 0 and "raw counts" in r.stderr, r.stderr

print("OK")
