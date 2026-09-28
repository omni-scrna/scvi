#!/usr/bin/env python3
"""End-to-end smoke test: synthesise the three RDIMR inputs (raw-count h5ad,
gzipped cell ids, TENx h5 of selected genes), run dimred.py, check the output
contract, the permutation convention, and that non-integer counts are refused.
Run from the module root: python tests/smoke.py
"""

import gzip
import subprocess
import sys
import tempfile
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

N_CELLS, N_GENES, N_LATENT = 120, 60, 10
rng = np.random.default_rng(0)
counts = rng.negative_binomial(2, 0.3, size=(N_CELLS, N_GENES))
cells = [f"cell{i}" for i in range(N_CELLS)]
genes = [f"gene{j}" for j in range(N_GENES)]


def write_h5(path, X):
    m = sparse.csc_matrix(X.T)  # genes x cells, as FEAT writes it
    s = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as f:
        g = f.create_group("matrix")
        g.create_dataset("data", data=m.data)
        g.create_dataset("indices", data=m.indices)
        g.create_dataset("indptr", data=m.indptr)
        g.create_dataset("shape", data=np.asarray(m.shape, dtype=np.int64))
        g.create_dataset("genes", data=np.asarray(genes, dtype=object), dtype=s)
        g.create_dataset("barcodes", data=np.asarray(cells, dtype=object), dtype=s)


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
    write_h5(tmp / "selected.h5", np.log1p(counts))  # values ignored, genes used
    with gzip.open(tmp / "cellids.txt.gz", "wt") as f:
        f.write("\n".join(cells) + "\n")


def run(tmp, name, tag, *extra):
    return subprocess.run([sys.executable, "dimred.py",
                           "--output_dir", tmp, "--name", name,
                           "--rawdata_h5ad", str(tmp / f"{tag}.h5ad"),
                           "--filtered_cellids", str(tmp / "cellids.txt.gz"),
                           "--normalized_selected_h5", str(tmp / "selected.h5"),
                           "--n_latent", str(N_LATENT), "--max_epochs", "2",
                           "--random_seed", "42", *extra],
                          capture_output=True, text=True)


with tempfile.TemporaryDirectory() as t:
    tmp = Path(t)
    write_inputs(tmp, counts, "good")
    r = run(tmp, "test", "good")
    assert r.returncode == 0, r.stderr
    assert run(tmp, "perm", "good", "--permutation_seed", "7").returncode == 0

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

    # the guard: log1p'd input must be refused, not quietly modelled
    write_inputs(tmp, np.log1p(counts), "bad")
    r = run(tmp, "bad", "bad")
    assert r.returncode != 0 and "raw counts" in r.stderr, r.stderr

print("OK")
