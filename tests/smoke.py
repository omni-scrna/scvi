#!/usr/bin/env python3
"""End-to-end smoke test: write a tiny NB-counts matrix in the TENx layout the
FEAT stage emits, run dimred.py on it, check the output contract, the
permutation convention, and that non-integer input is refused.
Run from the module root: python tests/smoke.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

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


def run(tmp, name, h5, *extra):
    return subprocess.run([sys.executable, "dimred.py",
                           "--output_dir", tmp, "--name", name,
                           "--normalized_selected_h5", str(h5),
                           "--n_latent", str(N_LATENT), "--max_epochs", "2",
                           "--random_seed", "42", *extra],
                          capture_output=True, text=True)


with tempfile.TemporaryDirectory() as tmp:
    h5 = Path(tmp) / "test.h5"
    write_h5(h5, counts)

    assert run(tmp, "test", h5).returncode == 0
    assert run(tmp, "perm", h5, "--permutation_seed", "7").returncode == 0

    # same layout src/writers.py gives every other PCA arm: a "cell_id" header
    # label followed by the factor names, one data field per header field.
    emb = pd.read_csv(Path(tmp) / "test_pcas.tsv", sep="\t", index_col=0)
    assert list(emb.columns) == [f"PC{i + 1}" for i in range(N_LATENT)], emb.columns
    assert list(emb.index) == cells, "rows must come back in input order"
    assert np.isfinite(emb.to_numpy()).all()

    perm = pd.read_csv(Path(tmp) / "perm_pcas.tsv", sep="\t", index_col=0)
    assert list(perm.index) == cells, "permutation must be undone before writing"

    load = pd.read_csv(Path(tmp) / "test_loadings.tsv", sep="\t", index_col=0)
    assert list(load.index) == genes
    assert load.isna().all().all(), "loadings are declared NaN, not zeros"

    # the guard: log1p'd input must be refused, not quietly modelled
    bad = Path(tmp) / "bad.h5"
    write_h5(bad, np.log1p(counts))
    r = run(tmp, "bad", bad)
    assert r.returncode != 0 and "raw counts" in r.stderr, r.stderr

print("OK")
