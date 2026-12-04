"""Build CellGemma baselines from your own .h5ad file.

The model card fixes the preprocessing: pseudobulk raw counts, subset to the
decoder's genes, library-size normalise, log1p. This module does exactly that and
returns the same (genes, control, baseline) triple as cellgemma.load_control_cell,
so any of the 13 decoders can be used, not just the two Google ships cells for.

It deliberately does not import cellgemma: inspecting a file should not load 16 GB
of model weights. That costs one duplicated four-line JSON helper.

Imported by cli.py, which is the command-line entry point. Importing this module
does not load the model, so inspecting a file stays fast.
"""
import functools
import json
from dataclasses import dataclass, field

import numpy as np
from huggingface_hub import hf_hub_download

MODEL_ID = "google/cellgemma-e4b"

# Measured from controls_sample.json: every control cell in a dataset sums to
# exactly this after expm1, i.e. scanpy's normalize_total(target_sum=None), which
# uses the dataset's median library size. Only these two ship control cells; for
# the other 11 decoders the target is unknown and we fall back to the median
# library size of your own cells, which is the same rule applied to your data.
MEASURED_TARGET_SUM = {"tahoe": 1543.0, "k562": 12142.0}


def load_hf_json(filename: str):
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


@functools.lru_cache(maxsize=None)
def _gene_space(dataset: str):
    md = load_hf_json(f"decoders/{dataset}/mean_delta_global.json")
    return tuple(g.upper() for g in md), np.array([float(md[g]) for g in md], dtype=np.float32)


def dataset_genes(dataset: str) -> tuple[list[str], np.ndarray]:
    """The decoder's gene space and its mean-shift vector, in a fixed order.

    For tahoe and k562, where controls_sample.json lets this be checked, these keys
    are exactly the gene set those controls use.

    Cached, because a file summary intersects against all 13 and reparsing them each
    time cost 5.7 s per web request. Callers get copies: the cache must stay clean.
    """
    genes, mean_delta = _gene_space(dataset)
    return list(genes), mean_delta.copy()


@dataclass
class Baseline:
    """One pseudobulk profile, ready for cellgemma.build_prompt and reconstruct."""
    name: str
    genes: list[str]
    control: np.ndarray
    baseline: np.ndarray
    n_cells: int
    genes_found: int
    counts_mapped: float
    target_sum: float
    warnings: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        return self.genes_found / len(self.genes)


def _symbols(adata, gene_column=None) -> tuple[np.ndarray, str, str | None]:
    """Gene symbols as uppercase strings, where they came from, and the var column
    used (None for var_names). The web UI needs the bare column name to show which
    one was picked; the display string is for printing. Ensembl IDs in var_names are
    a common h5ad shape, so look for a symbol column before giving up."""
    if gene_column:
        if gene_column not in adata.var.columns:
            raise KeyError(f"var has no column {gene_column!r}; found {list(adata.var.columns)}")
        return (adata.var[gene_column].astype(str).str.upper().to_numpy(),
                f"var[{gene_column!r}]", gene_column)
    names = adata.var_names.astype(str)
    if names.str.startswith(("ENSG", "ENSMUSG")).mean() > 0.5:
        for cand in ("gene_symbol", "gene_symbols", "gene_name", "gene_names", "symbol", "feature_name"):
            if cand in adata.var.columns:
                return (adata.var[cand].astype(str).str.upper().to_numpy(),
                        f"var[{cand!r}] (var_names are Ensembl IDs)", cand)
        raise ValueError(
            "var_names look like Ensembl IDs and no symbol column was found. "
            f"Pass --gene-column with one of: {list(adata.var.columns)}"
        )
    return names.str.upper().to_numpy(), "var_names", None


def layer_names(adata) -> list[str]:
    """anndata 0.13 lists an empty layers mapping as [None], not []."""
    return [k for k in adata.layers if k is not None]


def _value_warnings(sample: np.ndarray) -> list[str]:
    """Do these values look like raw counts? Shared by both sampling routes."""
    if not sample.size:
        return []
    hi = float(sample.max())
    if not np.allclose(sample, np.round(sample)):
        return [f"Values are not integers (max {hi:.2f}); CellGemma expects raw counts."]
    if hi < 30:
        return [f"Highest value is only {hi:.0f}; this may already be normalised or log1p'd."]
    return []


def _stored_value_sample(path, layer=None, blocks=10, block=20_000) -> np.ndarray:
    """A spread sample of the stored values, without materialising the matrix.

    Sampling rows is the obvious way and is a trap. A CSC-encoded file stores
    column-major, so reading 200 rows scans every stored value: on the 111k-cell
    Norman h5ad that is 361 M values and 4.9 s, and it costs the same for 8 rows.
    Reading blocks of the value array is O(sample) whatever the layout, and the
    integer and magnitude checks do not care which cells the values came from.
    """
    import h5py

    with h5py.File(path, "r") as h:
        node = h[f"layers/{layer}"] if layer else h["X"]
        if isinstance(node, h5py.Group):  # sparse: data/indices/indptr
            data = node["data"]
            n = data.shape[0]
            if n <= blocks * block:
                return data[:]
            starts = np.linspace(0, n - block, blocks, dtype=np.int64)
            return np.concatenate([data[s:s + block] for s in starts])
        rows = min(200, node.shape[0])  # dense: rows are cheap
        return np.asarray(node[:rows])


def _counts_matrix(adata, layer=None):
    """Raw counts as a matrix, with a warning if they don't look raw."""
    X = adata.layers[layer] if layer else adata.X
    warnings = []
    if layer is None:
        for cand in ("counts", "raw_counts"):
            if cand in layer_names(adata):
                warnings.append(f"Using X, but a {cand!r} layer exists. Pass --layer {cand} if X is normalised.")
                break
    sample = X[: min(200, X.shape[0])]
    sample = sample.toarray() if hasattr(sample, "toarray") else np.asarray(sample)
    return X, warnings + _value_warnings(sample)


def _select(adata, obs_filter):
    """Row mask for an obs filter like {'treatment': 'DMSO'} or {'treatment': ['DMSO', 'control']}."""
    mask = np.ones(adata.n_obs, dtype=bool)
    for col, want in (obs_filter or {}).items():
        if col not in adata.obs.columns:
            raise KeyError(f"obs has no column {col!r}; found {list(adata.obs.columns)}")
        want = [want] if isinstance(want, str) else list(want)
        got = adata.obs[col].astype(str).isin([str(w) for w in want]).to_numpy()
        if not got.any():
            seen = sorted(adata.obs[col].astype(str).unique())[:12]
            raise ValueError(f"No cells where {col} is in {want}. Values present: {seen}")
        mask &= got
    if not mask.any():
        raise ValueError("No cells left after applying every filter.")
    return mask


def load_h5ad_baselines(
    path,
    dataset,
    *,
    layer=None,
    gene_column=None,
    obs_filter=None,
    group_by=None,
    min_cells=10,
    target_sum=None,
) -> list[Baseline]:
    """Pseudobulk an .h5ad into CellGemma baselines, one per group_by level.

    Follows the model card's preprocessing in its stated order: pseudobulk raw
    counts, subset to the decoder's genes, library-size normalise, log1p.
    """
    import anndata

    adata = anndata.read_h5ad(path)
    genes, mean_delta = dataset_genes(dataset)
    symbols, _, _ = _symbols(adata, gene_column)
    X, warnings = _counts_matrix(adata, layer)
    mask = _select(adata, obs_filter)

    # Column j of the data maps onto row index[j] of the gene space, or -1. Genes
    # the decoder doesn't know are dropped; duplicate symbols are summed.
    position = {g: i for i, g in enumerate(genes)}
    index = np.array([position.get(s, -1) for s in symbols])
    keep = index >= 0
    genes_found = len(set(symbols[keep]) & set(genes))
    if genes_found == 0:
        raise ValueError(f"None of the file's genes are in the {dataset} gene space. Wrong species, or wrong --gene-column?")

    groups = {"all cells": np.flatnonzero(mask)}
    if group_by:
        if group_by not in adata.obs.columns:
            raise KeyError(f"obs has no column {group_by!r}; found {list(adata.obs.columns)}")
        labels = adata.obs[group_by].astype(str).to_numpy()
        groups = {}
        for lab in sorted(set(labels[mask])):
            rows = np.flatnonzero(mask & (labels == lab))
            if len(rows) < min_cells:
                warnings.append(f"Skipped {group_by}={lab!r}: {len(rows)} cells, below --min-cells {min_cells}.")
                continue
            groups[lab] = rows
        if not groups:
            raise ValueError(f"Every {group_by} group had fewer than {min_cells} cells.")

    out = []
    for name, rows in groups.items():
        sub = X[rows]
        counts = np.asarray(sub.sum(axis=0)).ravel()  # pseudobulk: sum raw counts
        total_all = float(counts.sum())
        vec = np.zeros(len(genes), dtype=np.float64)
        np.add.at(vec, index[keep], counts[keep])
        mapped = float(vec.sum())
        if mapped <= 0:
            warnings.append(f"Skipped {name!r}: no counts in any gene the decoder knows.")
            continue

        if target_sum is not None:
            tgt = float(target_sum)
        elif dataset in MEASURED_TARGET_SUM:
            tgt = MEASURED_TARGET_SUM[dataset]
        else:
            # Unknown for this decoder: apply the same rule to your cells.
            per_cell = np.asarray(sub.sum(axis=1)).ravel()
            tgt = float(np.median(per_cell[per_cell > 0]))

        control = np.log1p(vec / mapped * tgt).astype(np.float32)
        baseline = np.maximum(0.0, control + mean_delta)
        out.append(Baseline(
            name=str(name), genes=genes, control=control, baseline=baseline,
            n_cells=len(rows), genes_found=genes_found,
            counts_mapped=mapped / total_all if total_all else 0.0,
            target_sum=tgt, warnings=list(warnings),
        ))
    return out


# The 13 decoders, grouped by assay, with what each was trained on. cli.py prints
# these and app/server.py serves them, so they are spelled out only here.
DECODER_WHAT = {
    "tahoe": "small molecules, cancer cell lines (Tahoe-100M)",
    "sciplex": "small molecules, A549/K562/MCF7 (SciPlex 3)",
    "emeraldbay": "small molecules and combinations (EmeraldBay)",
    "l1000": "small molecules, bulk assay (LINCS L1000)",
    "k562": "CRISPRi knockdown, K562 (Nadig/Replogle)",
    "hepg2": "CRISPRi knockdown, HepG2 (Nadig/Replogle)",
    "jurkat": "CRISPRi knockdown, Jurkat (Nadig/Replogle)",
    "rpe1": "CRISPRi knockdown, RPE1 (Nadig/Replogle)",
    "norman": "CRISPRa, single and paired, K562 (Norman)",
    "vcc": "CRISPR knockdown, embryonic stem cells (Virtual Cell Challenge)",
    "parse": "cytokines, PBMC across donors (Parse 10M)",
    "dong": "cytokines, PBMC subpopulations (Dong)",
    "tisch": "clinical treatments, tumour microenvironment (TISCH2)",
}
# What kind of perturbation each decoder was trained on. The UI warns on a clear
# mismatch, and crispra is called out because the card documents no activation
# wording: norman gets the knockdown format whether that is right or not.
DECODER_ASSAY = {
    "tahoe": "drug", "sciplex": "drug", "emeraldbay": "drug", "l1000": "drug",
    "k562": "crispri", "hepg2": "crispri", "jurkat": "crispri", "rpe1": "crispri",
    "vcc": "crispri", "norman": "crispra",
    "parse": "cytokine", "dong": "cytokine", "tisch": "clinical",
}
ALL_DECODERS = tuple(DECODER_WHAT)
assert set(DECODER_ASSAY) == set(DECODER_WHAT), "every decoder needs an assay"
# Per obs column, the most frequent values to list. Every column gets some, because
# the one worth filtering on is often the high-cardinality one: the K562 file holds
# 2,058 distinct perturbations, and "perturbation=control" is the whole point of it.
MAX_LISTED_VALUES = 50


def summarise_h5ad(path, gene_column=None, layer=None) -> dict:
    """What's in the file and how its genes match each decoder, as plain data.

    backed="r" reads obs/var and leaves the counts matrix on disk: 0.1 s against
    17.7 s for a full read of a 1.5 GB file, and a summary never needs all of X.
    The CLI prints this; the web UI serves it as JSON.
    """
    import anndata

    adata = anndata.read_h5ad(path, backed="r")
    out = {
        "path": str(path),
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "layers": layer_names(adata),
        "var_columns": list(adata.var.columns),
        "obs": [],
        "coverage": [],
        "symbols": None,
        "symbol_error": None,
        "gene_column_used": gene_column,
        "warnings": [],
    }
    out["warnings"] = []
    if layer is None:
        for cand in ("counts", "raw_counts"):
            if cand in out["layers"]:
                out["warnings"].append(
                    f"Using X, but a {cand!r} layer exists. Pass --layer {cand} if X is normalised.")
                break
    try:
        out["warnings"] += _value_warnings(_stored_value_sample(path, layer))
    except (KeyError, OSError) as e:
        out["warnings"].append(f"Could not sample the counts: {type(e).__name__}: {e}")

    for col in adata.obs.columns:
        vals = adata.obs[col].astype(str)
        counts = vals.value_counts()
        n_unique = int(len(counts))
        out["obs"].append({
            "name": col,
            "n_unique": n_unique,
            "truncated": n_unique > MAX_LISTED_VALUES,
            "values": [{"value": str(k), "count": int(v)}
                       for k, v in counts.head(MAX_LISTED_VALUES).items()],
        })

    try:
        symbols, source, column = _symbols(adata, gene_column)
    except ValueError as e:
        out["symbol_error"] = str(e)
        return out

    out["gene_column_used"] = column
    out["symbols"] = {"source": source, "column": column,
                      "examples": [str(x) for x in symbols[:5]]}
    present = set(symbols)
    for ds in ALL_DECODERS:
        genes, _ = dataset_genes(ds)
        hit = len(present & set(genes))
        out["coverage"].append({"decoder": ds, "found": hit, "total": len(genes),
                                "fraction": hit / len(genes)})
    return out


def inspect_h5ad(path, gene_column=None, layer=None):
    """Print what's in the file and how well its genes match each decoder."""
    d = summarise_h5ad(path, gene_column, layer)
    print(f"{d['path']}\n  {d['n_obs']:,} cells x {d['n_vars']:,} genes")
    print(f"  layers: {d['layers'] or 'none'}")

    print("\nobs columns (candidates for --group-by / --where):")
    for col in d["obs"]:
        top = col["values"][:6]
        shown = ", ".join(f"{v['value']} ({v['count']:,})" for v in top)
        more = f", +{col['n_unique'] - len(top):,} more" if col["n_unique"] > len(top) else ""
        print(f"  {col['name']:28} {col['n_unique']:>5} values: {shown}{more}")

    print(f"\nvar columns: {d['var_columns'] or 'none'}")
    if d["symbol_error"]:
        print(f"  gene symbols: {d['symbol_error']}")
        return
    print(f"  gene symbols: from {d['symbols']['source']}, e.g. {', '.join(d['symbols']['examples'])}")

    print("\ngene overlap per decoder (how much of the decoder's space your file covers):")
    for c in d["coverage"]:
        flag = "" if c["fraction"] >= 0.5 else "   <- low"
        print(f"  {c['decoder']:12} {c['found']:6,} / {c['total']:,} ({c['fraction']:5.1%}){flag}")
    for w in d["warnings"]:
        print(f"\nWarning: {w}")


def selftest(tmpdir=None):
    """Round-trip the shipped control cells through the loader, both directions.

    expm1 of a published k562 control profile sums to exactly that dataset's
    library-size target, so normalising back to the same target must return the
    published log1p values. That exercises gene mapping, ordering, normalisation,
    log1p and the mean shift together, against known-good numbers. Two mutations
    that must change the answer guard against a check that passes on anything.
    """
    import tempfile
    import anndata
    import pandas as pd

    ds = "k562"
    ctrl = load_hf_json("controls_sample.json")[ds]
    src_genes = [g.upper() for g in ctrl["genes"]]
    cells = ctrl["cells"][:3]
    counts = np.array([np.expm1(c["expression"]) for c in cells], dtype=np.float64)
    tmp = tmpdir or tempfile.mkdtemp()

    def write(path, cols, names):
        anndata.AnnData(
            X=counts[:, cols],
            obs=pd.DataFrame({"group": ["a"] * len(cells)}, index=[c["cell_id"] for c in cells]),
            var=pd.DataFrame(index=pd.Index(names, name="gene")),
        ).write_h5ad(path)
        return path

    # Expected: pooled counts, normalised to the dataset target, log1p, by gene name.
    pooled = counts.sum(axis=0)
    pooled = pooled / pooled.sum() * MEASURED_TARGET_SUM[ds]
    want_by_gene = {g: np.log1p(pooled[i]) for i, g in enumerate(src_genes)}

    def run(path, **kw):
        b = load_h5ad_baselines(path, ds, **kw)[0]
        want = np.array([want_by_gene[g] for g in b.genes], dtype=np.float32)
        _, mean_delta = dataset_genes(ds)
        return b, float(np.abs(b.control - want).max()), float(
            np.abs(b.baseline - np.maximum(0.0, want + mean_delta)).max())

    ident = np.arange(len(src_genes))
    rng = np.random.default_rng(0)

    base, err, berr = run(write(f"{tmp}/ok.h5ad", ident, src_genes))
    ok = err < 1e-5 and berr < 1e-5 and base.genes_found == len(src_genes)
    print(f"  round-trip:        {base.genes_found:,}/{len(src_genes):,} genes, "
          f"control err {err:.2e}, baseline err {berr:.2e}, target {base.target_sum:,.0f}"
          f" -> {'PASS' if ok else 'FAIL'}")

    # Gene names kept in place while their counts are permuted: every gene now
    # carries another gene's expression, so a loader that maps by name must notice.
    _, err_sh, _ = run(write(f"{tmp}/shuffled.h5ad", rng.permutation(len(src_genes)), src_genes))
    caught_shuffle = err_sh > 1e-3
    print(f"  mutation, counts moved to the wrong genes: err {err_sh:.2e}"
          f" -> {'caught' if caught_shuffle else 'MISSED'}")

    # Normalising to a different library size must move every value.
    _, err_tgt, _ = run(write(f"{tmp}/ok2.h5ad", ident, src_genes),
                        target_sum=MEASURED_TARGET_SUM[ds] * 2)
    caught_target = err_tgt > 1e-3
    print(f"  mutation, library-size target doubled:     err {err_tgt:.2e}"
          f" -> {'caught' if caught_target else 'MISSED'}")

    # The counts sampler reads stored values, not rows, so it must behave the same
    # whether the file is dense, CSR or CSC, and must still flag non-raw values.
    import scipy.sparse as sp

    layouts = {"dense": lambda m: m, "csr": sp.csr_matrix, "csc": sp.csc_matrix}
    raw = np.rint(counts).astype(np.float32)
    normalised = np.log1p(raw / np.maximum(raw.sum(1, keepdims=True), 1) * 1e4).astype(np.float32)
    sampler_ok = True
    for name, conv in layouts.items():
        for label, M, want_warning in (("counts", raw, False), ("log1p", normalised, True)):
            f = f"{tmp}/sample_{name}_{label}.h5ad"
            anndata.AnnData(X=conv(M.copy())).write_h5ad(f)
            got = bool(_value_warnings(_stored_value_sample(f)))
            if got != want_warning:
                sampler_ok = False
                print(f"  counts sampler, {name}/{label}: expected "
                      f"{'a warning' if want_warning else 'none'}, got the opposite -> FAIL")
    print(f"  counts sampler across dense/CSR/CSC, both directions"
          f" -> {'PASS' if sampler_ok else 'FAIL'}")

    return ok and caught_shuffle and caught_target and sampler_ok
