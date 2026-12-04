"""Build CellGemma baselines from your own .h5ad file.

The model card fixes the preprocessing: pseudobulk raw counts, subset to the
decoder's genes, library-size normalise, log1p. This module does exactly that and
returns the same (genes, control, baseline) triple as cellgemma.load_control_cell,
so any of the 13 decoders can be used, not just the two Google ships cells for.

It deliberately does not import cellgemma: inspecting a file should not load 16 GB
of model weights. That costs one duplicated four-line JSON helper.

    python userdata.py inspect mydata.h5ad
    python userdata.py check mydata.h5ad --dataset k562 --group-by cell_type
"""
import argparse
import json
import os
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


def dataset_genes(dataset: str) -> tuple[list[str], np.ndarray]:
    """The decoder's gene space and its mean-shift vector, in a fixed order.

    For tahoe and k562, where controls_sample.json lets this be checked, these keys
    are exactly the gene set those controls use.
    """
    md = load_hf_json(f"decoders/{dataset}/mean_delta_global.json")
    genes = [g.upper() for g in md]
    return genes, np.array([float(md[g]) for g in md], dtype=np.float32)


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


def _symbols(adata, gene_column=None) -> tuple[np.ndarray, str]:
    """Gene symbols as uppercase strings, plus where they came from. Ensembl IDs in
    var_names are a common h5ad shape, so look for a symbol column before giving up."""
    if gene_column:
        if gene_column not in adata.var.columns:
            raise KeyError(f"var has no column {gene_column!r}; found {list(adata.var.columns)}")
        return adata.var[gene_column].astype(str).str.upper().to_numpy(), f"var[{gene_column!r}]"
    names = adata.var_names.astype(str)
    if names.str.startswith(("ENSG", "ENSMUSG")).mean() > 0.5:
        for cand in ("gene_symbol", "gene_symbols", "gene_name", "gene_names", "symbol", "feature_name"):
            if cand in adata.var.columns:
                return (adata.var[cand].astype(str).str.upper().to_numpy(),
                        f"var[{cand!r}] (var_names are Ensembl IDs)")
        raise ValueError(
            "var_names look like Ensembl IDs and no symbol column was found. "
            f"Pass --gene-column with one of: {list(adata.var.columns)}"
        )
    return names.str.upper().to_numpy(), "var_names"


def layer_names(adata) -> list[str]:
    """anndata 0.13 lists an empty layers mapping as [None], not []."""
    return [k for k in adata.layers if k is not None]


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
    if sample.size:
        hi = float(sample.max())
        if not np.allclose(sample, np.round(sample)):
            warnings.append(f"Values are not integers (max {hi:.2f}); CellGemma expects raw counts.")
        elif hi < 30:
            warnings.append(f"Highest value is only {hi:.0f}; this may already be normalised or log1p'd.")
    return X, warnings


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
    symbols, _ = _symbols(adata, gene_column)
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


def inspect_h5ad(path, gene_column=None, layer=None):
    """Print what's in the file and how well its genes match each decoder."""
    import anndata

    adata = anndata.read_h5ad(path)
    print(f"{path}\n  {adata.n_obs:,} cells x {adata.n_vars:,} genes")
    print(f"  layers: {layer_names(adata) or 'none'}")
    _, warnings = _counts_matrix(adata, layer)

    print("\nobs columns (candidates for --group-by / --where):")
    for col in adata.obs.columns:
        vals = adata.obs[col].astype(str)
        uniq = vals.unique()
        if len(uniq) <= 25:
            top = vals.value_counts().head(6)
            shown = ", ".join(f"{k} ({v:,})" for k, v in top.items())
            more = f", +{len(uniq) - len(top)} more" if len(uniq) > len(top) else ""
            print(f"  {col:28} {len(uniq):>5} values: {shown}{more}")
        else:
            print(f"  {col:28} {len(uniq):>5} values (too many to list)")

    print(f"\nvar columns: {list(adata.var.columns) or 'none'}")
    try:
        symbols, source = _symbols(adata, gene_column)
    except ValueError as e:
        print(f"  gene symbols: {e}")
        return
    print(f"  gene symbols: from {source}, e.g. {', '.join(symbols[:5])}")

    print("\ngene overlap per decoder (how much of the decoder's space your file covers):")
    present = set(symbols)
    for ds in ("tahoe", "k562", "hepg2", "jurkat", "rpe1", "sciplex", "emeraldbay",
               "l1000", "norman", "vcc", "parse", "dong", "tisch"):
        genes, _ = dataset_genes(ds)
        hit = len(present & set(genes))
        flag = "" if hit / len(genes) >= 0.5 else "   <- low"
        print(f"  {ds:12} {hit:6,} / {len(genes):,} ({hit / len(genes):5.1%}){flag}")
    for w in warnings:
        print(f"\nWarning: {w}")


def _parse_where(pairs):
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"--where needs COLUMN=VALUE, got {p!r}")
        col, val = p.split("=", 1)
        out.setdefault(col, []).append(val)
    return out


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

    return ok and caught_shuffle and caught_target


def run_predict(a):
    """Predict from an .h5ad baseline. Imports cellgemma late: loading 16 GB of
    weights before the file has even been read would waste a failed run."""
    import time

    bs = load_h5ad_baselines(
        a.path, a.dataset, layer=a.layer, gene_column=a.gene_column,
        obs_filter=_parse_where(a.where), group_by=a.group_by,
        min_cells=a.min_cells, target_sum=a.target_sum,
    )
    for w in dict.fromkeys(w for b in bs for w in b.warnings):
        print(f"Warning: {w}", flush=True)
    print(f"{len(bs)} baseline(s) from {a.path}; loading the model...", flush=True)
    import cellgemma as cg

    os.makedirs(a.out_dir, exist_ok=True)
    for b in bs:
        print(f"[{b.name}] {b.n_cells:,} cells, {(b.control > 0).sum():,} genes expressed", flush=True)
        t0 = time.time()
        text, expr, lfc = cg.predict(
            a.dataset, a.perturbation, max_new_tokens=a.max_new_tokens,
            profile=(b.genes, b.control, b.baseline),
        )
        stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in f"{a.dataset}_{b.name}")
        with open(f"{a.out_dir}/{stem}.txt", "w") as f:
            f.write(text)
        np.save(f"{a.out_dir}/{stem}_lfc.npy", lfc)
        np.savetxt(f"{a.out_dir}/{stem}.csv",
                   np.array([b.genes, b.control.astype(str), expr.astype(str), lfc.astype(str)]).T,
                   fmt="%s", delimiter=",",
                   header="gene,control_log1p,predicted_log1p,predicted_lfc", comments="")
        up = sum(t.startswith("+") for t in text.split())
        down = sum(t.startswith("-") for t in text.split())
        print(f"  {time.time() - t0:.0f}s, +{up}/-{down} genes -> {a.out_dir}/{stem}.csv", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="round-trip the shipped control cells; exits non-zero on failure")
    for cmd in ("inspect", "check", "predict"):
        p = sub.add_parser(cmd)
        p.add_argument("path")
        p.add_argument("--gene-column", help="var column holding gene symbols (for Ensembl-indexed files)")
        p.add_argument("--layer", help="layer holding raw counts (default: X)")
        if cmd in ("check", "predict"):
            p.add_argument("--dataset", required=True, help="decoder whose gene space to build for, e.g. k562")
            p.add_argument("--group-by", help="obs column: one baseline per level")
            p.add_argument("--where", action="append", metavar="COL=VALUE",
                           help="keep only matching cells; repeatable")
            p.add_argument("--min-cells", type=int, default=10)
            p.add_argument("--target-sum", type=float, help="override the library-size target")
        if cmd == "predict":
            p.add_argument("--perturbation", required=True,
                           help="exactly as the model card formats it, e.g. "
                                "'Drug name: Panobinostat\nDrug SMILES: ...\nConcentration: 0.5 uM'")
            p.add_argument("--max-new-tokens", type=int, default=8192)
            p.add_argument("--out-dir", default="outputs")
    a = ap.parse_args()

    if getattr(a, "path", None) and not os.path.exists(a.path):
        raise SystemExit(f"error: no such file: {a.path}")

    if a.cmd == "selftest":
        print("selftest against the shipped k562 control cells:")
        if not selftest():
            raise SystemExit("SELFTEST FAILED")
        print("selftest passed")
        return

    if a.cmd == "inspect":
        inspect_h5ad(a.path, a.gene_column, a.layer)
        return

    if a.cmd == "predict":
        run_predict(a)
        return

    bs = load_h5ad_baselines(
        a.path, a.dataset, layer=a.layer, gene_column=a.gene_column,
        obs_filter=_parse_where(a.where), group_by=a.group_by,
        min_cells=a.min_cells, target_sum=a.target_sum,
    )
    print(f"{len(bs)} baseline(s) for the {a.dataset} decoder "
          f"({bs[0].genes_found:,} of {len(bs[0].genes):,} decoder genes present, "
          f"library-size target {bs[0].target_sum:,.0f})")
    for b in bs:
        top = [b.genes[i] for i in np.argsort(b.control)[::-1][:8]]
        print(f"  {b.name:28} {b.n_cells:>7,} cells | {(b.control > 0).sum():>6,} genes expressed"
              f" | {b.counts_mapped:5.1%} of counts kept | top: {' '.join(top)}")
    for w in dict.fromkeys(w for b in bs for w in b.warnings):
        print(f"Warning: {w}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError) as e:
        # These carry a message naming the column or value at fault; a traceback
        # adds nothing for someone pointing the tool at their own file.
        raise SystemExit(f"error: {e.args[0] if e.args else e}")
