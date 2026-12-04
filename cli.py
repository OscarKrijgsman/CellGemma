"""CellGemma command line: your own data or the sample cells, any of the 13 decoders.

    cli.py decoders                                  what each decoder is for
    cli.py inspect mydata.h5ad                       what's in the file (no model)
    cli.py check mydata.h5ad -d k562 --where perturbation=control
    cli.py predict -d k562 --h5ad mydata.h5ad --where perturbation=control \\
                   --knockdown MYC
    cli.py predict -d tahoe --sample-cell 0 --drug Panobinostat --conc 0.5uM
    cli.py selftest                                  preprocessing gate

Only `predict` and `examples` load the model, so inspecting a file costs seconds
rather than the 16 GB the weights need.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

import userdata as ud

DECODERS = {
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
SAMPLE_CELL_DATASETS = ("tahoe", "k562")
# Norman is CRISPR activation, not knockdown, but the model card documents only one
# genetic format ("Gene knockdown:"). Say so rather than imply the text is right.
ACTIVATION_DECODERS = ("norman",)


def cmd_decoders(a):
    print("Pick the decoder whose assay and normalisation match your data.\n")
    width = max(len(d) for d in DECODERS)
    for name, what in DECODERS.items():
        sample = "  <- sample cells included" if name in SAMPLE_CELL_DATASETS else ""
        print(f"  {name:<{width}}  {what}{sample}")
    print("\nOnly the two marked above ship sample cells you can predict from directly.")
    print("Every other decoder needs --h5ad with a baseline of your own.")
    print("\nnorman is a CRISPR activation screen. --knockdown writes the model card's")
    print("'Gene knockdown:' text, which is the only genetic format the card documents.")


def build_perturbation(a) -> str:
    """Turn the perturbation flags into the exact text the model card specifies."""
    import perturb

    chosen = [k for k in ("drug", "knockdown", "cytokine", "perturbation") if getattr(a, k, None)]
    if len(chosen) != 1:
        raise SystemExit(
            "error: give exactly one of --drug, --knockdown, --cytokine or --perturbation"
            + (f" (got {', '.join('--' + c for c in chosen)})" if chosen else "")
        )
    if a.perturbation:
        return a.perturbation
    if a.knockdown:
        return perturb.knockdown_text(a.knockdown)
    if a.cytokine:
        return perturb.cytokine_text(a.cytokine)

    if not a.conc:
        raise SystemExit("error: --drug needs --conc, e.g. --conc 0.5uM")
    value, unit = perturb.parse_concentration(a.conc)
    smiles = a.smiles
    if not smiles:
        print(f"Looking up {a.drug} on PubChem...", file=sys.stderr)
        try:
            smiles, cid = perturb.pubchem_smiles(a.drug)
        except perturb.PubChemError as e:
            raise SystemExit(f"error: {e}. Pass --smiles to skip the lookup.")
        print(f"  CID {cid}: {smiles}", file=sys.stderr)
    return perturb.drug_text(a.drug, smiles, value, unit)


def resolve_baselines(a):
    """Either pseudobulks from your .h5ad, or one of the shipped sample cells.

    Returns [(label, genes, control, baseline)].
    """
    if a.h5ad:
        bs = ud.load_h5ad_baselines(
            a.h5ad, a.dataset, layer=a.layer, gene_column=a.gene_column,
            obs_filter=parse_where(a.where), group_by=a.group_by,
            min_cells=a.min_cells, target_sum=a.target_sum,
        )
        for w in dict.fromkeys(w for b in bs for w in b.warnings):
            print(f"Warning: {w}", flush=True)
        print(f"{len(bs)} baseline{'s' if len(bs) != 1 else ''} from {a.h5ad}: "
              f"{bs[0].genes_found:,}/{len(bs[0].genes):,} decoder genes present "
              f"({bs[0].coverage:.1%}), library-size target {bs[0].target_sum:,.0f}", flush=True)
        return [(b.name, b.genes, b.control, b.baseline, b.n_cells) for b in bs]

    if a.dataset not in SAMPLE_CELL_DATASETS:
        raise SystemExit(
            f"error: no sample cells ship for the {a.dataset} decoder "
            f"(only {' and '.join(SAMPLE_CELL_DATASETS)}). Pass --h5ad with your own data."
        )
    _, mean_deltas = ud.dataset_genes(a.dataset)
    controls = ud.load_hf_json("controls_sample.json")[a.dataset]
    n = len(controls["cells"])
    if not 0 <= a.sample_cell < n:
        raise SystemExit(f"error: --sample-cell must be between 0 and {n - 1}")
    genes = [g.upper() for g in controls["genes"]]
    ctrl = np.array(controls["cells"][a.sample_cell]["expression"], dtype=np.float32)
    base = np.maximum(0.0, ctrl + mean_deltas)
    cid = controls["cells"][a.sample_cell]["cell_id"]
    return [(f"sample{a.sample_cell}_{cid}", genes, ctrl, base, 1)]


def parse_where(pairs):
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"error: --where needs COLUMN=VALUE, got {p!r}")
        col, val = p.split("=", 1)
        out.setdefault(col, []).append(val)
    return out


def cmd_predict(a):
    if a.dataset not in DECODERS:
        raise SystemExit(f"error: unknown decoder {a.dataset!r}. Run 'cli.py decoders' for the list.")
    if a.knockdown and a.dataset in ACTIVATION_DECODERS:
        print(f"Warning: {a.dataset} is a CRISPR activation screen, and --knockdown writes "
              f"'Gene knockdown:'. The model card documents no activation-specific format, "
              f"so this is a guess at the wording, not a documented one.", file=sys.stderr)
    text = build_perturbation(a)

    if a.dry_run:
        print("--- perturbation as it would be sent ---")
        print(text)
        print("--- end ---")
        if a.h5ad:
            for name, _, ctrl, _, n in resolve_baselines(a):
                print(f"baseline {name!r}: {n:,} cells, {(ctrl > 0).sum():,} genes expressed")
        return

    baselines = resolve_baselines(a)
    print("Loading the model...", flush=True)
    import cellgemma as cg

    os.makedirs(a.out_dir, exist_ok=True)
    for name, genes, ctrl, base, n_cells in baselines:
        print(f"[{name}] {n_cells:,} cell{'s' if n_cells != 1 else ''}, "
              f"{(ctrl > 0).sum():,} genes expressed", flush=True)
        t0 = time.time()
        out, expr, lfc = cg.predict(
            a.dataset, text, max_new_tokens=a.max_new_tokens, profile=(genes, ctrl, base)
        )
        stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in f"{a.dataset}_{name}")
        with open(f"{a.out_dir}/{stem}.txt", "w") as f:
            f.write(out)
        np.save(f"{a.out_dir}/{stem}_lfc.npy", lfc)
        with open(f"{a.out_dir}/{stem}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["gene", "control_log1p", "predicted_log1p", "predicted_lfc"])
            w.writerows(zip(genes, ctrl, expr, lfc))
        up = sum(t.startswith("+") for t in out.split())
        down = sum(t.startswith("-") for t in out.split())
        print(f"  {time.time() - t0:.0f}s, +{up}/-{down} genes -> {a.out_dir}/{stem}.csv", flush=True)


def cmd_examples(a):
    """The model card's own two examples, as a sanity check that the model runs."""
    import perturb

    runs = {
        "panobinostat": ("tahoe", lambda: perturb.drug_text(
            "Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5, "uM")),
        "myc": ("k562", lambda: perturb.knockdown_text(["MYC"])),
    }
    for name in (a.which or list(runs)):
        if name not in runs:
            raise SystemExit(f"error: no example {name!r}; pick from {', '.join(runs)}")
        dataset, make = runs[name]
        ns = argparse.Namespace(
            dataset=dataset, h5ad=None, sample_cell=0, perturbation=make(),
            drug=None, knockdown=None, cytokine=None, smiles=None, conc=None,
            max_new_tokens=a.max_new_tokens, out_dir=a.out_dir, dry_run=False,
            layer=None, gene_column=None, where=None, group_by=None,
            min_cells=10, target_sum=None,
        )
        cmd_predict(ns)


def add_data_args(p, h5ad_positional):
    g = p.add_argument_group("baseline from your own data")
    if h5ad_positional:
        g.add_argument("h5ad", help="path to your .h5ad")
    else:
        g.add_argument("--h5ad", help="path to your .h5ad; omit to use a shipped sample cell")
    g.add_argument("--where", action="append", metavar="COL=VALUE",
                   help="keep only matching cells, e.g. --where perturbation=control; repeatable")
    g.add_argument("--group-by", metavar="COL", help="one baseline per level of this obs column")
    g.add_argument("--min-cells", type=int, default=10, help="skip groups smaller than this (default 10)")
    g.add_argument("--gene-column", metavar="COL", help="var column with gene symbols, for Ensembl-indexed files")
    g.add_argument("--layer", help="layer holding raw counts (default: X)")
    g.add_argument("--target-sum", type=float, help="override the library-size normalisation target")


def main():
    ap = argparse.ArgumentParser(
        prog="cli.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("decoders", help="list the 13 decoders and what each is for").set_defaults(fn=cmd_decoders)
    sub.add_parser("selftest", help="verify preprocessing against the shipped controls").set_defaults(fn=None)

    p = sub.add_parser("inspect", help="show a file's cells, annotations and gene coverage (no model)")
    p.add_argument("h5ad")
    p.add_argument("--gene-column", metavar="COL",
                   help="var column with gene symbols, for Ensembl-indexed files")
    p.add_argument("--layer", help="layer holding raw counts (default: X)")
    p.set_defaults(fn=lambda a: ud.inspect_h5ad(a.h5ad, a.gene_column, a.layer))

    p = sub.add_parser("check", help="build baselines and summarise them, without running the model")
    p.add_argument("-d", "--decoder", "--dataset", dest="dataset", required=True,
                   metavar="NAME", help="decoder to build for; see 'cli.py decoders'")
    add_data_args(p, h5ad_positional=True)
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("predict", help="predict a perturbation response and write per-gene results")
    p.add_argument("-d", "--decoder", "--dataset", dest="dataset", required=True,
                   metavar="NAME", help="decoder to predict with; see 'cli.py decoders'")
    add_data_args(p, h5ad_positional=False)
    g = p.add_argument_group("baseline from a shipped sample cell (tahoe and k562 only)")
    g.add_argument("--sample-cell", type=int, default=0, metavar="N", help="which shipped control cell to start from (default 0)")
    g = p.add_argument_group("the perturbation: give exactly one")
    g.add_argument("--drug", metavar="NAME", help="drug name. Sends the name to PubChem to fetch its SMILES, unless --smiles is given")
    g.add_argument("--smiles", help="SMILES for --drug, skipping the PubChem lookup")
    g.add_argument("--conc", metavar="C", help="concentration for --drug, e.g. 0.5uM or 500nM")
    g.add_argument("--knockdown", action="append", metavar="GENE", help="gene to knock down; repeat for a combination")
    g.add_argument("--cytokine", action="append", metavar="GENE", help="cytokine as its gene name; repeatable")
    g.add_argument("--perturbation", metavar="TEXT", help="perturbation text you have formatted yourself, in the model card's layout")
    p.add_argument("--max-new-tokens", type=int, default=8192, help="generation cap (default 8192, up to ~15 min; 512 takes about a minute)")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--dry-run", action="store_true", help="print the perturbation text and stop, without loading the model")
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("examples", help="run the model card's own examples")
    p.add_argument("which", nargs="*", help="panobinostat and/or myc (default: both)")
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--out-dir", default="outputs")
    p.set_defaults(fn=cmd_examples)

    a = ap.parse_args()
    if a.cmd == "selftest":
        print("selftest against the shipped k562 control cells:")
        if not ud.selftest():
            raise SystemExit("SELFTEST FAILED")
        print("selftest passed")
        return
    if getattr(a, "h5ad", None) and not os.path.exists(a.h5ad):
        raise SystemExit(f"error: no such file: {a.h5ad}")
    a.fn(a)


def cmd_check(a):
    a.sample_cell = 0
    bs = ud.load_h5ad_baselines(
        a.h5ad, a.dataset, layer=a.layer, gene_column=a.gene_column,
        obs_filter=parse_where(a.where), group_by=a.group_by,
        min_cells=a.min_cells, target_sum=a.target_sum,
    )
    print(f"{len(bs)} baseline{'s' if len(bs) != 1 else ''} for the {a.dataset} decoder "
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
        raise SystemExit(f"error: {e.args[0] if e.args else e}")
