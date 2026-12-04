"""Local web UI for CellGemma: a job queue around cellgemma.py.

Start from the repo root:
    HF_HUB_OFFLINE=1 .venv/bin/python -m uvicorn app.server:app --port 8001
"""
import csv
import io
import json
import os
import queue
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import cellgemma as cg
import perturb
import userdata as ud

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
RUNS.mkdir(exist_ok=True)
STATIC = Path(__file__).resolve().parent / "static"

# Only these two ship control cells in controls_sample.json. Every other decoder
# needs a baseline from the user's own .h5ad.
SAMPLE_DATASETS = {
    "tahoe": {"label": "A549 control cells (Tahoe)"},
    "k562": {"label": "K562 control cells (Nadig/Replogle)"},
}
CONTROLS = cg.load_hf_json("controls_sample.json")
KG = cg.load_hf_json("kg_sentences.json")

# Where the file picker looks. Colon-separated, like PATH. Unset means no listing,
# and the user types a path instead; the server reads only what they name.
DATA_DIRS = [Path(d).expanduser() for d in
             os.environ.get("CELLGEMMA_DATA_DIR", "").split(":") if d.strip()]

_decoders: dict[str, tuple] = {}
_decoder_lock = threading.Lock()


def decoder_for(name: str):
    """Load a decoder once and keep it. All 13 are reachable from user data, and
    each is a small MLP, so there is no reason to preload them all at startup."""
    if name not in ud.ALL_DECODERS:
        raise HTTPException(400, f"Unknown decoder {name!r}")
    with _decoder_lock:
        if name not in _decoders:
            _decoders[name] = cg.load_decoder(name)
        return _decoders[name]

jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
work: "queue.Queue[str]" = queue.Queue()
cancel_flags: dict[str, threading.Event] = {}


def save_job(job: dict):
    d = RUNS / job["id"]
    d.mkdir(exist_ok=True)
    tmp = d / "job.json.tmp"
    tmp.write_text(json.dumps(job, indent=2))
    tmp.replace(d / "job.json")


def update(job_id: str, **fields):
    with jobs_lock:
        jobs[job_id].update(fields)
        snapshot = dict(jobs[job_id])
    return snapshot


def perturbation_text(job: dict) -> str:
    if job["kind"] == "drug":
        return perturb.drug_text(job["drug_name"], job["smiles"], job["concentration"], job["unit"])
    if job["kind"] == "cytokine":
        return perturb.cytokine_text(job["genes"])
    return perturb.knockdown_text(job["genes"])


def build_profile(job: dict):
    """(genes, control, baseline) for one run, from the user's .h5ad or a sample cell.

    Pseudobulking an .h5ad reads the whole counts matrix, about 18 s for a 1.5 GB
    file. That runs in the worker thread, not the request, so submitting stays fast.
    """
    _, mean_deltas = decoder_for(job["dataset"])
    if job.get("source") != "h5ad":
        return cg.load_control_cell(job["dataset"], job["cell_idx"], mean_deltas)

    bs = ud.load_h5ad_baselines(
        job["h5ad"], job["dataset"],
        layer=job.get("layer") or None,
        gene_column=job.get("gene_column") or None,
        obs_filter=job.get("where") or None,
        group_by=None,
        min_cells=1,
        target_sum=job.get("target_sum") or None,
    )
    if not bs:
        raise ValueError("No cells matched the filters, so there is no baseline to predict from")
    b = bs[0]
    update(job["id"], n_cells=b.n_cells, genes_found=b.genes_found,
           coverage=round(b.coverage, 4), target_sum=round(b.target_sum, 1),
           baseline_warnings=b.warnings)
    return b.genes, b.control, b.baseline


def run_job(job_id: str):
    job = update(job_id, status="running", started=time.time())
    save_job(job)
    decoder, _ = decoder_for(job["dataset"])
    genes, ctrl, baseline = build_profile(job)
    job = update(job["id"], baseline_ready=True)
    save_job(job)
    prompt = cg.build_prompt(job["perturbation_text"], genes, ctrl, baseline)
    stop = cancel_flags[job_id]

    def on_progress(n, elapsed, done=False):
        snap = update(job_id, tokens=n, gen_seconds=round(elapsed, 1))
        if n % 250 == 0:
            save_job(snap)

    text = cg.generate(
        prompt,
        max_new_tokens=job["max_new_tokens"],
        on_progress=on_progress,
        should_stop=stop.is_set,
    )
    if stop.is_set():
        save_job(update(job_id, status="cancelled", finished=time.time()))
        return

    expr, lfc = cg.reconstruct(text, genes, ctrl, baseline, decoder)
    up, down = cg.parse_genes(text, {g: i for i, g in enumerate(genes)})
    d = RUNS / job_id
    (d / "output.txt").write_text(text)
    np.save(d / "lfc.npy", lfc)
    np.save(d / "expr.npy", expr)
    np.save(d / "control.npy", ctrl)
    np.save(d / "baseline.npy", baseline)
    (d / "genes.json").write_text(json.dumps(genes))
    save_job(update(
        job_id,
        status="done",
        finished=time.time(),
        n_up=len(up),
        n_down=len(down),
        n_unique=len(set(up) | set(down)),
    ))


def worker():
    while True:
        job_id = work.get()
        if cancel_flags[job_id].is_set():
            save_job(update(job_id, status="cancelled", finished=time.time()))
            continue
        try:
            run_job(job_id)
        except Exception as e:
            traceback.print_exc()
            save_job(update(job_id, status="failed", finished=time.time(), error=f"{type(e).__name__}: {e}"))


def restore():
    """Reload past runs. A run interrupted by a server stop is marked failed; queued runs resume."""
    for f in sorted(RUNS.glob("*/job.json")):
        job = json.loads(f.read_text())
        if job["status"] == "running":
            job.update(status="failed", error="Server stopped while this run was generating.")
            save_job(job)
        jobs[job["id"]] = job
        cancel_flags[job["id"]] = threading.Event()
    for job in sorted(jobs.values(), key=lambda j: j["created"]):
        if job["status"] == "queued":
            work.put(job["id"])


restore()
threading.Thread(target=worker, daemon=True).start()
app = FastAPI(title="CellGemma")


class JobIn(BaseModel):
    dataset: str
    kind: str = ""
    source: str = "sample"
    cell_idx: int = Field(0, ge=0)
    label: str = ""
    max_new_tokens: int = Field(8192, ge=256, le=8192)
    drug_name: str = ""
    smiles: str = ""
    concentration: float = Field(0, ge=0)
    unit: str = "uM"
    genes: list[str] = []
    # own-data baseline
    h5ad: str = ""
    where: dict[str, str] = {}
    group_by: str = ""
    min_cells: int = Field(10, ge=1)
    gene_column: str = ""
    layer: str = ""
    target_sum: float | None = None


def checked_path(path: str) -> Path:
    p = Path(path).expanduser()
    if p.suffix != ".h5ad":
        raise HTTPException(400, f"Not an .h5ad file: {path}")
    if not p.is_file():
        raise HTTPException(400, f"No such file: {p}")
    return p


def group_counts(path: Path, group_by: str, where: dict) -> list[tuple[str, int]]:
    """Cells per group_by level among the filtered cells, read from obs alone.

    backed="r" leaves the counts matrix on disk, so this answers in well under a
    second even on a 1.5 GB file and can run inside the request.
    """
    import anndata

    obs = anndata.read_h5ad(str(path), backed="r").obs
    mask = np.ones(len(obs), dtype=bool)
    for col, val in where.items():
        if col not in obs.columns:
            raise HTTPException(400, f"No obs column {col!r} in the file")
        mask &= obs[col].astype(str).values == str(val)
    if not mask.any():
        raise HTTPException(400, "No cells match those filters")
    if group_by not in obs.columns:
        raise HTTPException(400, f"No obs column {group_by!r} in the file")
    vals, counts = np.unique(obs[group_by].astype(str).values[mask], return_counts=True)
    return [(str(v), int(c)) for v, c in zip(vals, counts)]


def public(job: dict) -> dict:
    return dict(job)


@app.get("/api/options")
def options():
    return {
        "decoders": [{"name": n, "what": ud.DECODER_WHAT[n],
                      "assay": ud.DECODER_ASSAY[n],
                      "has_sample_cells": n in SAMPLE_DATASETS} for n in ud.ALL_DECODERS],
        "sample_cells": {
            ds: {"label": meta["label"], "cell_line": CONTROLS[ds]["cell_line"],
                 "cells": [c["cell_id"] for c in CONTROLS[ds]["cells"]]}
            for ds, meta in SAMPLE_DATASETS.items()
        },
        "kg_genes": sorted(KG),
        "data_dirs": [str(d) for d in DATA_DIRS],
        "device": str(cg.model.device),
    }


@app.get("/api/files")
def list_files():
    """The .h5ad files under CELLGEMMA_DATA_DIR. Empty if it is unset; a path can
    still be typed, and nothing outside what the user names is ever read."""
    out, missing = [], []
    for d in DATA_DIRS:
        if not d.is_dir():
            missing.append(str(d))
            continue
        for f in sorted(d.rglob("*.h5ad")):
            st = f.stat()
            out.append({"path": str(f), "name": f.name, "dir": str(f.parent),
                        "size_mb": round(st.st_size / 1e6, 1), "mtime": st.st_mtime})
    return {"data_dirs": [str(d) for d in DATA_DIRS], "missing_dirs": missing, "files": out}


@app.get("/api/inspect")
def inspect(path: str, gene_column: str = "", layer: str = ""):
    """Cells, obs columns and per-decoder gene coverage. Reads obs/var only."""
    f = checked_path(path)
    try:
        return ud.summarise_h5ad(str(f), gene_column or None, layer or None)
    except (ValueError, KeyError, OSError) as e:
        raise HTTPException(400, f"{type(e).__name__}: {e}")


@app.get("/api/smiles")
def smiles_lookup(name: str):
    """Look a drug name up on PubChem (sends the name to NCBI) and return RDKit-canonical SMILES."""
    try:
        smiles, cid = perturb.pubchem_smiles(name)
    except perturb.PubChemError as e:
        raise HTTPException(404 if "no compound" in str(e) else 502, str(e))
    return {"smiles": smiles, "cid": cid}


@app.post("/api/jobs")
def create_job(body: JobIn):
    """Queue one run, or one per --group-by level. Returns the runs created."""
    if body.dataset not in ud.ALL_DECODERS:
        raise HTTPException(400, f"Unknown decoder {body.dataset!r}")
    kind = body.kind or ("drug" if body.dataset == "tahoe" else "knockdown")
    if kind not in ("drug", "knockdown", "cytokine"):
        raise HTTPException(400, f"kind must be drug, knockdown or cytokine, not {kind!r}")

    shared = {"dataset": body.dataset, "kind": kind, "source": body.source,
              "max_new_tokens": body.max_new_tokens, "tokens": 0}

    if kind == "drug":
        if not body.drug_name.strip() or body.concentration <= 0:
            raise HTTPException(400, "A drug needs a name and a concentration above zero")
        if body.unit not in ("nM", "uM", "mM"):
            raise HTTPException(400, "Unit must be nM, uM or mM")
        try:
            smi = perturb.canonical_smiles(body.smiles)
        except ValueError as e:
            raise HTTPException(400, str(e))
        shared.update(drug_name=body.drug_name.strip(), smiles=smi,
                      concentration=body.concentration, unit=body.unit)
        default_label = f"{shared['drug_name']} {body.concentration:g} {body.unit}"
    else:
        genes = [g.strip().upper() for g in body.genes if g.strip()]
        missing = [g for g in genes if g not in KG]
        if not genes or missing:
            raise HTTPException(400, f"No knowledge-graph sentence for: {', '.join(missing)}"
                                if missing else "Add at least one gene")
        shared["genes"] = genes
        default_label = " + ".join(genes) + (" knockdown" if kind == "knockdown" else " cytokine")

    if body.source == "sample":
        if body.dataset not in SAMPLE_DATASETS:
            raise HTTPException(400, f"No sample cells ship for the {body.dataset} decoder. "
                                     f"Use your own .h5ad, or pick "
                                     f"{' or '.join(SAMPLE_DATASETS)}.")
        cells = CONTROLS[body.dataset]["cells"]
        if body.cell_idx >= len(cells):
            raise HTTPException(400, f"cell_idx must be below {len(cells)}")
        variants = [{"cell_idx": body.cell_idx,
                     "cell_id": cells[body.cell_idx]["cell_id"],
                     "baseline_name": cells[body.cell_idx]["cell_id"]}]
    elif body.source == "h5ad":
        f = checked_path(body.h5ad)
        base = {"h5ad": str(f), "where": dict(body.where), "gene_column": body.gene_column,
                "layer": body.layer, "target_sum": body.target_sum}
        if body.group_by:
            levels = group_counts(f, body.group_by, body.where)
            kept = [(v, c) for v, c in levels if c >= body.min_cells]
            skipped = [{"group": v, "n_cells": c} for v, c in levels if c < body.min_cells]
            if not kept:
                raise HTTPException(400, f"Every {body.group_by} group is below min_cells="
                                         f"{body.min_cells}: " +
                                         ", ".join(f"{v} ({c})" for v, c in levels))
            variants = [{**base, "where": {**base["where"], body.group_by: v},
                         "group_by": body.group_by, "baseline_name": v,
                         "n_cells_expected": c, "skipped_groups": skipped}
                        for v, c in kept]
        else:
            variants = [{**base, "baseline_name": f.stem}]
    else:
        raise HTTPException(400, f"source must be sample or h5ad, not {body.source!r}")

    created, now = [], time.time()
    for i, var in enumerate(variants):
        label = body.label.strip() or default_label
        if len(variants) > 1:
            label = f"{label} [{var['baseline_name']}]"
        job = {
            "id": time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4],
            # Stagger so queued runs keep the order they were submitted in.
            "created": now + i * 1e-3,
            "status": "queued",
            **shared, **var, "label": label,
        }
        job["perturbation_text"] = perturbation_text(job)
        with jobs_lock:
            jobs[job["id"]] = job
        cancel_flags[job["id"]] = threading.Event()
        save_job(job)
        work.put(job["id"])
        created.append(public(job))
    return created


@app.get("/api/jobs")
def list_jobs():
    with jobs_lock:
        return [public(j) for j in sorted(jobs.values(), key=lambda j: -j["created"])]


def get_job(job_id: str) -> dict:
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(404, "No such run")
        return dict(jobs[job_id])


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    job = get_job(job_id)
    if job["status"] not in ("queued", "running"):
        raise HTTPException(409, f"Run is already {job['status']}")
    cancel_flags[job_id].set()
    return {"ok": True}


def load_result(job: dict):
    d = RUNS / job["id"]
    lfc, expr, ctrl = (np.load(d / f"{n}.npy") for n in ("lfc", "expr", "control"))
    if (d / "genes.json").exists():
        genes = json.loads((d / "genes.json").read_text())
        baseline = np.load(d / "baseline.npy")
    else:  # runs saved before the gene order and baseline were written out
        genes = [g.upper() for g in CONTROLS[job["dataset"]]["genes"]]
        _, mean_deltas = decoder_for(job["dataset"])
        _, _, baseline = cg.load_control_cell(job["dataset"], job["cell_idx"], mean_deltas)
    up, down = cg.parse_genes((d / "output.txt").read_text(), {g: i for i, g in enumerate(genes)})
    return genes, lfc, expr, ctrl, up, down, baseline


def first_ranks(names: list[str]) -> dict[str, int]:
    """Rank of each gene's first appearance; the model sometimes repeats a gene."""
    ranks = {}
    for i, g in enumerate(names):
        ranks.setdefault(g, i + 1)
    return ranks


@app.get("/api/jobs/{job_id}/result")
def result(job_id: str):
    job = get_job(job_id)
    if job["status"] != "done":
        raise HTTPException(409, f"Run is {job['status']}")
    genes, lfc, expr, ctrl, up, down, baseline = load_result(job)
    up_r, down_r = first_ranks(up), first_ranks(down)
    idx = {g: i for i, g in enumerate(genes)}
    return {
        "genes": genes,
        "lfc": np.round(lfc, 4).tolist(),
        "control": np.round(ctrl, 4).tolist(),
        # The perturbation-specific part: prediction minus the dataset-wide mean shift.
        "residual": np.round(expr - baseline, 4).tolist(),
        "up": [{"gene": g, "rank": r, "lfc": round(float(lfc[idx[g]]), 4)}
               for g, r in up_r.items()],
        "down": [{"gene": g, "rank": r, "lfc": round(float(lfc[idx[g]]), 4)}
                 for g, r in down_r.items()],
    }


@app.get("/api/jobs/{job_id}/download/{kind}")
def download(job_id: str, kind: str):
    job = get_job(job_id)
    if job["status"] != "done":
        raise HTTPException(409, f"Run is {job['status']}")
    name = job["label"].replace(" ", "_").replace("/", "-")
    if kind == "txt":
        return FileResponse(RUNS / job_id / "output.txt", filename=f"{name}_cellgemma.txt")
    if kind == "csv":
        genes, lfc, expr, ctrl, up, down, baseline = load_result(job)
        up_r, down_r = first_ranks(up), first_ranks(down)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["gene", "control_log1p", "predicted_log1p", "predicted_lfc", "model_call", "model_rank"])
        for i, g in enumerate(genes):
            call = "up" if g in up_r else "down" if g in down_r else ""
            rank = up_r.get(g) or down_r.get(g) or ""
            w.writerow([g, f"{ctrl[i]:.5f}", f"{expr[i]:.5f}", f"{lfc[i]:.5f}", call, rank])
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}_cellgemma.csv"'})
    raise HTTPException(404, "Download kind must be txt or csv")


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
