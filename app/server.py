"""Local web UI for CellGemma: a job queue around cellgemma.py.

Start from the repo root:
    HF_HUB_OFFLINE=1 .venv/bin/python -m uvicorn app.server:app --port 8001
"""
import csv
import io
import json
import queue
import threading
import time
import traceback
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from rdkit import Chem, RDLogger

import cellgemma as cg

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
RUNS.mkdir(exist_ok=True)
STATIC = Path(__file__).resolve().parent / "static"

# Only these two datasets ship control cells in controls_sample.json, so they are
# the only contexts a prediction can start from until a user-data loader exists.
CONTEXTS = {
    "tahoe": {"kind": "drug", "label": "Drug on A549 (Tahoe)"},
    "k562": {"kind": "knockdown", "label": "CRISPRi knockdown on K562"},
}
CONTROLS = cg.load_hf_json("controls_sample.json")
KG = cg.load_hf_json("kg_sentences.json")
DECODERS = {name: cg.load_decoder(name) for name in CONTEXTS}

jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
work: "queue.Queue[str]" = queue.Queue()
cancel_flags: dict[str, threading.Event] = {}


def canonical_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    return Chem.MolToSmiles(mol)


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
        return (
            f"Drug name: {job['drug_name']}\n"
            f"Drug SMILES: {job['smiles']}\n"
            f"Concentration: {job['concentration']:g} {job['unit']}"
        )
    # Combinations: one full "Gene knockdown:" entry per gene, in order (model card,
    # Best Practices 4). The card does not show the separator; a newline is assumed.
    return "\n".join(f"Gene knockdown: {KG[g].strip()}" for g in job["genes"])


def run_job(job_id: str):
    job = update(job_id, status="running", started=time.time())
    save_job(job)
    dataset = job["dataset"]
    decoder, mean_deltas = DECODERS[dataset]
    genes, ctrl, baseline = cg.load_control_cell(dataset, job["cell_idx"], mean_deltas)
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
    cell_idx: int = Field(0, ge=0)
    label: str = ""
    max_new_tokens: int = Field(8192, ge=256, le=8192)
    drug_name: str = ""
    smiles: str = ""
    concentration: float = Field(0, ge=0)
    unit: str = "uM"
    genes: list[str] = []


def public(job: dict) -> dict:
    return dict(job)


@app.get("/api/options")
def options():
    return {
        "contexts": [
            {
                "dataset": ds,
                **meta,
                "cell_line": CONTROLS[ds]["cell_line"],
                "cells": [c["cell_id"] for c in CONTROLS[ds]["cells"]],
            }
            for ds, meta in CONTEXTS.items()
        ],
        "kg_genes": sorted(KG),
        "device": str(cg.model.device),
    }


@app.get("/api/smiles")
def smiles_lookup(name: str):
    """Look a drug name up on PubChem (sends the name to NCBI) and return RDKit-canonical SMILES."""
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{urllib.parse.quote(name.strip())}/property/SMILES/JSON"
    )
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            props = json.load(r)["PropertyTable"]["Properties"][0]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise HTTPException(404, f"PubChem has no compound named {name!r}")
        raise HTTPException(502, f"PubChem returned HTTP {e.code}")
    except (urllib.error.URLError, TimeoutError) as e:
        raise HTTPException(502, f"Could not reach PubChem: {e}")
    return {"smiles": canonical_smiles(props["SMILES"]), "cid": props["CID"]}


@app.post("/api/jobs")
def create_job(body: JobIn):
    if body.dataset not in CONTEXTS:
        raise HTTPException(400, f"Unknown dataset {body.dataset!r}")
    n_cells = len(CONTROLS[body.dataset]["cells"])
    if body.cell_idx >= n_cells:
        raise HTTPException(400, f"cell_idx must be below {n_cells}")
    kind = CONTEXTS[body.dataset]["kind"]
    job = {
        "id": time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4],
        "created": time.time(),
        "status": "queued",
        "dataset": body.dataset,
        "kind": kind,
        "cell_idx": body.cell_idx,
        "cell_id": CONTROLS[body.dataset]["cells"][body.cell_idx]["cell_id"],
        "max_new_tokens": body.max_new_tokens,
        "tokens": 0,
    }
    if kind == "drug":
        if not body.drug_name.strip() or body.concentration <= 0:
            raise HTTPException(400, "A drug needs a name and a concentration above zero")
        if body.unit not in ("nM", "uM", "mM"):
            raise HTTPException(400, "Unit must be nM, uM or mM")
        try:
            smi = canonical_smiles(body.smiles)
        except ValueError as e:
            raise HTTPException(400, str(e))
        job.update(drug_name=body.drug_name.strip(), smiles=smi,
                   concentration=body.concentration, unit=body.unit)
        default_label = f"{job['drug_name']} {body.concentration:g} {body.unit}"
    else:
        genes = [g.strip().upper() for g in body.genes if g.strip()]
        missing = [g for g in genes if g not in KG]
        if not genes or missing:
            raise HTTPException(400, f"No knowledge-graph sentence for: {', '.join(missing)}"
                                if missing else "Add at least one gene")
        job["genes"] = genes
        default_label = " + ".join(genes) + " knockdown"
    job["label"] = body.label.strip() or default_label
    job["perturbation_text"] = perturbation_text(job)
    with jobs_lock:
        jobs[job["id"]] = job
    cancel_flags[job["id"]] = threading.Event()
    save_job(job)
    work.put(job["id"])
    return public(job)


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
    genes = CONTROLS[job["dataset"]]["genes"]
    genes = [g.upper() for g in genes]
    lfc, expr, ctrl = (np.load(d / f"{n}.npy") for n in ("lfc", "expr", "control"))
    up, down = cg.parse_genes((d / "output.txt").read_text(), {g: i for i, g in enumerate(genes)})
    _, _, baseline = cg.load_control_cell(job["dataset"], job["cell_idx"], DECODERS[job["dataset"]][1])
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
