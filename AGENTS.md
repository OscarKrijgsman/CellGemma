# Commands

Run from the repo root. `HF_HUB_OFFLINE=1` stops Hugging Face from checking the network on every load.

- Web UI: `HF_HUB_OFFLINE=1 .venv/bin/python -m uvicorn app.server:app --port 8001` (check the port with `lsof -i:8001` first)
- CLI: `HF_HUB_OFFLINE=1 .venv/bin/python -u cli.py predict -d k562 --sample-cell 0 --knockdown MYC --max-new-tokens 512`
- Perturbation text without loading the model: add `--dry-run`
- Syntax check after edits: `.venv/bin/python -m py_compile cli.py cellgemma.py userdata.py perturb.py app/server.py`
- Preprocessing gate: `HF_HUB_OFFLINE=1 .venv/bin/python cli.py selftest` (exits non-zero on failure; run after any change to userdata.py)

There is no pytest suite. Node is not installed, so app/static/app.js can only be checked in a browser.

# Traps

- Generation runs at about 9.6 tokens/s; a full prediction takes up to 15 minutes. Use `max_new_tokens=512` for quick checks.
- Never pipe a running prediction through `tail`/`grep`: buffered output looks like a hang.
- `runs/` holds saved UI runs and is gitignored.
- The venv is Python 3.14, not 3.15: h5py has no 3.15 wheel.
- `userdata.py`, `perturb.py` and `cli.py` must not import cellgemma at module level; that would load 16 GB of weights just to inspect a file. cli.py imports it inside cmd_predict.
- Perturbation text formats live in `perturb.py` only, shared by cli.py and app/server.py. Do not re-spell them.
