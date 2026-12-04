# Commands

Run from the repo root. `HF_HUB_OFFLINE=1` stops Hugging Face from checking the network on every load.

- Web UI: `HF_HUB_OFFLINE=1 .venv/bin/python -m uvicorn app.server:app --port 8001` (check the port with `lsof -i:8001` first)
- CLI: `HF_HUB_OFFLINE=1 .venv/bin/python -u cli.py predict -d k562 --sample-cell 0 --knockdown MYC --max-new-tokens 512`
- Perturbation text without loading the model: add `--dry-run`
- Syntax check after edits: `.venv/bin/python -m py_compile cli.py cellgemma.py userdata.py perturb.py app/server.py`
- Preprocessing gate: `HF_HUB_OFFLINE=1 .venv/bin/python cli.py selftest` (exits non-zero on failure; run after any change to userdata.py)
- JS syntax: `/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc tools/jscheck.js -- app/static/app.js` (JavaScriptCore ships with macOS; parses without a DOM)
- Browser gate, with the server running: `.venv/bin/python tools/uicheck.py` (exits non-zero on any console error; run after any change to app/static/)
- Figure: `.venv/bin/python tools/make_figure.py` regenerates `docs/architecture.svg` and `.png` from source. Do not hand-edit the SVG. It renders in Chromium and exits non-zero if any box text escapes its box, which an XML check cannot see.

There is no pytest suite. Node is not installed. `playwright` is in the venv for `tools/uicheck.py` and is deliberately not in requirements.txt, which stays runtime-only; its chromium build is already in `~/Library/Caches/ms-playwright`.

# Traps

- Generation runs at about 9.6 tokens/s; a full prediction takes up to 15 minutes. Use `max_new_tokens=512` for quick checks.
- Never pipe a running prediction through `tail`/`grep`: buffered output looks like a hang.
- `runs/` holds saved UI runs and is gitignored. `.ui-settings.json` holds the UI's folder list and is gitignored too; delete it to reset the picker. `CELLGEMMA_DATA_DIR` seeds that list only when the file is absent, so exporting it will not change an existing one.
- The venv is Python 3.14, not 3.15: h5py has no 3.15 wheel.
- `userdata.py`, `perturb.py` and `cli.py` must not import cellgemma at module level; that would load 16 GB of weights just to inspect a file. cli.py imports it inside cmd_predict.
- Perturbation text formats live in `perturb.py` only, shared by cli.py and app/server.py. Do not re-spell them.
- Decoder names, descriptions and assays live in `userdata.py` (`DECODER_WHAT`, `DECODER_ASSAY`) only.
- Slicing rows of a backed h5ad is layout-dependent: the Norman file is CSC, so `X[:200]` scans all 361M stored values (4.9s, and the same for 8 rows). Use `_stored_value_sample`, which reads blocks of the value array.
- `anndata.read_h5ad(..., backed="r")` for anything needing only obs/var: 0.1s against 17.7s.
- uvicorn does not reload. After editing app/server.py or userdata.py, restart the server or you will test the old code; a stale server is what made the UI show "trained on undefined perturbations".
- A syntax-clean app.js can still be broken. Only the browser check catches a field the server never sends.
