# CellGemma on Apple Silicon

Runs Google DeepMind's [CellGemma](https://huggingface.co/google/cellgemma-e4b) on a Mac, using the GPU via PyTorch's MPS backend. CellGemma predicts how a cell's transcriptome responds to a perturbation (a drug, a CRISPR knockdown, a cytokine) and returns ranked up- and downregulated genes. A small dataset-specific decoder then turns that list into expression and log-fold-change vectors.

`cellgemma.py` is the pipeline from the model card, with three changes:

- a fix for an indentation error in the card's `ExpressionDecoder` docstring, which stops the original from running;
- a progress line every 500 generated tokens, because a prediction takes minutes and `generate()` prints nothing;
- a `__main__` block that runs the card's two examples and saves the results to `outputs/`.

## Requirements

Tested on an M5 MacBook with 32 GB unified memory, macOS 27.2 and Python 3.15.2.

- **Memory:** the model is 8B parameters in bfloat16, about 16 GB. On 32 GB it fits, but close other heavy apps; the test runs pushed 5 GB into swap with a VM and Excel open. 16 GB machines won't hold it.
- **Disk:** 15.6 GB for the weights in `~/.cache/huggingface`.
- **Account:** none. The model is Apache 2.0 and not gated.

## Setup

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
HF_HUB_DISABLE_XET=1 .venv/bin/hf download google/cellgemma-e4b
```

Python 3.14, not 3.15: h5py, which reads `.h5ad`, has no 3.15 wheel and would have to be compiled. Everything else works on either.

The model is pinned to the GPU. With the model card's `device_map="auto"`, accelerate once offloaded layers to disk on this 32 GB Mac with half its memory free, which slows generation without any error; `cellgemma.py` now refuses to start if any layer lands off the GPU.

`HF_HUB_DISABLE_XET=1` is there on purpose. The default Xet transfer stalled at 537 MB into one shard and sat there for 8 minutes; plain HTTP finished, resuming on its own after read timeouts. Download time was about an hour on the connection used here.

## Run

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -u cellgemma.py                     # both examples
HF_HUB_OFFLINE=1 .venv/bin/python -u cellgemma.py myc_kd_k562         # one example
```

Keep `-u` and don't pipe the output through `tail` or `grep`. Buffered output makes a working run look hung for its whole duration.

## Web interface

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m uvicorn app.server:app --port 8001
```

Then open http://localhost:8001. The model loads once at startup and stays in memory.

- **Drug** runs on A549 control cells with the Tahoe decoder. Type a drug name and press *Look up SMILES* to fetch the structure from PubChem; this sends the drug name to NCBI and nothing else. Typed or fetched, every SMILES is canonicalised with RDKit, because RDKit's form matches the model card's example exactly.
- **Knockdown** runs on K562 control cells with the K562 Perturb-seq decoder. Add one gene, or several for a combinatorial knockdown. Genes need an entry in `kg_sentences.json` (19,881 do).
- **Options**: pick one of 100 control cells, and a token limit. 512 tokens gives the top ~250 genes in about a minute; 8,192 is the full prediction at up to 15 minutes.

Runs queue and execute one at a time in the background, so you can queue several and close the tab. Each run is saved under `runs/<id>/`, survives a server restart, and has a plot of predicted log-fold change against control expression, sortable up/down tables, CSV and raw-output downloads, and a comparison against any other finished run on the same cells. A run that was generating when the server stopped is marked failed; queued runs resume.

The comparison reports two correlations. Raw log-fold changes correlate strongly between any two runs on the same cell, because both include the dataset-wide mean shift: MYC vs MAX knockdown gave r = 0.80 on raw values and r = 0.15 on the model's residual. The residual figure is the one that says whether the model treats two perturbations alike.

Only `tahoe` and `k562` ship control cells, which is why the UI offers two contexts. The other 11 decoders need your own baseline.

Each run writes `outputs/<name>.txt` (the raw `+GENE/-GENE` list) and `outputs/<name>_lfc.npy` (predicted log-fold change per gene, in the decoder's gene order).

## What to expect

Measured on 2026-12-04:

| Example | Decoder | Time | Tokens | Up / down genes |
|---|---|---|---|---|
| Panobinostat 0.5 uM | `tahoe` | 874 s | 8,192 (hit the cap) | 2,048 / 2,048 |
| MYC knockdown | `k562` | 403 s | 3,609 | 789 / 1,015 |

Generation runs at about 9.6 tokens/s. A prediction that runs to the 8,192-token cap takes close to 15 minutes, so plan on a few predictions an hour. That suits checking a handful of conditions, not scoring a library.

Sampling is on (`temperature=0.7`, as the card recommends), so two runs of the same input give different lists. The top of the list is stable: a 64-token sample and the full Panobinostat run share MDM2, CA12, HSP90AA1 and H3-3B near the top. Lists can repeat a gene (the Panobinostat run had 4,096 entries for 3,543 genes); the card's `reconstruct` keeps the last entry for each gene.

## Using your own data

`userdata.py` builds baselines from your own `.h5ad`, which unlocks all 13 decoders instead of the two Google ships control cells for. It applies the model card's preprocessing in the card's order: pseudobulk raw counts, subset to the decoder's genes, library-size normalise, `log1p`.

Start by looking at the file. This needs no model and takes seconds:

```bash
.venv/bin/python userdata.py inspect mydata.h5ad
```

It prints the obs columns worth grouping or filtering on, where it found gene symbols, and what fraction of each decoder's gene space your file covers. Ensembl-indexed files are handled: it looks for a `gene_symbol`-style column, and `--gene-column` names one directly.

Then build the baselines and check them before spending GPU time:

```bash
.venv/bin/python userdata.py check mydata.h5ad --dataset k562 \
    --group-by cell_type --where treatment=DMSO --min-cells 50
```

One baseline per `--group-by` level, built only from cells matching every `--where`. It reports cells per group, genes expressed, and what share of counts landed in genes the decoder knows. A low share means a species or annotation mismatch.

Run it with the same arguments plus a perturbation:

```bash
.venv/bin/python userdata.py predict mydata.h5ad --dataset k562 \
    --group-by cell_type --where treatment=DMSO \
    --perturbation "Drug name: Panobinostat
Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1
Concentration: 0.5 uM"
```

Each group writes a CSV of per-gene control, predicted expression and log-fold change, plus the raw output and an `.npy`. Format the perturbation exactly as the model card does, and describe knockdowns and cytokines with the gene's sentence from `kg_sentences.json`, never the bare symbol.

**Pick the decoder that matches your assay**: `tahoe`, `sciplex`, `emeraldbay` or `l1000` for drugs; `k562`, `hepg2`, `jurkat`, `rpe1`, `vcc` or `norman` for CRISPR; `parse`, `dong` or `tisch` for cytokines and clinical samples. Decoders don't transfer across assays with different normalisation, so bulk L1000 and single-cell are not interchangeable.

**One caveat on normalisation.** Each training dataset was normalised to its own median library size, which I measured from the shipped control cells: 1,543 for tahoe, 12,142 for k562. Those two are applied exactly. For the other 11 decoders no control cells ship, so the target can't be measured; the loader falls back to the median library size of your own cells, which is the same rule, and prints the number it used. Override it with `--target-sum`. This affects the decoder's output scale, not the gene ranking the model sees.

Verify the preprocessing end to end at any time:

```bash
.venv/bin/python userdata.py selftest
```

It writes the shipped k562 control profiles back into an `.h5ad` as counts, runs them through the loader, and requires the published log1p values back exactly. Two mutations that must break it — counts moved onto the wrong gene names, and a doubled library-size target — have to be caught, so the check can't pass by accident.

That check is synthetic by construction. The loader was also run against real raw data: the 10,691 control cells of `ReplogleWeissman2022_K562_essential.h5ad`, preprocessed from counts and compared with Google's own k562 control profile. Pearson r 0.999, Spearman 0.993, and 963 of the top 1,000 ranked genes shared, which is the part the prompt actually carries.

The web UI still uses the sample control cells only.

CellGemma is a research model. Its predictions are hypotheses to test at the bench, not results.

## Licence

CellGemma weights: Apache 2.0, Google DeepMind. The pipeline code is adapted from the [model card](https://huggingface.co/google/cellgemma-e4b).
