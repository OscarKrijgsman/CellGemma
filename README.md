# CellGemma on Apple Silicon

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](#setup)

Runs Google DeepMind's [CellGemma](https://huggingface.co/google/cellgemma-e4b) on a Mac, using the GPU via PyTorch's MPS backend. CellGemma predicts how a cell's transcriptome responds to a perturbation (a drug, a CRISPR knockdown, a cytokine) and returns ranked up- and downregulated genes. A small dataset-specific decoder then turns that list into expression and log-fold-change vectors.

![What Google ships and what wraps it](docs/architecture.svg)

Blue is Google's, orange dashed is ours, and each box says which it is. [ARCHITECTURE.md](ARCHITECTURE.md) has the component-by-component split behind it.

Four files:

- `cli.py` — the command line. Run predictions on your own data or the shipped sample cells.
- `cellgemma.py` — the model card's pipeline, with a fix for an indentation error in its `ExpressionDecoder` docstring that stops the original from running, a progress counter because `generate()` is silent for minutes at a time, and hooks for cancelling a run.
- `userdata.py` — reads your `.h5ad` and applies the card's preprocessing.
- `app/` — a local web UI over the same pipeline.

## Usage

Two entry points over one pipeline. Neither loads the model until a prediction starts.

```bash
# what the 13 decoders are, and which assay each suits
cli.py decoders

# look at your file first: cells, gene symbols, decoder coverage. No model, seconds.
cli.py inspect mydata.h5ad

# predict a knockdown from your own cells
cli.py predict -d k562 --h5ad mydata.h5ad --where perturbation=control --knockdown MYC

# or drive the same thing from a browser
python -m uvicorn app.server:app --port 8001
```

Prefix each with `HF_HUB_OFFLINE=1 .venv/bin/python -u` once set up. `--dry-run` prints the
exact text the model would receive without loading it, and `--max-new-tokens 512` turns a
15-minute run into a 1-minute look.

[Run](#run) has the full CLI, [Web interface](#web-interface) the browser version, and
[Using your own data](#using-your-own-data) covers `.h5ad` preprocessing, coverage and the
decoder-per-assay rule.

## Requirements

Tested on an M5 MacBook with 32 GB unified memory, macOS 27.2 and Python 3.14.10.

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

`cli.py` is the entry point. Everything goes through it, and nothing loads the model until a prediction actually starts.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -u cli.py decoders       # the 13 decoders, and what each is for
HF_HUB_OFFLINE=1 .venv/bin/python -u cli.py examples myc   # the model card's own example
```

A prediction names a decoder, a baseline and a perturbation:

```bash
# knockdown on a shipped sample cell
cli.py predict -d k562 --sample-cell 0 --knockdown MYC

# combination: repeat the flag
cli.py predict -d k562 --knockdown MYC --knockdown MAX

# drug, with SMILES fetched from PubChem by name
cli.py predict -d tahoe --sample-cell 0 --drug Panobinostat --conc 0.5uM

# your own cells
cli.py predict -d k562 --h5ad mydata.h5ad --where perturbation=control --knockdown MYC
```

`--smiles` skips the PubChem lookup, `--cytokine GENE` and `--perturbation TEXT` cover the other formats, and `--dry-run` prints the exact text the model would receive without loading it. Use `--max-new-tokens 512` for a one-minute look instead of the full 8,192.

Each run writes `<decoder>_<baseline>.csv` (per-gene control, predicted expression, log-fold change), the raw `+GENE/-GENE` output and an `.npy` to `--out-dir` (default `outputs/`).

Keep `-u` and don't pipe the output through `tail` or `grep`. Buffered output makes a working run look hung for its whole duration.

## Web interface

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m uvicorn app.server:app --port 8001
```

Then open http://localhost:8001. The model loads once at startup and stays in memory.

Point it at your data under **Folders to search** in the own-data panel: type or paste a folder, press Add, and its `.h5ad` files appear in the picker. A path that is not a readable directory is refused on the spot rather than showing up as an empty list. Folders are saved to `.ui-settings.json` (gitignored) and survive a restart, and the × on each chip removes it. `CELLGEMMA_DATA_DIR` still works as a colon-separated starting value for a fresh install, but it is no longer needed. The scan skips hidden directories and stops at 500 files, so a mistyped folder cannot hang the page; the server reads only the paths you give it.

A prediction is three independent choices:

- **Perturbation**: *Drug*, *Knockdown* or *Cytokine*. For a drug, press *Look up SMILES* to fetch the structure by name from PubChem; this sends the drug name to NCBI and nothing else. Typed or fetched, every SMILES is canonicalised with RDKit, because RDKit's form matches the model card's example exactly. Knockdown and cytokine genes need an entry in `kg_sentences.json` (19,881 do), and two or more genes make a combination.
- **Decoder**: any of the 13. The note under the picker says what it was trained on, and warns when the perturbation type does not match its assay, or when it ships no sample cells.
- **Baseline**: a shipped sample cell (`tahoe` and `k562` only), or your own `.h5ad`.

With your own file, the UI reads `obs`/`var` the moment you pick it, which takes about a second even on 1.5 GB, and shows cells, where it found gene symbols, and how much of the chosen decoder's gene space you cover. Then:

- **Keep only cells where**: add `column=value` filters. Values are typed, with the most frequent offered as suggestions, so a high-cardinality column still works — `perturbation=control` on a file with 2,058 perturbations is the usual case. A value that cannot exist is rejected before you queue anything.
- **One run per level of**: pick an `obs` column and the UI queues one run per group, each with that group added to its filters. *Skip groups smaller than* drops the thin ones. The button says how many runs it will create.
- **Preprocessing**: override the gene-symbol column, the counts layer, or the library-size target.

**Options** sets the token limit: 512 gives the top ~250 genes in about a minute; 8,192 is the full prediction at up to 15 minutes.

Runs queue and execute one at a time in the background, so you can queue several and close the tab. Each run is saved under `runs/<id>/`, survives a server restart, and has a plot of predicted log-fold change against control expression, sortable up/down tables, CSV and raw-output downloads, and a comparison against any other finished run on the same cells. A run that was generating when the server stopped is marked failed; queued runs resume.

Comparison is offered between runs on the same decoder, since that fixes the gene space. The caption says whether the two runs share a baseline; if they do not, part of the difference is the starting cells rather than the perturbation.

The comparison reports two correlations. Raw log-fold changes correlate strongly between any two runs on the same cell, because both include the dataset-wide mean shift: MYC vs MAX knockdown gave r = 0.80 on raw values and r = 0.15 on the model's residual. The residual figure is the one that says whether the model treats two perturbations alike.

Each run writes `outputs/<name>.txt` (the raw `+GENE/-GENE` list) and `outputs/<name>_lfc.npy` (predicted log-fold change per gene, in the decoder's gene order).

## What to expect

Measured on 2026-12-04:

| Example | Decoder | Time | Tokens | Up / down genes |
|---|---|---|---|---|
| Panobinostat 0.5 uM | `tahoe` | 874 s | 8,192 (hit the cap) | 2,048 / 2,048 |
| MYC knockdown | `k562` | 403 s | 3,609 | 789 / 1,015 |

Generation runs at about 9.6 tokens/s. A prediction that runs to the 8,192-token cap takes close to 15 minutes, so plan on a few predictions an hour. That suits checking a handful of conditions, not scoring a library.

Sampling is on (`temperature=0.7`, as the card recommends), so two runs of the same input give different lists. Lists can repeat a gene (the Panobinostat run had 4,096 entries for 3,543 genes); the card's `reconstruct` keeps the last entry for each gene.

**How much a run repeats itself.** MYC knockdown was run twice against an identical baseline, decoder and token cap:

| | same input, run twice |
|---|---|
| Pearson r, raw LFC | 0.74 |
| Pearson r, residual | 0.30 |
| top-50 upregulated shared | 36 / 50 |
| top-50 downregulated shared | 21 / 50 |

**0.30 is therefore the ceiling for residual agreement, not a floor to improve on**, and comparing two different perturbations against it needs that in mind. Gene identity is much steadier than per-gene value: the same erythroid genes top both lists, while MYC's own predicted LFC moved from -0.355 to -0.106 between the two. Treat the ranked list as the output and single LFC values as noisy; for anything you would act on, run it two or three times and keep the genes that recur.

## Using your own data

`cli.py` builds baselines from your own `.h5ad`, which unlocks all 13 decoders instead of the two Google ships control cells for. It applies the model card's preprocessing in the card's order: pseudobulk raw counts, subset to the decoder's genes, library-size normalise, `log1p`.

Start by looking at the file. This needs no model and takes seconds:

```bash
.venv/bin/python cli.py inspect mydata.h5ad
```

It prints the obs columns worth grouping or filtering on, where it found gene symbols, and what fraction of each decoder's gene space your file covers. Ensembl-indexed files are handled: it looks for a `gene_symbol`-style column, and `--gene-column` names one directly.

Then build the baselines and check them before spending GPU time:

```bash
.venv/bin/python cli.py check mydata.h5ad -d k562 \
    --group-by cell_type --where treatment=DMSO --min-cells 50
```

One baseline per `--group-by` level, built only from cells matching every `--where`. It reports cells per group, genes expressed, and what share of counts landed in genes the decoder knows. A low share means a species or annotation mismatch.

Then run it, with the same data flags plus a perturbation:

```bash
.venv/bin/python cli.py predict -d k562 --h5ad mydata.h5ad \
    --group-by cell_type --where treatment=DMSO \
    --drug Panobinostat --conc 0.5uM
```

One baseline, and one prediction, per `--group-by` level. The perturbation flags build the model card's exact formats for you, including the knowledge-graph sentence a knockdown or cytokine needs.

**Pick the decoder that matches your assay**: `tahoe`, `sciplex`, `emeraldbay` or `l1000` for drugs; `k562`, `hepg2`, `jurkat`, `rpe1`, `vcc` or `norman` for CRISPR; `parse`, `dong` or `tisch` for cytokines and clinical samples. Decoders don't transfer across assays with different normalisation, so bulk L1000 and single-cell are not interchangeable.

**One caveat on normalisation.** Each training dataset was normalised to its own median library size, which I measured from the shipped control cells: 1,543 for tahoe, 12,142 for k562. Those two are applied exactly. For the other 11 decoders no control cells ship, so the target can't be measured; the loader falls back to the median library size of your own cells, which is the same rule, and prints the number it used. Override it with `--target-sum`. This affects the decoder's output scale, not the gene ranking the model sees.

Verify the preprocessing end to end at any time:

```bash
.venv/bin/python cli.py selftest
```

It writes the shipped k562 control profiles back into an `.h5ad` as counts, runs them through the loader, and requires the published log1p values back exactly. Two mutations that must break it — counts moved onto the wrong gene names, and a doubled library-size target — have to be caught, so the check can't pass by accident.

**Coverage is what a baseline is worth.** Of the five Replogle/Nadig/Norman files tested here, only `NormanWeissman2019_filtered.h5ad` keeps the full transcriptome (33,694 genes); the others are pre-filtered to about 9,000. Pseudobulked onto the `k562` decoder that is 93.8% of its gene space against 41.8%, and it shows in the result: MYC knockdown off the Norman controls recovers the expected erythroid programme (KLF1, ALAS2, HBG1/2, HBZ, GYPA/B, HEMGN, SLC25A37) and calls MYC itself down, where the same perturbation off a pre-filtered baseline surfaced one of those nine genes. Check the coverage figure before trusting a run.

That check is synthetic by construction. The loader was also run against real raw data: the 10,691 control cells of `ReplogleWeissman2022_K562_essential.h5ad`, preprocessed from counts and compared with Google's own k562 control profile. Pearson r 0.999, Spearman 0.993, and 963 of the top 1,000 ranked genes shared, which is the part the prompt actually carries.

CellGemma is a research model. Its predictions are hypotheses to test at the bench, not results.

## Licence

This repo is Apache 2.0, the same licence as the model it wraps; see [LICENSE](LICENSE).

CellGemma's weights are Apache 2.0, Google DeepMind, and the pipeline in `cellgemma.py` is adapted from the [model card](https://huggingface.co/google/cellgemma-e4b). [ARCHITECTURE.md](ARCHITECTURE.md) says which parts those are.
