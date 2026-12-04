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
python3.15 -m venv .venv
.venv/bin/pip install -r requirements.txt
HF_HUB_DISABLE_XET=1 .venv/bin/hf download google/cellgemma-e4b
```

`HF_HUB_DISABLE_XET=1` is there on purpose. The default Xet transfer stalled at 537 MB into one shard and sat there for 8 minutes; plain HTTP finished, resuming on its own after read timeouts. Download time was about an hour on the connection used here.

## Run

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -u cellgemma.py                     # both examples
HF_HUB_OFFLINE=1 .venv/bin/python -u cellgemma.py myc_kd_k562         # one example
```

Keep `-u` and don't pipe the output through `tail` or `grep`. Buffered output makes a working run look hung for its whole duration.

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

The card's prompt format is fixed, and the model degrades if you change it. Your baseline needs the same preprocessing as the training data:

1. Pseudobulk raw counts, keep protein-coding genes, library-size normalise, `log1p`.
2. Use uppercase HGNC symbols.
3. Pick the decoder that matches your assay: `tahoe`, `sciplex`, `emeraldbay` or `l1000` for drugs; `k562`, `hepg2`, `jurkat`, `rpe1`, `vcc` or `norman` for CRISPR; `parse`, `dong` or `tisch` for cytokines and clinical samples. Decoders don't transfer across assays with different normalisation; bulk L1000 and single-cell are not interchangeable.
4. Describe knockdowns and cytokines with the gene's sentence from `kg_sentences.json`, not the bare symbol.

`load_control_cell` currently reads the sample controls shipped with the model. Swapping in your own baseline means replacing that function.

CellGemma is a research model. Its predictions are hypotheses to test at the bench, not results.

## Licence

CellGemma weights: Apache 2.0, Google DeepMind. The pipeline code is adapted from the [model card](https://huggingface.co/google/cellgemma-e4b).
