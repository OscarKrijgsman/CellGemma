# What this repo is

Google publishes CellGemma as model weights plus a page of example code. That gets you one
prediction, on one of two cell types Google ships, from a Python prompt. This repo is the
rest: a loader that puts your own cells in, a command line, a web interface, and the checks
that say whether the numbers coming out mean anything.

![Architecture](docs/architecture.svg)

The figure is also in [`docs/architecture.png`](docs/architecture.png) for slides. Blue is
Google's, orange dashed is ours; the provenance is written inside each box too, so it
survives a greyscale print.

## The split, in numbers

| | From Google | Built here |
|---|---|---|
| Model weights | 15.5 GB, 3 shards | — |
| Decoders | 13 MLPs, 2,699 parameters each | — |
| Reference data | `controls_sample.json`, `kg_sentences.json` | — |
| Pipeline code | ~179 lines, from the model card | ~2,900 lines |
| Cell types you can predict from | 2 | any `.h5ad` you own |
| Decoders reachable | 2 | all 13 |

Google's half is the hard half. The model is a Gemma 4 E4B: 42 layers, and a 282,240-token
vocabulary extended so that gene symbols are vocabulary items. All 19,881 genes in
`kg_sentences.json` encode to a single token, with ids above 271,000. A gene-shaped string
that is not in the vocabulary gets word-pieced instead, so the real `KRTAP4-3` costs one
token and an invented `KRTAP99-3` costs seven. Space-joined the way the prompt builds them,
the two 1,000-gene lists still come to about 4,000 tokens, against a 131,072-token context.
The `ExpressionDecoder` that turns the model's ranking back into expression values is 2,699
parameters. None of this is reimplemented here.

## What Google ships

- **The weights**, `google/cellgemma-e4b`, Apache 2.0, no gating. 15.5 GB in bfloat16.
- **Thirteen `ExpressionDecoder` MLPs**, one per training dataset (`input_dim` 12, hidden
  `[32, 32, 32]`, 2,699 parameters), each with a `mean_delta_global.json` holding that
  dataset's average per-gene shift. The shifts are the bulk of it: 7.5 MB of JSON against
  154 KB of weights. Their keys also *define* each decoder's gene space, which is what makes
  arbitrary user data mappable onto it.
- **`controls_sample.json`** — 100 control cells each for `tahoe` (19,720 genes) and `k562`
  (18,238 genes). The other eleven decoders ship no cells at all.
- **`kg_sentences.json`** — a one-line description for each of 19,881 genes. A knockdown or
  cytokine prompt is built from these, so a gene without one cannot be perturbed.
- **The pipeline**, from the model card: the preamble, the prompt layout, `generate`,
  `parse_genes`, `reconstruct`, `load_control_cell`. Kept in `cellgemma.py` close to as
  published.

## What was built around it

| File | Lines | What it does |
|---|---|---|
| `app/static/app.js` | 783 | the interface: plot, tables, filters, comparison |
| `app/server.py` | 582 | FastAPI, job queue, one run at a time, saved runs |
| `userdata.py` | 457 | `.h5ad` → a baseline any decoder accepts, plus the selftest |
| `cli.py` | 282 | one entry point: `decoders`, `inspect`, `check`, `predict`, `examples`, `selftest` |
| `cellgemma.py` | 234 | the card's pipeline, with ~55 lines of fixes (below) |
| `app/static/index.html` | 218 | markup |
| `app/static/style.css` | 168 | light and dark |
| `perturb.py` | 99 | the card's exact perturbation wording, in one place |
| `tools/` | 254 | the JS syntax gate, the browser gate, and the figure |

**`userdata.py` is the substitution.** It applies the card's preprocessing in the
card's order — pseudobulk raw counts, subset to the decoder's genes, library-size normalise,
`log1p` — and produces the same `(genes, control, baseline)` triple `load_control_cell`
does. That single substitution takes the tool from two shipped cell types to any file you
have, and from two decoders to thirteen.

**`perturb.py` exists because the wording is part of the input.** The model card fixes the
wording of a drug, a knockdown and a cytokine prompt, and says the model degrades if it
changes. Spelling those out in both the CLI and the server would be two things to keep in
step, so there is one copy.

## Changes made inside Google's own code

Four, all in `cellgemma.py`:

1. **The model card does not run as published.** Its `ExpressionDecoder` docstring is indented
   three spaces, which is an `IndentationError`.
2. **GPU pinning.** With the card's `device_map="auto"`, accelerate silently offloaded layers
   to disk on a 32 GB Mac with half its memory free — no error, just a slow run. The model is
   now pinned to MPS and refuses to start if any parameter lands on the meta device.
3. **A progress counter.** `generate()` prints nothing for up to fifteen minutes, which is
   indistinguishable from a hang. A streamer reports the token count.
4. **Cancellation**, via a `StoppingCriteria`, so a queued run can be stopped.

## What has actually been checked

- **Preprocessing round-trip.** `cli.py selftest` writes the shipped k562 control profiles back
  out as counts, runs them through the loader and requires the published `log1p` values back:
  error `0.00e+00`. Two mutations that must break it — counts moved onto the wrong gene names,
  a doubled library-size target — are confirmed caught, so it cannot pass by accident.
- **Against real raw data.** Pseudobulking the 10,691 control cells of
  `ReplogleWeissman2022_K562_essential.h5ad` reproduces Google's own k562 control profile at
  Pearson r 0.999, Spearman 0.993, 963 of the top 1,000 ranked genes shared.
- **The biology, once.** MYC knockdown off the Norman controls returns MYC itself down and an
  erythroid programme up (KLF1, ALAS2, HBG1/2, HBZ, GYPA/B, HEMGN, SLC25A37), which is the
  known consequence in K562.
- **Reproducibility.** The same input run twice gives residual r 0.30 and shares 36 of its top
  50 upregulated genes. Treat the ranked list as the result and single log-fold-change values
  as noisy.
- **The interface**, by driving a real browser (`tools/uicheck.py`) and failing on any console
  error. Both gates were run against deliberately broken builds to confirm they fail.

## Licence

CellGemma's weights and the pipeline code adapted from its model card are Apache 2.0, Google
DeepMind. Everything listed under *What was built around it* is this repo's own, released
under the same licence; see [LICENSE](LICENSE).
