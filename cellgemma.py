"""CellGemma pipeline from the Hugging Face model card (google/cellgemma-e4b).

Run directly for the card's two examples; app/server.py imports it for the web UI.
"""
import time
import json
from huggingface_hub import hf_hub_download
import numpy as np
import safetensors.torch
import torch
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)


MODEL_ID = "google/cellgemma-e4b"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
# Pin to MPS: with device_map="auto", accelerate offloaded layers to disk on a
# 32 GB Mac with 47% memory free, which runs silently and slowly. Pinned, a model
# that doesn't fit fails at load instead.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map={"": "mps"} if torch.backends.mps.is_available() else "auto",
    dtype=torch.bfloat16,
).eval()
_offloaded = [n for n, p in model.named_parameters() if p.device.type == "meta"]
if _offloaded:
    raise RuntimeError(f"{len(_offloaded)} parameters were offloaded to disk, e.g. {_offloaded[0]}")


def load_hf_json(filename: str):
    """Download a JSON file from the CellGemma Hub repo."""
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


class ExpressionDecoder(nn.Module):
    """MLP decoder that predicts the expression change relative to baseline.
    The raw output goes through an ELU-like activation scaled by the control
    expression. This keeps negative deltas above baseline, so the predicted
    expression (baseline + delta) is never negative.
    Args:
        input_dim: Size of the input feature vector.
        hidden_dims: Hidden layer widths.
        max_exp_arg: Clamp on the exponent to avoid overflow.
    """
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name: str):
    """Load the named ExpressionDecoder and its global mean deltas."""
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

controls_all = load_hf_json("controls_sample.json")

def load_control_cell(dataset: str, cell_idx: int, mean_deltas: dict):
    """Returns genes, control expression and mean-shift baseline."""
    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    cell = controls["cells"][cell_idx]
    ctrl_expr = np.array(cell["expression"], dtype=np.float32)
    mean_deltas = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline

def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    """Formats the top-k expressed genes, highest first, as a sentence."""
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])

def build_prompt(perturbation_text, genes, ctrl_expr, baseline) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )

def _print_progress(n: int, elapsed: float, done: bool = False):
    if done:
        print(f"    done: {n} tokens in {elapsed:.0f}s", flush=True)
    elif n % 500 == 0:
        print(f"    {n} tokens, {elapsed:.0f}s", flush=True)


class _Progress:
    """Streamer that reports the generated-token count (generate() is otherwise silent)."""
    def __init__(self, on_progress):
        self.n, self.t0, self.first = 0, time.time(), True
        self.on_progress = on_progress
    def put(self, ids):
        if self.first:  # first call carries the prompt; time generation from here
            self.first = False
            self.t0 = time.time()
            return
        self.n += ids.numel()
        self.on_progress(self.n, time.time() - self.t0)
    def end(self):
        self.on_progress(self.n, time.time() - self.t0, done=True)


class _StopWhen(StoppingCriteria):
    def __init__(self, should_stop):
        self.should_stop = should_stop
    def __call__(self, input_ids, scores, **kwargs):
        return self.should_stop()


def generate(
    prompt: str,
    temperature: float = 0.7,
    max_new_tokens: int = 8192,
    on_progress=_print_progress,
    should_stop=None,
) -> str:
    """Generates ranked residual DEGs (+GENE / -GENE) with CellGemma."""
    inputs = tokenizer(
        f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            streamer=_Progress(on_progress),
            stopping_criteria=(
                StoppingCriteriaList([_StopWhen(should_stop)]) if should_stop else None
            ),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id],
        )
    return tokenizer.decode(
        outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()

def parse_genes(text: str, gene_to_idx: dict) -> tuple[list, list]:
    """Splits model output into known upregulated and downregulated genes."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down

def reconstruct(text, genes, ctrl_expr, baseline, decoder):
    """Returns (predicted_expr, predicted_lfc) using the ExpressionDecoder."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append(
                    [is_up, float(rank), float(len(up)), float(len(down))]
                    + task_oh
                )
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr

def predict(
    dataset: str,
    perturbation_text: str,
    cell_idx: int = 0,
    max_new_tokens: int = 8192,
    profile=None,
    **generate_kwargs,
):
    """Returns (text_output, predicted_expr, predicted_lfc) for one cell.

    profile: an optional (genes, control, baseline) triple, as userdata builds from
    an .h5ad. Without it the baseline comes from the sample controls, which exist
    only for tahoe and k562.
    """
    decoder, mean_deltas = load_decoder(dataset)
    if profile is None:
        genes, ctrl_expr, baseline = load_control_cell(
            dataset, cell_idx, mean_deltas
        )
    else:
        genes, ctrl_expr, baseline = profile
    prompt = build_prompt(perturbation_text, genes, ctrl_expr, baseline)
    text = generate(prompt, max_new_tokens=max_new_tokens, **generate_kwargs)
    predicted_expr, predicted_lfc = reconstruct(
        text, genes, ctrl_expr, baseline, decoder
    )
    return text, predicted_expr, predicted_lfc


if __name__ == "__main__":
    import sys
    print(f"device: {model.device}", flush=True)
    runs = {
        "panobinostat_tahoe": ("tahoe",
            "Drug name: Panobinostat\n"
            "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
            "Concentration: 0.5 uM"),
        "myc_kd_k562": ("k562",
            "Gene knockdown: " + load_hf_json("kg_sentences.json")["MYC"].strip()),
    }
    only = sys.argv[1:] or list(runs)
    for name in only:
        dataset, pert = runs[name]
        t0 = time.time()
        text, expr, lfc = predict(dataset, pert)
        dt = time.time() - t0
        n_up = sum(t.startswith("+") for t in text.split())
        n_down = sum(t.startswith("-") for t in text.split())
        with open(f"outputs/{name}.txt", "w") as f:
            f.write(text)
        np.save(f"outputs/{name}_lfc.npy", lfc)
        print(f"[{name}] {dt:.0f}s  +{n_up}/-{n_down} genes  expr shape {expr.shape}  "
              f"max|lfc| {np.abs(lfc).max():.3f}", flush=True)
        print(f"  {text[:200]}...", flush=True)
