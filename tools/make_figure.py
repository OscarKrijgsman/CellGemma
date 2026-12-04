"""Emit docs/architecture.svg.

Colours were checked with the dataviz palette validator: #257de0 / #b35c00 pass
lightness, chroma, CVD separation (delta-E 28.1 protan, target >= 8) and contrast
against both light and dark surfaces. Provenance is spelled out inside every box
as well, so the figure never depends on colour alone.

Box height is computed from the line count. Hard-coding it clipped the text on
four boxes in the first version.
"""
W = 1180
GOOGLE, OURS = "#257de0", "#b35c00"
G_FILL, O_FILL = "#eaf2fd", "#fdf0e3"
INK, INK2, LINE = "#191919", "#5c5c5c", "#b4b4b4"
TAG_Y, TITLE_Y, BODY_Y, LEAD, PAD_B = 18, 38, 58, 16, 14

svg = []
esc = lambda t: str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
box_h = lambda lines: BODY_Y + max(0, len(lines) - 1) * LEAD + PAD_B


def box(x, y, w, title, lines, kind):
    """Draw a box, return its bottom edge."""
    stroke, fill = (GOOGLE, G_FILL) if kind == "g" else (OURS, O_FILL)
    dash = ' stroke-dasharray="6 4"' if kind == "o" else ""
    h = box_h(lines)
    svg.append(f'<rect class="bx" x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="2"{dash}/>')
    svg.append(f'<text x="{x+13}" y="{y+TAG_Y}" font-size="9.5" font-weight="700" letter-spacing="0.9" '
               f'fill="{stroke}">{"FROM GOOGLE" if kind == "g" else "BUILT HERE"}</text>')
    svg.append(f'<text x="{x+13}" y="{y+TITLE_Y}" font-size="15" font-weight="650" fill="{INK}">{esc(title)}</text>')
    for i, ln in enumerate(lines):
        svg.append(f'<text class="bt" x="{x+13}" y="{y+BODY_Y+i*LEAD}" font-size="11.5" fill="{INK2}">{esc(ln)}</text>')
    return y + h


def stage(y, n, text):
    svg.append(f'<text x="40" y="{y}" font-size="11" font-weight="700" letter-spacing="1.4" '
               f'fill="{INK2}">{n} — {text}</text>')


def arrow(x1, y1, x2, y2):
    d = f"M{x1},{y1} L{x2},{y2-8}" if x1 == x2 else \
        f"M{x1},{y1} L{x1},{(y1+y2)/2} L{x2},{(y1+y2)/2} L{x2},{y2-8}"
    svg.append(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="2" marker-end="url(#a)"/>')


# ---------- 1. inputs
stage(152, 1, "INPUTS")
y0 = 164
IN = [((40, 250), "Your .h5ad", ["any anndata file,", "raw counts"], "o"),
      ((312, 250), "controls_sample.json", ["100 sample cells each,", "tahoe and k562 only"], "g"),
      ((584, 250), "kg_sentences.json", ["19,881 gene", "description sentences"], "g"),
      ((856, 284), "A drug name", ["looked up on PubChem,", "canonicalised with RDKit"], "o")]
bot1 = max(box(x, y0, w, t, l, k) for (x, w), t, l, k in IN)

# ---------- 2. prepare
stage(bot1 + 34, 2, "PREPARE")
y1 = bot1 + 46
b_a = box(40, y1, 250, "userdata.py", ["pseudobulk → subset to the", "decoder's gene space →",
                                       "library-size normalise → log1p"], "o")
b_b = box(312, y1, 250, "load_control_cell", ["from the model card;", "baseline = control +",
                                              "mean_delta_global"], "g")
b_c = box(584, y1, 556, "perturb.py", ["writes the card's exact wording: Drug name / SMILES /",
                                       "Concentration, 'Gene knockdown: <sentence>', cytokine",
                                       "sentences. One home for it, shared by the CLI and the UI."], "o")
bot2 = max(b_a, b_b, b_c)
arrow(165, bot1 + 2, 165, y1)
arrow(437, bot1 + 2, 437, y1)
arrow(709, bot1 + 2, 800, y1)
arrow(998, bot1 + 2, 940, y1)

# ---------- 3. the model
stage(bot2 + 34, 3, "PREDICT")
y2 = bot2 + 46
b3 = box(40, y2, 1100, "build_prompt", ["PREAMBLE + the perturbation text + 'Source:' the top 1,000 control genes "
                                        "+ 'Mean Global prediction:' the top 1,000 baseline genes"], "g")
arrow(165, bot2 + 2, 450, y2)
arrow(437, bot2 + 2, 550, y2)
arrow(862, bot2 + 2, 700, y2)

y3 = b3 + 26
b4 = box(230, y3, 720, "Gemma 4 E4B", [
    "15.5 GB over 3 shards · 42 layers · a 282,240-token vocabulary in which all 19,881 known",
    "genes are one token each. Pinned to the Mac GPU (MPS) in bfloat16, about 9.6 tokens/s."], "g")
arrow(590, b3, 590, y3)

y4 = b4 + 26
b5 = box(230, y4, 720, "+GENE / −GENE", [
    "a ranked list of the genes moving up or down, relative to the dataset-wide mean shift"], "g")
arrow(590, b4, 590, y4)

y5 = b5 + 26
b6 = box(230, y5, 720, "ExpressionDecoder × 13", [
    "one small MLP per dataset: input_dim 12, hidden [32, 32, 32], 2,699 parameters ·",
    "turns that ranking into predicted expression and log-fold change for every gene"], "g")
arrow(590, b5, 590, y5)

# ---------- 4. out
stage(b6 + 34, 4, "RESULTS")
y6 = b6 + 46
b7 = box(40, y6, 1100, "cli.py  and  the web UI", [
    "CSV and .npy out · queued runs with live token counts and cancel · plot, sortable tables,",
    "run-to-run comparison · saved under runs/ and restored after a restart"], "o")
arrow(590, b6, 590, y6)

H = b7 + 40
head = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="system-ui,-apple-system,Segoe UI,sans-serif">',
        f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker></defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="40" y="46" font-size="23" font-weight="700" fill="{INK}">'
        f'CellGemma on a Mac: what Google ships, and what wraps it</text>',
        f'<text x="40" y="70" font-size="13" fill="{INK2}">'
        f'Google supplies the model and the prediction maths. Everything that gets your own cells in, '
        f'and results back out, was built here.</text>']
# legend, sized to its own text
lx, lw = W - 396, 356
head += [f'<rect x="{lx}" y="92" width="{lw}" height="44" rx="8" fill="#fbfbfb" stroke="{LINE}"/>',
         f'<rect x="{lx+16}" y="106" width="15" height="15" rx="4" fill="{G_FILL}" stroke="{GOOGLE}" stroke-width="2"/>',
         f'<text x="{lx+39}" y="118" font-size="12" fill="{INK}">From Google, Apache 2.0</text>',
         f'<rect x="{lx+203}" y="106" width="15" height="15" rx="4" fill="{O_FILL}" stroke="{OURS}" '
         f'stroke-width="2" stroke-dasharray="4 3"/>',
         f'<text x="{lx+226}" y="118" font-size="12" fill="{INK}">Built here</text>']
open("docs/architecture.svg", "w").write("\n".join(head + svg + ["</svg>"]))
print(f"wrote docs/architecture.svg  ({W} x {H})")

# Render to PNG and refuse to ship text that escapes its box. SVG has no layout
# engine, so nothing but a real render can catch this; the first version clipped
# four boxes and looked fine as XML.
import pathlib
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    br = pw.chromium.launch()
    pg = br.new_page(viewport={"width": W, "height": H}, device_scale_factor=2)
    pg.goto(pathlib.Path("docs/architecture.svg").resolve().as_uri())
    pg.wait_for_timeout(300)
    pg.screenshot(path="docs/architecture.png")
    spill = pg.evaluate("""() => {
      const bx = [...document.querySelectorAll('.bx')].map(r => r.getBoundingClientRect());
      return [...document.querySelectorAll('.bt')].filter(t => {
        const b = t.getBoundingClientRect();
        return !bx.some(r => b.left >= r.left - 3 && b.right <= r.right + 3
                          && b.top >= r.top - 3 && b.bottom <= r.bottom + 3);
      }).map(t => t.textContent.slice(0, 64));
    }""")
    br.close()
print(f"wrote docs/architecture.png  ({len(svg)} elements)")
if spill:
    for t in spill:
        print("  SPILL:", t)
    raise SystemExit(f"{len(spill)} text lines escape their box")
print("no text escapes its box")
