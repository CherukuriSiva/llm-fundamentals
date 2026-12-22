"""Draw the concept diagrams for screen recording.

For every diagram this writes:
  diagrams/<name>.png                   1920x1080, all steps visible
  diagrams/builds/<name>_step<k>.png    one frame per reveal step (multi-step diagrams only)
  diagrams/excalidraw/<name>.excalidraw editable version (open at https://excalidraw.com)

Face-camera rule: nothing is drawn in the bottom-right corner
(x >= 1440 px and y >= 792 px of the 1920x1080 frame), where the OBS face
camera sits. The script measures every drawn element and fails if one
enters that zone.

Charts with real numbers (loss curves, attention, softmax) are produced by the
examples themselves. Run from the project root:

    python diagrams/generate_diagrams.py
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from mini_llm.tokenizer import WordTokenizer
from mini_llm.train import read_lines

OUT = ROOT / "diagrams"
BUILDS = OUT / "builds"
EXCALIDRAW = OUT / "excalidraw"

# One colour per kind of thing, used in every diagram.
BLUE = "#dbe8ff"  # text / tokens / input processing
PURPLE = "#ece1ff"  # model layers
ORANGE = "#ffe9cc"  # scores, probabilities, loss
GREEN = "#dcf5e3"  # results / outputs
GREY = "#eef0f3"  # neutral
RED = "#ffdcdc"  # stop / limits / warnings
WHITE = "#ffffff"
EDGE = "#33415c"
INK = "#1b2a41"
MUTED = "#55607a"

W, H, DPI = 16, 9, 120  # 16x9 units at 120 dpi = 1920x1080 px
FACECAM_X, FACECAM_Y = 12.0, 2.4  # no content at x >= 12 and y <= 2.4 (data units)


@dataclass
class Item:
    kind: str
    step: int
    props: dict


@dataclass
class Scene:
    name: str
    title: str
    subtitle: str = ""
    items: list[Item] = field(default_factory=list)

    def box(self, x, y, w, h, text="", color=BLUE, size=17, bold=False, step=1, dashed=False, mono=False):
        """(x, y) is the centre of the box."""
        self.items.append(Item("box", step, dict(x=x, y=y, w=w, h=h, text=text, color=color, size=size, bold=bold,
                                                 dashed=dashed, mono=mono)))

    def text(self, x, y, text, size=15, color=MUTED, ha="center", bold=False, italic=False, step=1, rotation=0,
             background=False, mono=False):
        self.items.append(Item("text", step, dict(x=x, y=y, text=text, size=size, color=color, ha=ha, bold=bold,
                                                  italic=italic, rotation=rotation, background=background,
                                                  mono=mono)))

    def arrow(self, start, end, label="", rad=0.0, step=1, width=2.2, color=EDGE, label_at=None, label_size=14):
        self.items.append(Item("arrow", step, dict(start=start, end=end, label=label, rad=rad, width=width,
                                                   color=color, label_at=label_at, label_size=label_size)))

    def circle(self, x, y, r, color, step=1):
        self.items.append(Item("circle", step, dict(x=x, y=y, r=r, color=color)))

    def line(self, start, end, color="#9aa7bd", width=0.7, step=1):
        self.items.append(Item("line", step, dict(start=start, end=end, color=color, width=width)))

    @property
    def steps(self) -> int:
        return max(item.step for item in self.items)


def arc_midpoint(start, end, rad):
    """Point halfway along a matplotlib 'arc3' curve (quadratic Bezier)."""
    (x1, y1), (x2, y2) = start, end
    dx, dy = x2 - x1, y2 - y1
    return (x1 + x2) / 2 + 0.5 * rad * dy, (y1 + y2) / 2 - 0.5 * rad * dx


def label_position(p: dict) -> tuple[float, float]:
    if p["label_at"]:
        return p["label_at"]
    mx, my = arc_midpoint(p["start"], p["end"], p["rad"])
    return mx, my + 0.25


# ---------------------------------------------------------------------------
# matplotlib rendering
# ---------------------------------------------------------------------------
def render(scene: Scene, max_step: int, path: Path) -> list[str]:
    """Draw items up to max_step. Returns descriptions of items inside the face-camera zone."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(W, H), dpi=DPI)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.text(0.5, 0.94, scene.title, ha="center", va="center", fontsize=30, weight="bold", color=INK)
    if scene.subtitle:
        fig.text(0.5, 0.885, scene.subtitle, ha="center", va="center", fontsize=17, color=MUTED)

    drawn = []
    for item in scene.items:
        if item.step > max_step:
            continue
        p = item.props
        artists = []
        if item.kind == "box":
            artists.append(ax.add_patch(FancyBboxPatch(
                (p["x"] - p["w"] / 2, p["y"] - p["h"] / 2), p["w"], p["h"],
                boxstyle="round,pad=0.02,rounding_size=0.18", facecolor=p["color"], edgecolor=EDGE,
                linewidth=2, linestyle="--" if p["dashed"] else "-")))
            if p["text"]:
                artists.append(ax.text(p["x"], p["y"], p["text"], ha="center", va="center", fontsize=p["size"],
                                       weight="bold" if p["bold"] else "normal", color=INK,
                                       family="DejaVu Sans Mono" if p["mono"] else "DejaVu Sans"))
        elif item.kind == "text":
            bbox = {"facecolor": "white", "edgecolor": "none", "pad": 3} if p["background"] else None
            artists.append(ax.text(p["x"], p["y"], p["text"], ha=p["ha"], va="center", fontsize=p["size"],
                                   color=p["color"], weight="bold" if p["bold"] else "normal",
                                   style="italic" if p["italic"] else "normal", rotation=p["rotation"], bbox=bbox,
                                   family="DejaVu Sans Mono" if p["mono"] else "DejaVu Sans"))
        elif item.kind == "arrow":
            artists.append(ax.add_patch(FancyArrowPatch(
                p["start"], p["end"], arrowstyle="-|>", mutation_scale=20 + 2 * p["width"], linewidth=p["width"],
                color=p["color"], connectionstyle=f"arc3,rad={p['rad']}", shrinkA=0, shrinkB=0)))
            if p["label"]:
                lx, ly = label_position(p)
                artists.append(ax.text(lx, ly, p["label"], ha="center", va="center", fontsize=p["label_size"],
                                       color=MUTED, style="italic",
                                       bbox={"facecolor": "white", "edgecolor": "none", "pad": 2}))
        elif item.kind == "circle":
            artists.append(ax.add_patch(Circle((p["x"], p["y"]), p["r"], facecolor=p["color"], edgecolor=EDGE,
                                               linewidth=1.5, zorder=3)))
        elif item.kind == "line":
            artists += ax.plot(*zip(p["start"], p["end"]), color=p["color"], linewidth=p["width"], zorder=1)
        drawn.append((item, artists))

    # Measure every artist in pixels and check the face-camera zone.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    zone_x0, zone_y1 = FACECAM_X * DPI, FACECAM_Y * DPI  # display coords: origin bottom-left
    violations = []
    for item, artists in drawn:
        for artist in artists:
            box = artist.get_window_extent(renderer)
            if box.x1 > zone_x0 + 1 and box.y0 < zone_y1 - 1:
                label = item.props.get("text") or item.props.get("label") or item.kind
                violations.append(f"{scene.name}: {item.kind} {str(label)[:30]!r} enters the face-camera zone")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return violations


# ---------------------------------------------------------------------------
# Excalidraw export
# ---------------------------------------------------------------------------
def to_px(x: float, y: float) -> tuple[float, float]:
    return x * DPI, (H - y) * DPI


def font_px(size_pt: float) -> float:
    return round(size_pt * DPI / 72)


def export_excalidraw(scene: Scene, path: Path) -> None:
    rng = random.Random(scene.name)
    elements: list[dict] = []

    def base(kind: str, x: float, y: float, w: float, h: float, step: int, **extra) -> dict:
        element = {
            "id": f"{scene.name}-{len(elements)}", "type": kind, "x": x, "y": y, "width": w, "height": h,
            "angle": 0, "strokeColor": EDGE, "backgroundColor": "transparent", "fillStyle": "solid",
            "strokeWidth": 2, "strokeStyle": "solid", "roughness": 1, "opacity": 100,
            "groupIds": [f"{scene.name}-step{step}"] if scene.steps > 1 else [], "frameId": None,
            "roundness": None, "seed": rng.randint(1, 2**31 - 1), "version": 1,
            "versionNonce": rng.randint(1, 2**31 - 1), "isDeleted": False, "boundElements": None,
            "updated": 1766400000000, "link": None, "locked": False,
        }
        element.update(extra)
        elements.append(element)
        return element

    def text_element(x, y, text, size, color, step, align="center", container=None, angle=0.0):
        lines = text.split("\n")
        fs = font_px(size)
        w = max(len(line) for line in lines) * fs * 0.55 + 4
        h = len(lines) * fs * 1.25
        left = {"left": x, "center": x - w / 2, "right": x - w}[align]
        return base("text", left, y - h / 2, w, h, step, strokeColor=color, text=text, originalText=text,
                    fontSize=fs, fontFamily=2, textAlign=align, verticalAlign="middle",
                    containerId=container, autoResize=True, lineHeight=1.25, angle=angle)

    for item in scene.items:
        p, step = item.props, item.step
        if item.kind == "box":
            x, y = to_px(p["x"] - p["w"] / 2, p["y"] + p["h"] / 2)
            rect = base("rectangle", x, y, p["w"] * DPI, p["h"] * DPI, step, backgroundColor=p["color"],
                        strokeStyle="dashed" if p["dashed"] else "solid", roundness={"type": 3})
            if p["text"]:
                cx, cy = to_px(p["x"], p["y"])
                label = text_element(cx, cy, p["text"], p["size"], INK, step, container=rect["id"])
                rect["boundElements"] = [{"type": "text", "id": label["id"]}]
        elif item.kind == "text":
            cx, cy = to_px(p["x"], p["y"])
            angle = (2 * math.pi - math.radians(p["rotation"])) % (2 * math.pi)
            text_element(cx, cy, p["text"], p["size"], p["color"], step, align=p["ha"], angle=angle)
        elif item.kind == "arrow":
            sx, sy = to_px(*p["start"])
            ex, ey = to_px(*p["end"])
            points = [[0, 0]]
            if p["rad"]:
                mx, my = to_px(*arc_midpoint(p["start"], p["end"], p["rad"]))
                points.append([mx - sx, my - sy])
            points.append([ex - sx, ey - sy])
            xs, ys = [pt[0] for pt in points], [pt[1] for pt in points]
            base("arrow", sx, sy, max(xs) - min(xs), max(ys) - min(ys), step, strokeColor=p["color"],
                 strokeWidth=max(1, round(p["width"])), points=points, lastCommittedPoint=None,
                 startBinding=None, endBinding=None, startArrowhead=None, endArrowhead="arrow",
                 roundness={"type": 2} if p["rad"] else None, elbowed=False)
            if p["label"]:
                text_element(*to_px(*label_position(p)), p["label"], p["label_size"], MUTED, step)
        elif item.kind == "circle":
            x, y = to_px(p["x"] - p["r"], p["y"] + p["r"])
            base("ellipse", x, y, 2 * p["r"] * DPI, 2 * p["r"] * DPI, step, backgroundColor=p["color"])
        elif item.kind == "line":
            sx, sy = to_px(*p["start"])
            ex, ey = to_px(*p["end"])
            base("line", sx, sy, abs(ex - sx), abs(ey - sy), step, strokeColor=p["color"], strokeWidth=1,
                 points=[[0, 0], [ex - sx, ey - sy]], lastCommittedPoint=None, startBinding=None,
                 endBinding=None, startArrowhead=None, endArrowhead=None)

    text_element(W * DPI / 2, 0.06 * H * DPI, scene.title, 30, INK, 1)
    if scene.subtitle:
        text_element(W * DPI / 2, 0.115 * H * DPI, scene.subtitle, 17, MUTED, 1)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "excalidraw", "version": 2, "source": "llm-fundamentals",
                                "elements": elements,
                                "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None},
                                "files": {}}, indent=1))


# ---------------------------------------------------------------------------
# The diagrams
# ---------------------------------------------------------------------------
tokenizer = WordTokenizer.from_texts(read_lines(ROOT / "data" / "capitals.txt"))


def what_is_llm() -> Scene:
    s = Scene("what_is_llm", "What is a Large Language Model?", "GPT-style LLMs predict the next token, one at a time")
    cards = [
        ("Large", BLUE, "Billions of learned\nnumbers (parameters)\n\nOur mini model:\n30,461"),
        ("Language", ORANGE, "Reads and writes text\nas tokens\n\n'New Delhi' = 2 tokens\nin our tokenizer"),
        ("Model", PURPLE, "A math function:\ntext in ->\nnext-token\nprobabilities out"),
    ]
    for i, (word, color, body) in enumerate(cards):
        x = 2.9 + i * 5.1
        s.box(x, 6.85, 4.3, 0.85, word, color, 24, bold=True, step=i + 1)
        s.box(x, 4.85, 4.3, 2.9, body, WHITE, 17, step=i + 1)
    s.box(8.0, 3.0, 12.6, 0.85, "Predict ONE next token  ->  add it to the text  ->  repeat", GREEN, 19, bold=True,
          step=4)
    return s


def parameters_taxi() -> Scene:
    s = Scene("parameters_taxi", "Parameters: the numbers a model learns", "taxi fare = weight x distance + bias")
    s.box(1.9, 6.2, 2.6, 1.3, "Distance\n10 km", GREY, 20, step=1)
    s.box(5.6, 6.2, 2.6, 1.3, "x weight\n2", ORANGE, 22, bold=True, step=2)
    s.text(5.6, 5.15, "charge per km", 15, step=2)
    s.box(9.3, 6.2, 2.6, 1.3, "+ bias\n5", ORANGE, 22, bold=True, step=3)
    s.text(9.3, 5.15, "starting charge", 15, step=3)
    s.box(13.0, 6.2, 2.6, 1.3, "Fare\nAED 25", GREEN, 22, bold=True, step=3)
    s.arrow((3.2, 6.2), (4.3, 6.2), step=2)
    s.arrow((6.9, 6.2), (8.0, 6.2), step=3)
    s.arrow((10.6, 6.2), (11.7, 6.2), step=3)
    s.box(3.0, 3.45, 3.8, 1.2, "Taxi model\n2 parameters", WHITE, 18, step=4)
    s.box(8.0, 3.45, 3.8, 1.2, "Our mini LLM\n30,461 parameters", WHITE, 18, step=4)
    s.box(13.0, 3.45, 3.8, 1.2, "A '7B' LLM\n~7,000,000,000", WHITE, 18, step=4)
    s.text(6.2, 1.75, "Training = finding good values for these numbers", 18, INK, bold=True, step=4)
    return s


def positional_information() -> Scene:
    s = Scene("positional_information", "Word order matters",
              "Same words. Different positions. Different meanings.")
    for row, (words, meaning, y) in enumerate([(["Dog", "bites", "man"], "the dog bites", 6.3),
                                               (["Man", "bites", "dog"], "the man bites", 3.8)]):
        for i, word in enumerate(words):
            x = 2.6 + i * 3.0
            s.box(x, y, 2.4, 1.0, word, BLUE, 24, bold=True, step=row + 1)
            s.box(x, y - 1.0, 1.9, 0.55, f"position {i + 1}", GREY, 14, step=row + 1)
        s.text(11.0, y, f"meaning: {meaning}", 18, INK, ha="left", step=row + 1)
    s.text(6.0, 1.55, "Model input = token embedding + position embedding", 18, INK, bold=True, step=3)
    return s


def attention_it_dog() -> Scene:
    s = Scene("attention_it_dog", "Self-attention: gathering context",
              "ILLUSTRATIVE weights for the word 'it', not measured from a trained model")
    words = "The dog was hungry so it ate food".split()
    xs = [1.3 + i * 1.55 for i in range(len(words))]
    it = words.index("it")
    for i, (x, word) in enumerate(zip(xs, words)):
        future = i > it
        s.box(x, 3.6, 1.4, 0.8, word, GREY if future else (GREEN if word == "it" else BLUE), 18,
              bold=word in ("it", "dog"), step=1)
    weights = {"The": 0.03, "dog": 0.70, "was": 0.03, "hungry": 0.10, "so": 0.04, "it": 0.10}
    for word, wgt in weights.items():
        x = xs[words.index(word)]
        if word != "it":
            s.arrow((xs[it] - 0.1, 4.0), (x, 4.0), rad=0.3, width=1 + 12 * wgt, step=2,
                    color=EDGE if wgt >= 0.5 else "#9aa7bd")
        s.box(x, 2.85, 1.15, 0.6, f"{wgt:.2f}", ORANGE if wgt >= 0.5 else WHITE, 18 if wgt >= 0.5 else 15,
              bold=wgt >= 0.5, step=2)
    s.text(0.35, 2.85, "weight", 14, rotation=90, step=2)
    for word in ("ate", "food"):
        s.box(xs[words.index(word)], 2.85, 1.15, 0.6, "hidden", GREY, 13, step=3)
    s.text(6.0, 1.55, "new vector for 'it' = 70% from 'dog' + a little from the others", 17, INK, bold=True, step=3)
    return s


def llm_workflow() -> Scene:
    s = Scene("llm_workflow", "How a GPT-style LLM answers a question", "every step below is implemented in this project")
    q_ids = tokenizer.encode("What is the capital of India?")
    y1, y2 = 6.5, 3.75
    s.box(1.9, y1, 3.0, 1.3, '"What is the capital\nof India?"', GREY, 15, step=1)
    s.box(5.4, y1, 2.6, 1.3, "Tokenizer", BLUE, 18, step=1)
    s.box(8.85, y1, 3.0, 1.3, f"Token IDs\n{q_ids}", BLUE, 13, step=1)
    s.box(12.5, y1, 3.3, 1.3, "Embeddings\n+ positions", BLUE, 17, step=2)
    s.box(12.5, y2, 3.3, 1.4, "Transformer\nblocks", PURPLE, 18, step=2)
    s.box(8.85, y2, 2.9, 1.3, "Logits: one score\nper vocab token", ORANGE, 14, step=3)
    s.box(5.4, y2, 2.6, 1.3, "Softmax\n-> probabilities", ORANGE, 15, step=3)
    s.box(1.9, y2, 3.0, 1.3, 'Pick next token\n"New"', GREEN, 17, bold=True, step=3)
    s.arrow((3.4, y1), (4.1, y1), step=1)
    s.arrow((6.7, y1), (7.35, y1), step=1)
    s.arrow((10.35, y1), (10.85, y1), step=2)
    s.arrow((12.5, y1 - 0.65), (12.5, y2 + 0.7), step=2)
    s.arrow((10.85, y2), (10.3, y2), step=3)
    s.arrow((7.4, y2), (6.7, y2), step=3)
    s.arrow((4.1, y2), (3.4, y2), step=3)
    s.arrow((1.9, y2 + 0.65), (1.9, y1 - 0.65), step=4)
    s.text(2.1, (y1 + y2) / 2, "add the token,\nrun again", 15, MUTED, ha="left", italic=True, step=4)
    s.text(0.9, 1.95, '"New"  ->  "Delhi"  ->  <eos>   =   "New Delhi"', 19, "#1f7a3a", ha="left", bold=True, step=4)
    return s


def tokenization_embeddings() -> Scene:
    s = Scene("tokenization_embeddings", "Tokenization and embeddings", "text -> tokens -> IDs -> vectors")
    words = ["The", "capital", "of", "India", "is", "New", "Delhi"]
    rng = random.Random(0)
    for i, word in enumerate(words):
        x = 1.5 + i * 1.55
        s.box(x, 6.9, 1.4, 0.8, word, GREY, 16, step=1)
        s.box(x, 5.1, 1.1, 0.8, str(tokenizer.token_to_id[word]), BLUE, 19, bold=True, step=2)
        s.arrow((x, 6.5), (x, 5.5), step=2)
        vector = "\n".join(f"{rng.gauss(0, 1):+.2f}" for _ in range(4)) + "\n..."
        s.box(x, 3.15, 1.35, 1.85, vector, PURPLE, 13, step=3)
        s.arrow((x, 4.7), (x, 4.08), step=3)
    s.text(0.35, 6.9, "tokens", 14, rotation=90, step=1)
    s.text(0.35, 5.1, "IDs", 14, rotation=90, step=2)
    s.text(0.35, 3.15, "vectors", 14, rotation=90, step=3)
    s.text(6.15, 6.0, "look up each token in the vocabulary", 14, italic=True, background=True, step=2)
    s.text(6.15, 4.4, "take that row of the embedding table", 14, italic=True, background=True, step=3)
    s.box(13.9, 5.0, 3.4, 3.2, "Our tokenizer:\n1 word = 1 token\n\nReal LLMs:\nsub-word pieces", WHITE, 16,
          step=4)
    s.text(6.15, 1.6, "Vectors start random. Training puts meaning into them.", 16, INK, step=4)
    return s


def neural_network() -> Scene:
    s = Scene("neural_network", "A tiny neural network (example 05)",
              "Embedding(11, 4) -> Linear(4, 6) + ReLU -> Linear(6, 11)")
    layers = [(2.0, 1, "token ID\n'is'", GREY), (4.7, 4, "embedding\n(4 numbers)", BLUE),
              (7.6, 6, "hidden layer\nReLU(x W + b)", PURPLE), (10.5, 11, "logits\n(11 scores)", ORANGE)]
    centre, positions = 5.1, []
    for x, n, label, _ in layers:
        positions.append([(x, centre + (i - (n - 1) / 2) * min(0.62, 5.0 / n)) for i in range(n)])
        s.text(x, 1.55, label, 16, INK)
    for a, b in zip(positions, positions[1:]):
        for p in a:
            for q in b:
                s.line(p, q)
    for layer, (_, _, _, color) in zip(positions, layers):
        for x, y in layer:
            s.circle(x, y, 0.19, color)
    for x, note in [(3.35, "lookup\n44 numbers"), (6.15, "4x6 weights\n+ 6 biases = 30"),
                    (9.05, "6x11 weights\n+ 11 biases = 77")]:
        s.text(x, 0.6, note, 13)
    s.box(12.9, centre, 1.9, 1.2, "softmax\n-> next\ntoken", GREEN, 15)
    s.arrow((10.85, centre), (11.9, centre))
    return s


def self_attention() -> Scene:
    s = Scene("self_attention", "Scaled dot-product self-attention",
              "Attention(Q, K, V) = softmax(mask(Q K^T / sqrt(d))) V")
    s.box(1.6, 5.2, 2.4, 1.3, "token vectors\nx  (T x d)", GREY, 16, step=1)
    for y, name, desc in [(7.1, "Q = x Wq", "what am I\nlooking for?"), (5.2, "K = x Wk", "what do I\ncontain?"),
                          (3.2, "V = x Wv", "what do I\nshare?")]:
        s.box(4.9, y, 2.3, 1.3, f"{name}\n{desc}", BLUE, 14, step=1)
        s.arrow((2.8, 5.2), (3.75, y), step=1)
    s.box(8.2, 6.15, 2.5, 1.3, "scores =\nQ K^T / sqrt(d)", ORANGE, 15, step=2)
    s.arrow((6.05, 7.1), (6.95, 6.4), step=2)
    s.arrow((6.05, 5.2), (6.95, 5.9), step=2)
    s.box(11.0, 6.15, 2.2, 1.3, "causal mask\nfuture = -inf", RED, 15, step=2)
    s.arrow((9.45, 6.15), (9.9, 6.15), step=2)
    s.box(13.8, 6.15, 2.2, 1.3, "softmax\nrows sum to 1", ORANGE, 15, step=2)
    s.arrow((12.1, 6.15), (12.7, 6.15), step=2)
    s.box(13.8, 3.2, 2.4, 1.2, "weights @ V\n= new vectors", GREEN, 15, bold=True, step=3)
    s.arrow((13.8, 5.5), (13.8, 3.8), "weights\n(T x T)", step=3, label_at=(14.75, 4.65))
    s.arrow((6.05, 3.2), (12.6, 3.2), step=3)
    s.text(9.3, 4.25, "each output = a weighted mix of earlier tokens' values", 15, italic=True, step=3)
    return s


def transformer_architecture() -> Scene:
    s = Scene("transformer_architecture", "Decoder-only Transformer (mini_llm/model.py)",
              "embedding size 32, 4 heads, 2 layers, context 32  (shapes for T tokens)")
    x, w = 5.6, 7.6
    s.box(x, 1.0, w, 0.7, "token IDs   (1, T)", GREY, 16, step=1)
    s.box(x, 2.0, w, 0.7, "token embedding + position embedding   (1, T, 32)", BLUE, 16, step=1)
    s.box(x, 4.5, 8.6, 3.55, "", "#f7f3ff", dashed=True, step=2)
    s.text(9.75, 6.05, "x 2 blocks", 16, "#7a5cc7", ha="right", bold=True, step=2)
    s.box(x, 3.3, 7.0, 0.6, "LayerNorm -> masked multi-head self-attention", PURPLE, 15, step=2)
    s.box(x, 4.1, 2.4, 0.45, "+ residual", GREEN, 14, step=2)
    s.box(x, 4.9, 7.0, 0.6, "LayerNorm -> feed-forward (32 -> 128 -> 32)", PURPLE, 15, step=2)
    s.box(x, 5.7, 2.4, 0.45, "+ residual", GREEN, 14, step=2)
    s.box(x, 6.95, w, 0.65, "final LayerNorm  ->  output projection", GREY, 16, step=3)
    s.box(x, 7.75, w, 0.6, "logits   (1, T, vocab_size)", ORANGE, 16, bold=True, step=3)
    for (a, b), step in zip([(1.35, 1.65), (2.35, 3.0), (3.6, 3.87), (4.33, 4.6), (5.2, 5.47), (5.93, 6.62),
                             (7.28, 7.45)], [1, 2, 2, 2, 2, 3, 3]):
        s.arrow((x, a), (x, b), step=step)
    for y, note, step in [(2.0, "adds token order", 1), (3.3, "tokens gather info from earlier tokens", 2),
                          (4.1, "add the input back", 2), (4.9, "each token processed on its own", 2),
                          (6.95, "one score per vocab token", 3), (7.75, "last position = next-token scores", 3)]:
        s.text(10.0, y, note, 15, ha="left", step=step)
    return s


def training_loop() -> Scene:
    s = Scene("training_loop", "The training loop", "repeated hundreds of times (example 12)")
    top = [(2.6, "1. optimizer.zero_grad()\nclear old gradients", GREY),
           (7.0, "2. logits = model(inputs)\nforward pass", BLUE),
           (11.4, "3. loss = cross_entropy(\nlogits, targets)", ORANGE)]
    bottom = [(11.4, "4. loss.backward()\ncompute gradients", PURPLE),
              (7.0, "5. optimizer.step()\nupdate parameters", GREEN)]
    for i, (x, text, color) in enumerate(top):
        s.box(x, 6.3, 3.9, 1.3, text, color, 16, step=i + 1)
    for i, (x, text, color) in enumerate(bottom):
        s.box(x, 3.6, 3.9, 1.3, text, color, 16, step=i + 4)
    s.arrow((4.55, 6.3), (5.05, 6.3), step=2)
    s.arrow((8.95, 6.3), (9.45, 6.3), step=3)
    s.arrow((11.4, 5.65), (11.4, 4.25), step=4)
    s.arrow((9.45, 3.6), (8.95, 3.6), step=5)
    s.arrow((5.05, 3.6), (2.6, 5.65), "repeat", rad=-0.25, step=5)
    s.text(6.0, 1.7, "Each loop: the loss goes down a little as the parameters improve", 17, INK, bold=True, step=5)
    return s


def training_vs_inference() -> Scene:
    s = Scene("training_vs_inference", "Training vs inference", "inference runs the same maths, but does not learn")
    rows = [("Training", ORANGE, 6.3, ["Training\ndata", "Predict +\ncalculate loss", "Update\nparameters",
                                        "Save trained\nmodel"], "loss.backward()   optimizer.step()", 1),
            ("Inference", GREEN, 3.6, ["User\nquestion", "Load trained\nmodel", "Calculate\npredictions",
                                        "Generate\nanswer"], "model.eval()   torch.no_grad()", 2)]
    for label, color, y, steps, code, step in rows:
        s.box(1.35, y, 2.1, 1.2, label, color, 19, bold=True, step=step)
        for i, text in enumerate(steps):
            x = 4.2 + i * 2.9
            s.box(x, y, 2.5, 1.2, text, WHITE, 16, step=step)
            if i > 0:
                s.arrow((x - 1.65, y), (x - 1.25, y), step=step)
        s.text(8.55, y - 0.95, code, 14, MUTED, mono=True, step=step)
    s.arrow((12.9, 5.7), (7.1, 4.2), "checkpoint file", step=2, label_at=(9.5, 5.3))
    s.text(6.0, 1.55, "Standard inference does NOT update the parameters", 18, INK, bold=True, step=3)
    return s


def autoregressive_generation() -> Scene:
    s = Scene("autoregressive_generation", "Autoregressive generation",
              "the model predicts ONE token, we add it, and ask again (example 14)")
    rows = [("The capital of India is", "New", GREEN), ("The capital of India is New", "Delhi", GREEN),
            ("The capital of India is New Delhi", "<eos>  -> stop", RED)]
    for i, (context, token, color) in enumerate(rows):
        y = 7.0 - i * 2.0
        s.text(0.4, y, f"Step {i + 1}", 19, INK, ha="left", bold=True, step=i + 1)
        s.box(5.6, y, 7.2, 0.9, context, BLUE, 18, step=i + 1)
        s.box(10.6, y, 1.9, 0.9, "model", PURPLE, 17, step=i + 1)
        s.box(13.9, y, 3.0, 0.9, token, color, 19, bold=True, step=i + 1)
        s.arrow((9.2, y), (9.65, y), step=i + 1)
        s.arrow((11.55, y), (12.4, y), step=i + 1)
        if i < 2:
            s.arrow((13.9, y - 0.45), (8.6, y - 1.55), "add", rad=-0.1, step=i + 2, label_size=14)
    return s


SCENES = [what_is_llm, parameters_taxi, positional_information, attention_it_dog, llm_workflow,
          tokenization_embeddings, neural_network, self_attention, transformer_architecture, training_loop,
          training_vs_inference, autoregressive_generation]


def make_video_frames() -> list[Path]:
    """Place each chart made by the examples on a 1920x1080 white frame, scaled as large as
    possible while leaving the bottom-right face-camera corner empty. Output: diagrams/video/."""
    import matplotlib.image as mpimg

    frames = []
    charts = sorted(p for p in OUT.glob("*.png") if p.name[:2].isdigit() or p.name.startswith("mini_llm"))
    for chart in charts:
        image = mpimg.imread(chart)
        ih, iw = image.shape[:2]
        fw, fh = W * DPI, H * DPI
        cam_w, cam_h = (W - FACECAM_X) * DPI, FACECAM_Y * DPI
        margin = 20
        # Option A: use the full width above the camera strip. Option B: use the full height left of it.
        scale_a = min((fw - 2 * margin) / iw, (fh - cam_h - 2 * margin) / ih)
        scale_b = min((fw - cam_w - 2 * margin) / iw, (fh - 2 * margin) / ih)
        scale = max(scale_a, scale_b)
        w_px, h_px = iw * scale, ih * scale
        if scale_a >= scale_b:  # top area, horizontally centred
            left, bottom = (fw - w_px) / 2, fh - margin - h_px
        else:  # left area, vertically centred
            left, bottom = margin + (fw - cam_w - 2 * margin - w_px) / 2, (fh - h_px) / 2
        fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor="white")
        ax = fig.add_axes([left / fw, bottom / fh, w_px / fw, h_px / fh])
        ax.imshow(image, interpolation="antialiased")
        ax.axis("off")
        out = OUT / "video" / chart.name
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out, facecolor="white")
        plt.close(fig)
        frames.append(out)
    return frames


def main() -> int:
    violations: list[str] = []
    for make in SCENES:
        scene = make()
        violations += render(scene, scene.steps, OUT / f"{scene.name}.png")
        if scene.steps > 1:
            for k in range(1, scene.steps + 1):
                render(scene, k, BUILDS / f"{scene.name}_step{k}.png")
        export_excalidraw(scene, EXCALIDRAW / f"{scene.name}.excalidraw")
        print(f"saved {scene.name}: png, {scene.steps} build step(s), excalidraw")
    frames = make_video_frames()
    print(f"saved {len(frames)} chart video frame(s) in diagrams/video/ (run the examples first to refresh charts)")
    if violations:
        print("\nFACE-CAMERA ZONE VIOLATIONS:")
        print("\n".join(f"  {v}" for v in violations))
        return 1
    print("\nFace-camera zone (bottom-right 480x288 px) is empty in every diagram.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
