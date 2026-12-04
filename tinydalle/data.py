"""Stage 1 — Toy multimodal dataset.

Each example is a tiny RGB image containing one shape, plus a caption that
describes it. Five attributes vary independently:

    size     : small | large
    color    : red | green | blue | yellow | magenta | cyan
    shape    : circle | square | triangle | cross
    vpos     : top | bottom
    hpos     : left | right

That is 2*6*4*2*2 = 192 attribute combinations. A fixed subset of combinations
is *held out* of training entirely, so evaluation can tell memorisation apart
from compositional generalisation ("blue triangle" seen, "blue" seen,
"triangle" seen, but never "large blue triangle bottom left").

Captions come from several templates with different word orders, so the
model has to read the text rather than rely on fixed token slots.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

SIZES = ["small", "large"]
COLORS = ["red", "green", "blue", "yellow", "magenta", "cyan"]
SHAPES = ["circle", "square", "triangle", "cross"]
VPOS = ["top", "bottom"]
HPOS = ["left", "right"]
ATTRS = {"size": SIZES, "color": COLORS, "shape": SHAPES, "vpos": VPOS, "hpos": HPOS}

RGB = {
    "red": (0.95, 0.15, 0.15),
    "green": (0.15, 0.85, 0.20),
    "blue": (0.20, 0.35, 1.00),
    "yellow": (1.00, 0.90, 0.10),
    "magenta": (0.95, 0.20, 0.90),
    "cyan": (0.10, 0.90, 0.95),
}

TEMPLATES = [
    "a {size} {color} {shape} at {vpos} {hpos}",
    "{vpos} {hpos} : {size} {color} {shape}",
    "{size} {shape} colored {color} in the {vpos} {hpos}",
]


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #
class Tokenizer:
    """Word-level tokenizer with two special tokens.

    <pad>  : right-padding to a fixed caption length
    <null> : the "empty prompt" used for classifier-free guidance. An
             unconditional caption is max_len copies of <null>.
    """

    PAD, NULL = "<pad>", "<null>"

    def __init__(self, max_len: int = 8):
        words = set()
        for t in TEMPLATES:
            words.update(w for w in t.split() if not w.startswith("{"))
        for values in ATTRS.values():
            words.update(values)
        self.itos = [self.PAD, self.NULL] + sorted(words)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.max_len = max_len
        self.pad_id, self.null_id = 0, 1

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> np.ndarray:
        ids = [self.stoi[w] for w in text.lower().split()]
        if len(ids) > self.max_len:
            raise ValueError(f"caption longer than {self.max_len} tokens: {text!r}")
        return np.array(ids + [self.pad_id] * (self.max_len - len(ids)), np.int32)

    def encode_batch(self, texts) -> np.ndarray:
        return np.stack([self.encode(t) for t in texts])

    def null(self, n: int) -> np.ndarray:
        return np.full((n, self.max_len), self.null_id, np.int32)

    def decode(self, ids) -> str:
        return " ".join(self.itos[i] for i in ids if i != self.pad_id)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render(attrs: dict, size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw one shape on a black canvas. Returns float32 (size, size, 3) in [0,1].

    Position and radius are jittered so each combination yields many
    different images, which lets us measure sample diversity.
    """
    q = size / 4  # centre of a quadrant
    cx = q * (1 if attrs["hpos"] == "left" else 3) + rng.uniform(-0.12, 0.12) * size
    cy = q * (1 if attrs["vpos"] == "top" else 3) + rng.uniform(-0.12, 0.12) * size
    r = size * (0.13 if attrs["size"] == "small" else 0.21) * rng.uniform(0.9, 1.1)

    ys, xs = np.mgrid[0:size, 0:size] + 0.5
    dx, dy = xs - cx, ys - cy
    shape = attrs["shape"]
    if shape == "circle":
        m = dx**2 + dy**2 <= r**2
    elif shape == "square":
        m = (np.abs(dx) <= 0.85 * r) & (np.abs(dy) <= 0.85 * r)
    elif shape == "triangle":
        top, bot = -r, 0.85 * r
        half_w = r * (dy - top) / (bot - top)
        m = (dy >= top) & (dy <= bot) & (np.abs(dx) <= half_w)
    elif shape == "cross":
        t = 0.32 * r
        m = ((np.abs(dx) <= t) & (np.abs(dy) <= r)) | ((np.abs(dy) <= t) & (np.abs(dx) <= r))
    else:
        raise ValueError(shape)

    color = np.array(RGB[attrs["color"]]) * rng.uniform(0.85, 1.0)
    img = np.zeros((size, size, 3), np.float32)
    img[m] = color
    return img


def all_combos():
    return [dict(zip(ATTRS, vals)) for vals in itertools.product(*ATTRS.values())]


def combo_key(a: dict) -> tuple:
    return tuple(a[k] for k in ATTRS)


def caption(a: dict, rng: np.random.Generator) -> str:
    return TEMPLATES[rng.integers(len(TEMPLATES))].format(**a)


def canonical_caption(a: dict) -> str:
    return TEMPLATES[0].format(**a)


def split_combos(n_heldout: int, seed: int = 0):
    """Hold out combinations while guaranteeing every *pairwise* attribute
    value pair (e.g. 'blue'+'triangle') still appears in training. That makes
    the held-out test a clean test of composing seen parts."""
    rng = np.random.default_rng(seed)
    combos = all_combos()
    order = rng.permutation(len(combos))
    heldout, train = [], list(combos)
    keys = list(ATTRS)

    def pairs(c):
        return {(k1, c[k1], k2, c[k2]) for i, k1 in enumerate(keys) for k2 in keys[i + 1:]}

    for idx in order:
        if len(heldout) == n_heldout:
            break
        cand = combos[idx]
        rest = [c for c in train if c is not cand]
        covered = set().union(*(pairs(c) for c in rest))
        if pairs(cand) <= covered:
            train = rest
            heldout.append(cand)
    return train, heldout


@dataclass
class Split:
    images: np.ndarray            # (N, S, S, 3) float32 in [0, 1]
    tokens: np.ndarray            # (N, max_len) int32 caption ids
    labels: dict                  # attr -> (N,) int32
    captions: list


def make_split(combos, n: int, img_size: int, tok: Tokenizer, seed: int) -> Split:
    rng = np.random.default_rng(seed)
    picks = rng.integers(len(combos), size=n)
    images, caps = [], []
    labels = {k: np.zeros(n, np.int32) for k in ATTRS}
    for i, ci in enumerate(picks):
        a = combos[ci]
        images.append(render(a, img_size, rng))
        caps.append(caption(a, rng))
        for k in ATTRS:
            labels[k][i] = ATTRS[k].index(a[k])
    return Split(np.stack(images), tok.encode_batch(caps), labels, caps)
