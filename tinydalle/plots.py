"""Figures for the pipeline (matplotlib, headless)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
C1, C2, C3 = "#2f6fdb", "#d1495b", "#3a9d5d"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.5, alpha=0.7)


def tile(imgs, pad=1, value=0.35):
    """(n, S, S, 3) -> one row image with thin gray separators."""
    n, S = imgs.shape[0], imgs.shape[1]
    out = np.full((S, n * (S + pad) - pad, 3), value, np.float32)
    for i, im in enumerate(imgs):
        out[:, i * (S + pad): i * (S + pad) + S] = im
    return out


def dataset_grid(images, captions, path):
    fig, axes = plt.subplots(4, 4, figsize=(9, 9.6))
    for ax, im, cap in zip(axes.ravel(), images, captions):
        ax.imshow(im, interpolation="nearest")
        ax.set_title(cap, fontsize=7.5, color=INK)
        ax.axis("off")
    fig.suptitle("Toy multimodal dataset: one shape, five attributes, three caption templates",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def recon_grid(orig, rec, path):
    fig, axes = plt.subplots(2, 1, figsize=(12, 2.6))
    for ax, x, t in zip(axes, (orig, rec), ("original", "VQ-VAE reconstruction (36 tokens)")):
        ax.imshow(tile(x), interpolation="nearest")
        ax.set_ylabel(t, fontsize=8, color=INK, rotation=0, ha="right", va="center")
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def codebook_usage(usage, path):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    u = np.sort(usage)[::-1]
    ax.bar(np.arange(len(u)), u, width=1.0, color=C1)
    ax.set_yscale("log")
    ax.set_xlabel("code rank", fontsize=8, color=MUTED)
    ax.set_ylabel("fraction of tokens", fontsize=8, color=MUTED)
    ax.set_title(f"Codebook usage on training images ({(usage > 0).sum()}/{len(usage)} codes used; "
                 f"rank 0 is the black background)", fontsize=9, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def training_curves(vq_hist, tf_hist, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
    a.plot([h["step"] for h in vq_hist], [h["rec"] for h in vq_hist], color=C1, lw=1.5)
    a.set_yscale("log")
    a.set_title("VQ-VAE reconstruction MSE", fontsize=9, color=INK, loc="left")
    a.set_xlabel("step", fontsize=8, color=MUTED)
    ev = [h for h in tf_hist if "val_nll" in h]
    b.plot([h["step"] for h in tf_hist], [h["loss"] for h in tf_hist], color=C1, lw=1, alpha=0.6,
           label="train (15% captions dropped)")
    b.plot([h["step"] for h in ev], [h["val_nll"] for h in ev], "o-", color=C2, lw=1.5, ms=4,
           label="val, with caption")
    b.set_title("Transformer next-token loss (nats / image token)", fontsize=9, color=INK, loc="left")
    b.set_xlabel("step", fontsize=8, color=MUTED)
    b.legend(fontsize=8, frameon=False)
    for ax in (a, b):
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def guidance_grid(cells, prompts, scales, n_seen, path, title=None, w0_is_uncond=True):
    """cells: (n_prompts, n_scales, n_samples, S, S, 3)."""
    n_p, n_s = cells.shape[:2]
    fig, axes = plt.subplots(n_p, n_s, figsize=(2.3 * n_s + 2.4, 0.85 * n_p + 0.8), squeeze=False)
    for i in range(n_p):
        for j in range(n_s):
            ax = axes[i, j]
            ax.imshow(tile(cells[i, j]), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f"w = {scales[j]:g}" + (" (uncond)" if scales[j] == 0 and w0_is_uncond else ""),
                             fontsize=9, color=INK)
            if j == 0:
                tag = "seen" if i < n_seen else "HELD-OUT"
                ax.set_ylabel(f"{prompts[i]}\n[{tag}]", fontsize=7.5, rotation=0, ha="right",
                              va="center", color=INK if i < n_seen else C2)
    fig.suptitle(title or "Classifier-free guidance: 4 samples per prompt per guidance scale",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def guidance_metrics(sweep, fd_floor, real_div, path):
    """Solid lines: guidance inside the conditional nucleus. Dashed: plain CFG."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    a, b, c = axes
    styles = {"cond_nucleus": ("-", 1.0, "nucleus"), "plain": ("--", 0.55, "plain")}
    for variant, (ls, alpha, tag) in styles.items():
        rows = [r for r in sweep if r["variant"] == variant]
        if not rows:
            continue
        w = [r["guidance"] for r in rows]
        kw = dict(ls=ls, alpha=alpha, marker="o", ms=4)
        a.plot(w, [r["seen"]["all_correct"] for r in rows], color=C1, label=f"seen, {tag}", **kw)
        a.plot(w, [r["heldout"]["all_correct"] for r in rows], color=C2, label=f"held-out, {tag}", **kw)
        b.plot(w, [r["frechet_distance_seen"] for r in rows], color=C1, label=tag, **kw)
        c.plot(w, [r["diversity_heldout"] for r in rows], color=C3, label=tag, **kw)
    a.set_ylim(0, 1.02)
    a.set_title("Prompt fidelity (all 5 attributes correct)", fontsize=9, color=INK, loc="left")
    b.set_yscale("log")
    b.axhline(fd_floor, color=MUTED, ls=":", lw=1)
    b.text(0, fd_floor, " VQ floor", fontsize=7, color=MUTED, va="bottom")
    b.set_title("Fréchet distance to real (log; lower = more realistic)", fontsize=9, color=INK, loc="left")
    c.axhline(real_div, color=MUTED, ls=":", lw=1)
    c.text(0, real_div, " real data", fontsize=7, color=MUTED, va="bottom")
    c.set_title("Within-prompt diversity (RMS pixel dist.)", fontsize=9, color=INK, loc="left")
    for ax in axes:
        ax.legend(fontsize=7, frameon=False)
        ax.set_xlabel("guidance scale w", fontsize=8, color=MUTED)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
