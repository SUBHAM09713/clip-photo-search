from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = ["#2f6fdd", "#2e9e6e", "#e0832f"]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)


def recall_bars(out, path):
    names = list(out["models"])
    ks = ["R@1", "R@5", "R@10"]
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.9 * len(names)))
    h = 0.8 / len(ks)
    for j, k in enumerate(ks):
        v = [out["models"][n]["text→image"][k] for n in names]
        y = np.arange(len(names)) + (j - 1) * h
        ax.barh(y, v, h, color=C[j], label=k)
        for yy, vv in zip(y, v):
            ax.text(vv + 0.5, yy, f"{vv:.1f}", va="center", fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlim(0, 105); ax.set_xlabel("text → image recall on Flickr30k 1K test (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3); _style(ax)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def compression(out, path):
    c = out["compression"]
    names = list(c)
    fig, ax = plt.subplots(figsize=(8, 0.5 + 0.42 * len(names)))
    v = [c[n]["R@1"] for n in names]
    ax.barh(range(len(names)), v, color=C[0])
    for i, n in enumerate(names):
        ax.text(v[i] + 0.4, i, f"{v[i]:.1f}%  ({c[n]['bytes_per_image']} bytes/image)", va="center", fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlim(0, max(v) * 1.45); ax.set_xlabel(f"text → image R@1 (%), {out['best']}"); _style(ax)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def probes(out, path):
    models = list(out["probes"])
    tests = list(next(iter(out["probes"].values())))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    h = 0.8 / len(models)
    for j, m in enumerate(models):
        v = [out["probes"][m][t]["prefers_real_caption_%"] for t in tests]
        y = np.arange(len(tests)) + (j - (len(models) - 1) / 2) * h
        ax.barh(y, v, h, color=C[j % 3], label=m)
        for yy, vv in zip(y, v):
            ax.text(vv + 0.5, yy, f"{vv:.0f}", va="center", fontsize=8)
        b = [out["probes"][m][t].get("blind_control_%") for t in tests]
        for yy, bb in zip(y, b):
            if bb is not None:
                ax.plot([bb, bb], [yy - h / 2, yy + h / 2], color="black", lw=2,
                        label="same test against the average photo (blind)" if (j == 0 and yy == y[0]) else None)
    ax.axvline(50, color="0.4", lw=1, ls="--"); ax.text(50.5, -0.55, "coin flip", fontsize=7, color="0.4")
    ax.set_yticks(range(len(tests))); ax.set_yticklabels(tests); ax.invert_yaxis()
    ax.set_xlim(0, 105); ax.set_xlabel("image closer to the real caption than to the altered one (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2); _style(ax)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def failures(out, paths, path):
    from PIL import Image
    by_name = {p.name: p for p in paths}
    rows = out["failures"][:3]
    fig, axes = plt.subplots(len(rows), 2, figsize=(7, 3.0 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, f in enumerate(rows):
        for c, (key, title) in enumerate([("true_image", f"described image (ranked #{f['rank']})"),
                                          ("top1_image", "model's top result")]):
            ax = axes[r, c]
            ax.imshow(Image.open(by_name[f[key]]).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(title, fontsize=8)
        axes[r, 0].set_ylabel("\n".join(textwrap.wrap(f'"{f["caption"]}"', 28)), fontsize=8, rotation=0,
                              ha="right", va="center", labelpad=10)
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def make_all(out, paths, outdir: Path):
    outdir.mkdir(exist_ok=True)
    recall_bars(out, outdir / "recall.png")
    compression(out, outdir / "compression.png")
    probes(out, outdir / "word_order.png")
    failures(out, paths, outdir / "failures.png")
