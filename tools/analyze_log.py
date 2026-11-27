"""
Parse and plot a training log written by train_vae.py, train_img_enc.py or
train_denoiser.py.

Recognised log lines:
    Epoch 1/250 Batch 3/650 - Loss: 0.123456 (Diff: 0.1, KL: 0.02, VB: 0.003)
    Epoch 1 Train Loss: 0.123456
    Epoch 1 Val Loss: 0.123456 (Diff: 0.1000, KL: 0.0200, VB: 0.0030)
    Epoch 4 Metrics: GED=0.43, MaxDice=0.69, CI=0.68, ...

Loss components in parentheses are optional and parsed generically, so the
same parser works for every training stage.

Usage:
    python tools/analyze_log.py training_logs/denoiser/train.log --out progress.png
"""

import argparse
import re
from collections import defaultdict
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

_NUM = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
BATCH_RE = re.compile(rf"Epoch (\d+)/\d+ Batch (\d+)/\d+ - Loss: {_NUM}(?: \((.*)\))?")
TRAIN_RE = re.compile(rf"Epoch (\d+) Train Loss: {_NUM}")
VAL_RE = re.compile(rf"Epoch (\d+) Val Loss: {_NUM}(?: \((.*)\))?")
METRICS_RE = re.compile(r"Epoch (\d+) Metrics: (.*)")
PAIR_RE = re.compile(rf"(\w+)\s*[:=]\s*{_NUM}")


def _pairs(text) -> Dict[str, float]:
    return {k: float(v) for k, v in PAIR_RE.findall(text or "")}


def parse_train_log(log_path: str) -> Dict:
    """Return per-epoch train/val losses, loss components and metrics."""
    train_loss, val_loss = {}, {}
    val_components, metrics = {}, {}
    batch_components = defaultdict(lambda: defaultdict(list))
    batch_loss = []  # (epoch, loss)

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            if m := BATCH_RE.search(line):
                epoch = int(m.group(1))
                batch_loss.append((epoch, float(m.group(3))))
                for k, v in _pairs(m.group(4)).items():
                    batch_components[epoch][k].append(v)
            elif m := TRAIN_RE.search(line):
                train_loss[int(m.group(1))] = float(m.group(2))
            elif m := VAL_RE.search(line):
                epoch = int(m.group(1))
                val_loss[epoch] = float(m.group(2))
                val_components[epoch] = _pairs(m.group(3))
            elif m := METRICS_RE.search(line):
                metrics[int(m.group(1))] = _pairs(m.group(2))

    train_components = {
        e: {k: float(np.mean(v)) for k, v in comps.items()}
        for e, comps in batch_components.items()
    }
    return {
        "train_loss": train_loss,
        "train_components": train_components,
        "val_loss": val_loss,
        "val_components": val_components,
        "metrics": metrics,
        "batch_loss": batch_loss,
    }


def _plot_series(ax, series: Dict[int, float], **kwargs):
    epochs = sorted(series)
    ax.plot(epochs, [series[e] for e in epochs], **kwargs)


def plot_training_progress(data: Dict, save_path: str = None, show: bool = True):
    """Plot total loss, loss components and (if logged) evaluation metrics."""
    comp_names = sorted(
        {k for c in data["train_components"].values() for k in c}
        | {k for c in data["val_components"].values() for k in c}
    )
    n_rows = 1 + bool(comp_names) + bool(data["metrics"])
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 4.5 * n_rows), squeeze=False)
    axes = axes[:, 0]

    ax = axes[0]
    _plot_series(ax, data["train_loss"], marker="o", label="Train")
    _plot_series(ax, data["val_loss"], marker="s", label="Val")
    ax.set(title="Total loss", xlabel="Epoch", ylabel="Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    row = 1
    if comp_names:
        ax = axes[row]
        row += 1
        for i, name in enumerate(comp_names):
            color = f"C{i}"
            train = {e: c[name] for e, c in data["train_components"].items() if name in c}
            val = {e: c[name] for e, c in data["val_components"].items() if name in c}
            if train:
                _plot_series(ax, train, color=color, label=f"Train {name}")
            if val:
                _plot_series(ax, val, color=color, linestyle="--", label=f"Val {name}")
        ax.set(title="Loss components", xlabel="Epoch", ylabel="Value", yscale="log")
        ax.legend(ncol=2, fontsize=9)
        ax.grid(alpha=0.3)

    if data["metrics"]:
        ax = axes[row]
        names = sorted({k for m in data["metrics"].values() for k in m})
        for name in names:
            _plot_series(ax, {e: m[name] for e, m in data["metrics"].items() if name in m},
                         marker="o", label=name)
        ax.set(title="Validation metrics", xlabel="Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot a LDASeg training log.")
    parser.add_argument("log", help="Path to train.log")
    parser.add_argument("--out", default=None, help="Where to save the figure (PNG)")
    parser.add_argument("--no-show", action="store_true", help="Do not open a window")
    args = parser.parse_args()

    data = parse_train_log(args.log)
    print(f"Train epochs: {len(data['train_loss'])}, val epochs: {len(data['val_loss'])}, "
          f"batches: {len(data['batch_loss'])}")
    if data["val_loss"]:
        best = min(data["val_loss"], key=data["val_loss"].get)
        print(f"Best val loss {data['val_loss'][best]:.6f} at epoch {best}")
    plot_training_progress(data, save_path=args.out, show=not args.no_show)


if __name__ == "__main__":
    main()
