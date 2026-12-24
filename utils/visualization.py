"""Plotting helpers for training and evaluation output."""

import matplotlib.pyplot as plt


def save_training_curves(history, destination):
    metrics = [key for key in ("loss", "accuracy", "mae") if key in history]
    if not metrics:
        return
    figure, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    if len(metrics) == 1:
        axes = [axes]
    for axis, metric in zip(axes, metrics):
        axis.plot(history[metric], label=f"train {metric}")
        validation = f"val_{metric}"
        if validation in history:
            axis.plot(history[validation], label=f"validation {metric}")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(metric)
        axis.legend()
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
