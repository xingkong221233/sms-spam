import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.common import RESULTS_DIR

BLUE = "#dbeafe"
GREEN = "#dcfce7"
ORANGE = "#fed7aa"
EDGE = "#334155"


def add_box(ax, x, y, w, h, label, color=BLUE, fontsize=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec=EDGE, lw=1.0))
    ax.text(x + w / 2.0, y + h / 2.0, label, ha="center", va="center", fontsize=fontsize)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.1))


def new_canvas(w=12, h=3.4):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def cnn_diagram(path):
    fig, ax = new_canvas()
    cy, bh, bw = 1.45, 0.9, 1.35
    add_box(ax, 0.15, cy - bh / 2, bw, bh, "Input\ntokens (len=64)")
    add_box(ax, 1.85, cy - bh / 2, bw + 0.15, bh, "Embedding\n6972 x 100", GREEN)
    conv_x, conv_w, conv_h = 4.0, 2.0, 0.5
    labels = ["Conv1d k=3, 100ch\nReLU + GlobalMaxPool",
              "Conv1d k=4, 100ch\nReLU + GlobalMaxPool",
              "Conv1d k=5, 100ch\nReLU + GlobalMaxPool"]
    ys = [2.45, 1.45, 0.45]
    for y, lab in zip(ys, labels):
        add_box(ax, conv_x, y - conv_h / 2, conv_w, conv_h, lab, ORANGE)
        arrow(ax, 3.35, cy, conv_x, y)
    cat_x = 6.5
    add_box(ax, cat_x, cy - bh / 2, 1.15, bh, "Concat\n300", GREEN)
    for y in ys:
        arrow(ax, conv_x + conv_w, y, cat_x, cy)
    add_box(ax, 8.0, cy - bh / 2, 1.05, bh, "Dropout\np=0.5")
    arrow(ax, cat_x + 1.15, cy, 8.0, cy)
    add_box(ax, 9.4, cy - bh / 2, 1.0, bh, "FC\n300 -> 2")
    arrow(ax, 9.05, cy, 9.4, cy)
    add_box(ax, 10.75, cy - bh / 2, 1.1, bh, "Softmax\nham / spam", GREEN)
    arrow(ax, 10.4, cy, 10.75, cy)
    ax.set_title("TextCNN architecture", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def lstm_diagram(path):
    fig, ax = new_canvas()
    cy, bh, bw, gap = 1.45, 0.9, 1.18, 0.32
    items = [
        ("Input\ntokens (len=64)", BLUE),
        ("Embedding\n6972 x 100", GREEN),
        ("Dropout\np=0.5", BLUE),
        ("BiLSTM\nhidden=128 x2", ORANGE),
        ("Concat\nmax+mean\n512", GREEN),
        ("Dropout\np=0.5", BLUE),
        ("FC\n512 -> 2", BLUE),
        ("Softmax\nham / spam", GREEN),
    ]
    x = 0.15
    centers = []
    for label, color in items:
        add_box(ax, x, cy - bh / 2, bw, bh, label, color, fontsize=7.8)
        centers.append((x, x + bw))
        x += bw + gap
    for (x1e, _), (x2s, _) in zip(centers[:-1], centers[1:]):
        arrow(ax, x1e, cy, x2s, cy)
    ax.set_title("BiLSTM classifier architecture", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    cnn_diagram(os.path.join(RESULTS_DIR, "fig_model_cnn.png"))
    lstm_diagram(os.path.join(RESULTS_DIR, "fig_model_lstm.png"))
    print("saved: results/fig_model_cnn.png, results/fig_model_lstm.png")


if __name__ == "__main__":
    main()