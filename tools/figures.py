"""Draw the README's pictures into docs/images from the results of both training runs.

Needs a release build, data/ and results/{sgd,adam}.{csv,gfw}. Run from the repository root.
"""

import pathlib
import re
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")  # no display needed

import matplotlib.pyplot as plt
import numpy as np

import plot

OUT = pathlib.Path("docs/images")
SIDE = 28


def inspect(weights):
    """What the C++ tool reports, so that the pictures show the engine's own results."""
    text = subprocess.run(
        ["build/release/inspect", weights], check=True, capture_output=True, text=True
    ).stdout
    rows = re.findall(r"^ +\d((?: +(?:\d+|\.)){10}) +[\d.]+%$", text, re.MULTILINE)
    counts = np.array([[0 if n == "." else int(n) for n in row.split()] for row in rows])
    assert counts.shape == (10, 10)
    mistakes = re.findall(r"test image (\d+): labelled (\d), predicted (\d) with ([\d.]+)%", text)
    return counts, mistakes


def confusion(counts):
    wrong = counts.astype(float)
    np.fill_diagonal(wrong, np.nan)  # the thousands of correct answers would hide the mistakes
    colours = plt.get_cmap("Blues").with_extremes(bad="#eeeeee")
    fig, axis = plt.subplots(figsize=(6.4, 6), layout="constrained")
    axis.imshow(wrong, cmap=colours, vmin=0)
    for (truth, predicted), count in np.ndenumerate(counts):
        if count:
            dark = truth != predicted and count > 0.6 * np.nanmax(wrong)
            axis.text(predicted, truth, count, ha="center", va="center", fontsize=9,
                      color="white" if dark else plot.INK)
    axis.set_title("Test images by true and predicted digit", loc="left", color=plot.INK)
    axis.set_xlabel("Predicted", color=plot.MUTED)
    axis.set_ylabel("True", color=plot.MUTED)
    axis.set_xticks(range(10))
    axis.set_yticks(range(10))
    axis.tick_params(colors=plot.MUTED, length=0)
    axis.spines[:].set_visible(False)
    fig.savefig(OUT / "confusion.png", dpi=130, facecolor="white")


def gallery(mistakes):
    pixels = np.fromfile("data/t10k-images-idx3-ubyte", np.uint8, offset=16)
    images = pixels.reshape(-1, SIDE, SIDE)
    fig, axes = plt.subplots(2, 5, figsize=(9, 4.4), layout="constrained")
    for axis, (index, truth, predicted, _) in zip(axes.flat, mistakes, strict=True):
        axis.imshow(images[int(index)], cmap="gray_r")
        axis.set_title(f"labelled {truth}, read as {predicted}", fontsize=10, color=plot.INK)
        axis.axis("off")
    fig.savefig(OUT / "mistakes.png", dpi=130, facecolor="white")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plot.main()
    shutil.copy("results/curves.png", OUT)
    counts, mistakes = inspect("results/sgd.gfw")
    confusion(counts)
    gallery(mistakes)
    # Enlarged without smoothing, so that single weights stay visible.
    tiles = plt.imread("results/sgd.pgm")
    plt.imsave(OUT / "first_layer.png", np.kron(tiles, np.ones((2, 2))), cmap="gray", vmin=0,
               vmax=255)
    print(f"wrote 4 pictures to {OUT}")


if __name__ == "__main__":
    main()
