"""Compare the optimisers from results/sgd.csv and results/adam.csv.

Prints a table and writes results/curves.png. Run from the repository root.
"""

import matplotlib

matplotlib.use("Agg")  # no display needed

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter

# Blue and orange stay distinguishable under the common forms of colour blindness.
RUNS = {"sgd": ("SGD + momentum", "#257de0"), "adam": ("Adam", "#f47230")}
INK = "#191919"
MUTED = "#666666"


def main():
    runs = {name: pl.read_csv(f"results/{name}.csv") for name in RUNS}

    columns = ["epoch", "train_loss", "test_loss", "test_accuracy"]
    table = runs["sgd"].select(columns).join(
        runs["adam"].select(columns), on="epoch", how="full", coalesce=True, suffix="_adam"
    )
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=140,
        float_precision=4,
        tbl_hide_dataframe_shape=True,
    ):
        print(table.sort("epoch"))

    fig, (loss, accuracy) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for name, frame in runs.items():
        label, colour = RUNS[name]
        epoch = frame["epoch"]
        loss.plot(epoch, frame["test_loss"], color=colour, linewidth=2)
        loss.plot(epoch, frame["train_loss"], color=colour, linewidth=2, linestyle=(0, (3, 2)))
        accuracy.plot(epoch, frame["test_accuracy"], color=colour, linewidth=2, label=label)

    loss.set_title("Cross-entropy loss", loc="left", color=INK)
    loss.set_ylim(bottom=0)
    loss.legend(
        handles=[
            *(Line2D([], [], color=c, linewidth=2, label=n) for n, c in RUNS.values()),
            Line2D([], [], color=MUTED, linewidth=2, label="test"),
            Line2D([], [], color=MUTED, linewidth=2, linestyle=(0, (3, 2)), label="train"),
        ],
        frameon=False,
        labelcolor=INK,
        ncols=2,
    )
    accuracy.set_title("Test accuracy", loc="left", color=INK)
    accuracy.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    accuracy.yaxis.set_major_locator(MultipleLocator(0.005))
    accuracy.axhline(0.97, color=MUTED, linewidth=1, linestyle=":", label="97% target")
    accuracy.legend(frameon=False, labelcolor=INK, loc="lower right")

    for axis in (loss, accuracy):
        axis.set_xlabel("Epoch", color=MUTED)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.tick_params(colors=MUTED, length=0)
        axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#cccccc")

    fig.savefig("results/curves.png", dpi=150, facecolor="white")
    print("wrote results/curves.png")


if __name__ == "__main__":
    main()
