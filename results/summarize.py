"""Recompute the README table using the Python standard library."""
import argparse
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
EPOCHS = (1, 10, 20, 30)


def summarize(folder):
    reference = None
    output = []
    for epoch in EPOCHS:
        with (folder / f"epoch_{epoch}.csv").open(newline="") as f:
            reader = csv.reader(f)
            if next(reader) != ["index", "label", "prediction"] + [f"head_{i}" for i in range(1, 7)]:
                raise ValueError("Unexpected header")
            rows = [tuple(map(int, row)) for row in reader]
        if [r[0] for r in rows] != list(range(8000)):
            raise ValueError("Expected 8,000 ordered test rows")
        labels = [r[1] for r in rows]
        if [labels.count(i) for i in range(10)] != [800] * 10:
            raise ValueError("Unexpected class counts")
        if reference is not None and reference != labels:
            raise ValueError("Label order differs across checkpoints")
        reference = labels
        if any(len(r) != 9 or r[2] not in range(10) or min(r[3:]) < 1 or max(r[3:]) > 196
               for r in rows):
            raise ValueError("Invalid prediction or patch count")
        correct = sum(r[1] == r[2] for r in rows)
        output.append((epoch, correct, 100 * correct / len(rows), mean(x for r in rows for x in r[3:])))
    return output


def plot(rows, destination):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(10.7, 3.4), dpi=165)
    fig.subplots_adjust(left=.07, right=.96, bottom=.21, top=.77, wspace=.28)
    epochs, _, accuracy, counts = zip(*rows)
    for ax, title, values, color, unit in zip(
        axes, ("Frozen k-NN accuracy", "Patches covering 60% of attention"),
        (accuracy, counts), ("#1263B1", "#037B70"), ("%", "")
    ):
        ax.set_title(title, loc="left", size=13, pad=17, color="#142D46", fontweight="bold")
        lo, hi = min(values), max(values)
        span = max(hi - lo, 1)
        ax.set_ylim(lo - .20 * span, hi + .33 * span)
        ax.set_xlim(-1.8, 32.8)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="y", color="#DFE7EE", linewidth=.8)
        ax.set_axisbelow(True)
        ax.plot(epochs, values, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.2)
        for x, y in zip(epochs, values):
            ax.annotate(f"{y:.1f}{unit}", (x, y), xytext=(0, 10),
                        textcoords="offset points", ha="center", color=color, weight="bold")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(epochs)
        ax.tick_params(axis="both", colors="#546A7B", length=0, pad=6)
        ax.set_xlabel("Pretraining epoch", color="#546A7B", labelpad=9)
    fig.savefig(destination, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "predictions")
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    rows = summarize(args.folder)
    print("epoch   correct    top-1     patches")
    for e, n, acc, count in rows:
        print(f"{e:5}   {n}/8000  {acc:7.3f}%   {count:7.3f}")
    if args.plot:
        plot(rows, args.plot)
