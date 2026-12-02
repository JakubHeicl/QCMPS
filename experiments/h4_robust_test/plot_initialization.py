from pathlib import Path
import csv

import matplotlib.pyplot as plt


# Nastavení grafu
DATA_DIR = Path(__file__).resolve().parent.parent / "numerical_analysis2"
OUTPUT_DIR = Path(__file__).resolve().parent

RUNS = [
    ("h4_new_layer_uniform.csv", "Běh 1", "#A95850"),
    ("h4_new_layer_uniform1.csv", "Běh 2", "#365B79"),
    ("h4_new_layer_uniform2.csv", "Běh 3", "#598774"),
    ("h4_new_layer_uniform3.csv", "Běh 4", "#AE8A45"),
]

HF_ENERGY = -2.215215410025
X_LIMITS = (0, 13500)
Y_LIMITS = (-2.223, -2.2)
FIGURE_SIZE = (8, 5)


def load_energy(path: Path) -> tuple[list[int], list[float]]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file)
        data = [(int(row["funev"]), float(row["value"])) for row in rows if row["metric"] == "Total energy"]

    if not data:
        raise ValueError(f"V souboru {path} nejsou záznamy energie.")

    evaluations, energies = zip(*data)
    return list(evaluations), list(energies)


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 20,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.edgecolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")

    for filename, label, color in RUNS:
        evaluations, energies = load_energy(DATA_DIR / filename)

        ax.plot(evaluations, energies, label=label, color=color, linewidth=2.5)
        ax.scatter(evaluations[-1], energies[-1], color=color, s=60, zorder=5)

    ax.axhline(HF_ENERGY, color="#000000", linestyle="--", linewidth=1.8, label="HF")
    ax.set_xlabel("Počet evaluací")
    ax.set_ylabel("Celková energie (Ha)")
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.text(
    X_LIMITS[1],
    HF_ENERGY,
    " HF",
    color="#000000",
    va="center",
    fontsize=18,
)

    for extension in ("pdf", "png"):
        output_path = OUTPUT_DIR / f"h4_inicializace_detail.{extension}"
        fig.savefig(output_path, dpi=400, bbox_inches="tight")
        print(f"Uloženo: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()
