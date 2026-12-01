"""
Figura 1: arquitectura experimental del artículo.

Genera:
    reports/figures/figure_1_experimental_pipeline.png
    reports/figures/figure_1_experimental_pipeline.pdf

No modifica datasets, modelos ni reportes experimentales.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


# Ruta de salida relativa a la carpeta del script.
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "reports" / "figures"


def draw_box(
    ax,
    x,
    y,
    width,
    height,
    title,
    body,
    border_color,
    background_color,
):
    """
    Dibuja una caja con título y descripción.
    """
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.12,rounding_size=0.14",
        linewidth=1.4,
        edgecolor=border_color,
        facecolor=background_color,
    )

    ax.add_patch(box)

    ax.text(
        x + width / 2,
        y + height - 0.25,
        title,
        ha="center",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color="#17324D",
    )

    ax.text(
        x + width / 2,
        y + height / 2 - 0.12,
        body,
        ha="center",
        va="center",
        fontsize=8.5,
        color="#263746",
        linespacing=1.35,
    )


def draw_arrow(ax, start, end, color="#526778"):
    """
    Dibuja una flecha entre dos puntos.
    """
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.3,
        color=color,
    )

    ax.add_patch(arrow)


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(
        figsize=(11.5, 8.0)
    )

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10.6)
    ax.axis("off")

    # ----------------------------------------------------------
    # Fuente de datos
    # ----------------------------------------------------------
    draw_box(
        ax=ax,
        x=3.55,
        y=9.15,
        width=4.9,
        height=0.95,
        title="Synthetic authentication records",
        body="Risk-based authentication dataset",
        border_color="#2474A8",
        background_color="#EAF4FA",
    )

    # ----------------------------------------------------------
    # Ramas de datos
    # ----------------------------------------------------------
    draw_box(
        ax=ax,
        x=0.45,
        y=7.0,
        width=5.0,
        height=1.35,
        title="Development dataset",
        body=(
            "Chronological training, validation and\n"
            "exploratory test partitions\n"
            "Simulated campaigns"
        ),
        border_color="#2C7FB8",
        background_color="#EDF6FB",
    )

    draw_box(
        ax=ax,
        x=6.55,
        y=7.0,
        width=5.0,
        height=1.35,
        title="Reserved background",
        body=(
            "Records and identifiers excluded from\n"
            "the previous experimental dataset\n"
            "Seven-day history initialization"
        ),
        border_color="#15947E",
        background_color="#EBF8F5",
    )

    # ----------------------------------------------------------
    # Procesos experimentales
    # ----------------------------------------------------------
    draw_box(
        ax=ax,
        x=0.45,
        y=4.65,
        width=5.0,
        height=1.5,
        title="Development and model selection",
        body=(
            "Causal temporal and behavioral features\n"
            "Model training and feature ablation\n"
            "Threshold selection using validation data"
        ),
        border_color="#8064A2",
        background_color="#F4F0F8",
    )

    draw_box(
        ax=ax,
        x=6.55,
        y=4.65,
        width=5.0,
        height=1.5,
        title="Paired reserved scenarios",
        body=(
            "25 simulated base campaigns\n"
            "Fast or slow attempts × exclusive or\n"
            "previously active sources\n"
            "Causal feature calculation"
        ),
        border_color="#D18A26",
        background_color="#FFF7E9",
    )

    # ----------------------------------------------------------
    # Modelos congelados y evaluación
    # ----------------------------------------------------------
    draw_box(
        ax=ax,
        x=0.45,
        y=2.45,
        width=5.0,
        height=1.3,
        title="Frozen detection methods",
        body=(
            "Selected XGBoost and full XGBoost\n"
            "Isolation Forest and temporal rule\n"
            "No retraining on reserved scenarios"
        ),
        border_color="#4B7F83",
        background_color="#EDF6F5",
    )

    draw_box(
        ax=ax,
        x=6.55,
        y=2.45,
        width=5.0,
        height=1.3,
        title="Reserved evaluation data",
        body=(
            "482,404 background events evaluated\n"
            "1,242 simulated attack events per scenario\n"
            "History initialization excluded from metrics"
        ),
        border_color="#D18A26",
        background_color="#FFF7E9",
    )

    # ----------------------------------------------------------
    # Resultado analítico
    # ----------------------------------------------------------
    draw_box(
        ax=ax,
        x=2.15,
        y=0.25,
        width=7.7,
        height=1.25,
        title="Event- and campaign-level evaluation",
        body=(
            "Precision · Recall · F1-score · False-positive rate\n"
            "Campaign detection · Time to first labeled-event alert"
        ),
        border_color="#B44C54",
        background_color="#FCEFF0",
    )

    # ----------------------------------------------------------
    # Flechas
    # ----------------------------------------------------------

    # Fuente a las dos ramas.
    draw_arrow(
        ax,
        start=(4.8, 9.15),
        end=(3.0, 8.42),
    )

    draw_arrow(
        ax,
        start=(7.2, 9.15),
        end=(9.0, 8.42),
    )

    # Descenso en cada rama.
    draw_arrow(
        ax,
        start=(2.95, 7.0),
        end=(2.95, 6.22),
    )

    draw_arrow(
        ax,
        start=(9.05, 7.0),
        end=(9.05, 6.22),
    )

    draw_arrow(
        ax,
        start=(2.95, 4.65),
        end=(2.95, 3.82),
    )

    draw_arrow(
        ax,
        start=(9.05, 4.65),
        end=(9.05, 3.82),
    )

    # Ambas ramas confluyen en la evaluación.
    draw_arrow(
        ax,
        start=(3.6, 2.45),
        end=(4.8, 1.58),
    )

    draw_arrow(
        ax,
        start=(8.4, 2.45),
        end=(7.2, 1.58),
    )

    # Espaciado final.
    fig.tight_layout(pad=0.5)

    png_file = (
        OUTPUT_DIR
        / "figure_1_experimental_pipeline.png"
    )

    pdf_file = (
        OUTPUT_DIR
        / "figure_1_experimental_pipeline.pdf"
    )

    fig.savefig(
        png_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        pdf_file,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("Figura generada correctamente:")
    print(f"PNG: {png_file}")
    print(f"PDF: {pdf_file}")


if __name__ == "__main__":
    main()