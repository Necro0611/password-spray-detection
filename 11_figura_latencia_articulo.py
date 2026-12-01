from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np


# Rutas relativas a la carpeta del proyecto.
RESULTS_FILE = Path("pipeline_corregido/reports/resumen_resultados.json")
OUTPUT_DIR = Path("pipeline_corregido/reports/figures")

# Modelos que se mostrarán y sus nombres en inglés.
MODELS = [
    ("XGBoost", "XGBoost"),
    ("RandomForest", "Random Forest"),
    ("LogisticRegression", "Logistic Regression"),
    ("Regla base reproducible", "Temporal Rule"),
]

COLORS = ["#2878B5", "#4D9B75", "#E8A23A", "#C64B4B"]


def main() -> None:
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {RESULTS_FILE}\n"
            "Ejecuta primero 06_evaluation.py desde la carpeta del proyecto."
        )

    with RESULTS_FILE.open("r", encoding="utf-8") as file:
        results = json.load(file)

    labels = []
    latencies = []

    for model_key, display_name in MODELS:
        if model_key not in results:
            raise KeyError(
                f"No se encontró el modelo '{model_key}' en {RESULTS_FILE}."
            )

        latency = results[model_key].get("mean_latency_seconds")

        if latency is None:
            raise ValueError(
                f"El modelo '{model_key}' no tiene una latencia media disponible."
            )

        labels.append(display_name)
        latencies.append(float(latency))

    # Ajustes visuales.
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))

    positions = np.arange(len(labels))
    bars = ax.bar(
        positions,
        latencies,
        color=COLORS,
        width=0.60,
        edgecolor="white",
        linewidth=0.7,
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean detection latency (seconds)")

    # Deja espacio para las etiquetas por encima de las barras.
    ax.set_ylim(0, max(latencies) * 1.18)

    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    # Elimina bordes innecesarios.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Muestra el valor exacto sobre cada barra.
    for bar, value in zip(bars, latencies):
        ax.annotate(
            f"{value:.2f} s",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    # Se mantiene fuera del gráfico la explicación de Isolation Forest.
    fig.text(
        0.5,
        0.01,
        "Isolation Forest is not shown because it detected no campaigns "
        "at the selected threshold.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#444444",
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    png_file = OUTPUT_DIR / "figure_3_campaign_detection_latency.png"
    pdf_file = OUTPUT_DIR / "figure_3_campaign_detection_latency.pdf"

    fig.savefig(png_file, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_file, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("Figura generada correctamente:")
    print(f"PNG: {png_file}")
    print(f"PDF: {pdf_file}")


if __name__ == "__main__":
    main()