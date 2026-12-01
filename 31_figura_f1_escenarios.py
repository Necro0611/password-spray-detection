"""
Figura 2: F1-score por método y escenario reservado.

Lee los resultados directamente desde:
    resumen_evaluacion_reservada.json

Genera los archivos PNG y PDF en una carpeta nueva dentro de:
    reports/figures/

No modifica el JSON ni los resultados existentes.
"""

from pathlib import Path
from datetime import datetime
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = BASE_DIR / "reports" / "figures"

# Orden de escenarios y nombres para el gráfico.
SCENARIOS = [
    ("A_rapido_exclusiva", "Fast\nexclusive"),
    ("B_lento_exclusiva", "Slow\nexclusive"),
    ("C_rapido_compartida", "Fast\nshared"),
    ("D_lento_compartida", "Slow\nshared"),
]

# Claves utilizadas en el JSON y etiquetas para la leyenda.
METHODS = [
    (
        "XGBoost_sin_historicos",
        "XGBoost without IP/ASN history",
        "#0072B2",
    ),
    (
        "XGBoost_completo",
        "Full XGBoost",
        "#E69F00",
    ),
    (
        "IsolationForest_completo",
        "Isolation Forest",
        "#009E73",
    ),
    (
        "Regla_temporal",
        "Temporal rule",
        "#CC79A7",
    ),
]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Genera el gráfico de F1-score de los "
            "cuatro escenarios reservados."
        )
    )

    parser.add_argument(
        "results_json",
        help=(
            "Ruta al archivo resumen_evaluacion_reservada.json."
        ),
    )

    return parser.parse_args()


def load_results(path):
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de resultados:\n{path}"
        )

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if "scenarios" not in data:
        raise ValueError(
            "El JSON no contiene la sección 'scenarios'. "
            "Comprueba que seleccionaste el resumen de "
            "la evaluación reservada."
        )

    return data


def extract_f1_values(data):
    """
    Devuelve los F1-score como porcentajes.
    """
    values = {}

    for method_key, method_label, color in METHODS:
        method_values = []

        for scenario_key, scenario_label in SCENARIOS:
            try:
                f1 = float(
                    data["scenarios"][scenario_key]
                    ["results"][method_key]["f1"]
                )
            except KeyError as error:
                raise KeyError(
                    f"No se encontró F1 para el método "
                    f"'{method_key}' en el escenario "
                    f"'{scenario_key}'."
                ) from error

            if not 0 <= f1 <= 1:
                raise ValueError(
                    f"El F1 de {method_key} en {scenario_key} "
                    f"está fuera del intervalo esperado [0, 1]: {f1}"
                )

            method_values.append(f1 * 100)

        values[method_key] = method_values

    return values


def main():
    args = parse_arguments()

    results_path = Path(args.results_json)

    if not results_path.is_absolute():
        results_path = BASE_DIR / results_path

    results_path = results_path.resolve()

    data = load_results(results_path)
    values = extract_f1_values(data)

    # Crea una carpeta nueva para no sobrescribir figuras anteriores.
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_ROOT / f"figura_2_escenarios_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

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

    fig, ax = plt.subplots(figsize=(11, 6.2))

    x = np.arange(len(SCENARIOS))
    bar_width = 0.19

    # Centra las cuatro barras alrededor de cada escenario.
    offsets = (
        np.arange(len(METHODS))
        - (len(METHODS) - 1) / 2
    ) * bar_width

    for position, (method_key, method_label, color) in enumerate(METHODS):
        bars = ax.bar(
            x + offsets[position],
            values[method_key],
            width=bar_width,
            label=method_label,
            color=color,
            edgecolor="white",
            linewidth=0.6,
        )

        for bar, value in zip(bars, values[method_key]):
            ax.annotate(
                f"{value:.2f}",
                xy=(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                ),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [label for _, label in SCENARIOS]
    )

    ax.set_xlabel("Reserved evaluation scenario")
    ax.set_ylabel("F1-score (%)")

    # El eje comienza en cero para no exagerar las diferencias.
    ax.set_ylim(0, 112)
    ax.set_yticks(np.arange(0, 101, 20))

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.7,
        alpha=0.35,
    )
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Leyenda debajo del gráfico.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        fontsize=9,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.25)

    png_file = (
        output_dir / "figure_2_f1_by_scenario.png"
    )

    pdf_file = (
        output_dir / "figure_2_f1_by_scenario.pdf"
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

    print()
    print("Figura generada correctamente:")
    print(f"PNG: {png_file}")
    print(f"PDF: {pdf_file}")


if __name__ == "__main__":
    main()