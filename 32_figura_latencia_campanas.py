from pathlib import Path
import argparse
import json

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# Escenarios y nombres que se mostrarán en el gráfico.
SCENARIOS = [
    ("A_rapido_exclusiva", "A. Fast / exclusive source"),
    ("B_lento_exclusiva", "B. Slow / exclusive source"),
    ("C_rapido_compartida", "C. Fast / shared source"),
    ("D_lento_compartida", "D. Slow / shared source"),
]

# Claves utilizadas en el JSON, nombres visibles y colores.
MODELS = [
    ("XGBoost_sin_historicos", "Reduced XGBoost", "#2468A2"),
    ("XGBoost_completo", "Full XGBoost", "#72A7C6"),
    ("IsolationForest_completo", "Isolation Forest", "#3B8F70"),
    ("Regla_temporal", "Temporal rule", "#D48A32"),
]


def load_results(json_path: Path) -> dict:
    if not json_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo de resultados:\n{json_path}"
        )

    with json_path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if "scenarios" not in data:
        raise ValueError(
            "El JSON no contiene la sección 'scenarios'. "
            "Verifica que seleccionaste resumen_evaluacion_reservada.json."
        )

    return data["scenarios"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera la figura de latencia por campaña."
    )
    parser.add_argument(
        "json_path",
        type=Path,
        help="Ruta al archivo resumen_evaluacion_reservada.json",
    )
    args = parser.parse_args()

    scenarios = load_results(args.json_path)

    # Guarda las imágenes en una subcarpeta junto al JSON de resultados.
    output_dir = args.json_path.parent / "figuras_articulo"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 120,
        "savefig.dpi": 300,
    })

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(12, 8),
        sharex=True,
        constrained_layout=True,
    )

    # Se determina una escala común para facilitar la comparación.
    all_latencies = []

    for scenario_key, _ in SCENARIOS:
        scenario = scenarios.get(scenario_key)
        if scenario is None:
            raise KeyError(f"No se encontró el escenario: {scenario_key}")

        results = scenario.get("results", {})

        for model_key, _, _ in MODELS:
            if model_key not in results:
                raise KeyError(
                    f"No se encontró '{model_key}' en '{scenario_key}'."
                )

            latency = results[model_key].get("mean_latency_seconds")
            if latency is not None:
                all_latencies.append(float(latency))

    if not all_latencies:
        raise ValueError("No se encontraron latencias para representar.")

    max_latency = max(all_latencies)
    x_limit = max_latency * 1.34

    for ax, (scenario_key, scenario_label) in zip(axes.flat, SCENARIOS):
        results = scenarios[scenario_key]["results"]

        for position, (model_key, model_label, color) in enumerate(MODELS):
            result = results[model_key]

            latency = result.get("mean_latency_seconds")
            detected = result.get("campaigns_detected")
            total = result.get("campaigns_total")

            if latency is None:
                ax.text(
                    max_latency * 0.02,
                    position,
                    f"Not detected ({detected}/{total})",
                    va="center",
                    fontsize=9,
                )
                continue

            latency = float(latency)

            ax.barh(
                position,
                latency,
                color=color,
                height=0.65,
            )

            ax.text(
                latency + max_latency * 0.015,
                position,
                f"{latency:.2f} s  ({detected}/{total})",
                va="center",
                fontsize=9,
            )

        ax.set_title(scenario_label, loc="left", fontweight="bold")
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels([model[1] for model in MODELS])
        ax.invert_yaxis()
        ax.set_xlim(0, x_limit)
        ax.set_xlabel("Mean detection latency (seconds)")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Detection latency across reserved scenarios",
        fontsize=14,
        fontweight="bold",
    )

    legend_items = [
        Patch(facecolor=color, label=label)
        for _, label, color in MODELS
    ]

    fig.legend(
        handles=legend_items,
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )

    png_path = output_dir / "figure_3_campaign_latency.png"
    pdf_path = output_dir / "figure_3_campaign_latency.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    print(f"Figura PNG creada: {png_path.resolve()}")
    print(f"Figura PDF creada: {pdf_path.resolve()}")

    plt.show()


if __name__ == "__main__":
    main()