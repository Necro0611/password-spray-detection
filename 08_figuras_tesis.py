from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

REPORTS = Path("reports")
INPUT = REPORTS / "resultados_indicadores.csv"

# ============================================================
# Cargar resultados
# ============================================================
df = pd.read_csv(INPUT)

nombres = {
    "XGBoost": "XGBoost",
    "RandomForest": "Random Forest",
    "LogisticRegression": "Regresión\nLogística",
    "IsolationForest": "Isolation\nForest",
    "Regla base reproducible": "Regla base",
}

df["modelo_grafico"] = df["model"].map(nombres).fillna(df["model"])

colores = {
    "XGBoost": "#1565C0",
    "Random Forest": "#2E7D32",
    "Regresión\nLogística": "#EF6C00",
    "Isolation\nForest": "#7B1FA2",
    "Regla base": "#C62828",
}

colors = [colores[nombre] for nombre in df["modelo_grafico"]]

# ============================================================
# FIGURA 5: Comparación de desempeño
# ============================================================
fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 6),
    gridspec_kw={"width_ratios": [1.6, 1]}
)

x = np.arange(len(df))
ancho = 0.24

precision = df["precision"] * 100
recall = df["recall_tpr"] * 100
f1 = df["f1"] * 100
fpr = df["fpr"] * 100

# Panel A: métricas principales
axes[0].bar(x - ancho, precision, ancho, label="Precisión", color="#1565C0")
axes[0].bar(x, recall, ancho, label="Recall / TPR", color="#2E7D32")
axes[0].bar(x + ancho, f1, ancho, label="F1-score", color="#EF6C00")

axes[0].set_title("Métricas principales de desempeño", fontweight="bold")
axes[0].set_ylabel("Porcentaje (%)")
axes[0].set_ylim(0, 105)
axes[0].set_xticks(x)
axes[0].set_xticklabels(df["modelo_grafico"])
axes[0].legend(loc="lower left")
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

for barras in axes[0].containers:
    axes[0].bar_label(barras, fmt="%.1f", padding=2, fontsize=8)

# Panel B: tasa de falsos positivos
barras_fpr = axes[1].bar(x, fpr, color=colors)
axes[1].set_title("Tasa de falsos positivos (FPR)", fontweight="bold")
axes[1].set_ylabel("Porcentaje (%)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(df["modelo_grafico"])
axes[1].grid(axis="y", linestyle="--", alpha=0.4)

for barra, valor in zip(barras_fpr, fpr):
    axes[1].text(
        barra.get_x() + barra.get_width() / 2,
        valor + max(fpr) * 0.015,
        f"{valor:.3f}%",
        ha="center",
        va="bottom",
        fontsize=8
    )

fig.suptitle(
    "Figura 5. Comparación de indicadores de desempeño entre modelos evaluados",
    fontsize=14,
    fontweight="bold",
    y=1.02
)

plt.tight_layout()
plt.savefig(
    REPORTS / "figura_5_comparacion_modelos.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# FIGURA 6: Matrices de confusión
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for i, (_, fila) in enumerate(df.iterrows()):
    matriz = np.array([
        [fila["TN"], fila["FP"]],
        [fila["FN"], fila["TP"]]
    ])

    ax = axes[i]
    imagen = ax.imshow(matriz, cmap="Blues")

    for fila_matriz in range(2):
        for columna_matriz in range(2):
            valor = int(matriz[fila_matriz, columna_matriz])
            color_texto = "white" if valor > matriz.max() * 0.5 else "black"

            ax.text(
                columna_matriz,
                fila_matriz,
                f"{valor:,}",
                ha="center",
                va="center",
                color=color_texto,
                fontsize=11,
                fontweight="bold"
            )

    ax.set_title(fila["modelo_grafico"], fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Password Spray"])
    ax.set_yticklabels(["Normal", "Password Spray"])
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Valor real")

# Ocultar el sexto panel vacío
axes[-1].axis("off")

fig.suptitle(
    "Figura 6. Matrices de confusión de los modelos y regla base reproducible",
    fontsize=14,
    fontweight="bold",
    y=0.98
)

plt.tight_layout()
plt.savefig(
    REPORTS / "figura_6_matrices_confusion.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("Figuras generadas correctamente:")
print(" - reports/figura_5_comparacion_modelos.png")
print(" - reports/figura_6_matrices_confusion.png")