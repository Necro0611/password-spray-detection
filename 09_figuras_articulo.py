from pathlib import Path
import matplotlib.pyplot as plt

# Carpeta donde se guardarán las figuras
OUTPUT_DIR = Path("figuras_articulo")
OUTPUT_DIR.mkdir(exist_ok=True)

# Datos validados
modelos = ["XGBoost", "Línea base"]
f1_scores = [97.83, 70.71]
fpr = [0.006, 0.562]
latencias = [47.89, 274.20]

# Colores consistentes
colores = ["#1687C5", "#FC752C"]

# =========================================================
# FIGURA 2: Comparación de F1-score y FPR
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Gráfico F1-score
barras_f1 = axes[0].bar(modelos, f1_scores, color=colores, width=0.55)
axes[0].set_title("F1-score", fontsize=13, fontweight="bold")
axes[0].set_ylabel("Porcentaje (%)")
axes[0].set_ylim(0, 110)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

for barra, valor in zip(barras_f1, f1_scores):
    axes[0].text(
        barra.get_x() + barra.get_width() / 2,
        valor + 2,
        f"{valor:.2f}%",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )

# Gráfico FPR
barras_fpr = axes[1].bar(modelos, fpr, color=colores, width=0.55)
axes[1].set_title("Tasa de falsos positivos (FPR)", fontsize=13, fontweight="bold")
axes[1].set_ylabel("Porcentaje (%)")
axes[1].set_ylim(0, 0.70)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)

for barra, valor in zip(barras_fpr, fpr):
    axes[1].text(
        barra.get_x() + barra.get_width() / 2,
        valor + 0.025,
        f"{valor:.3f}%",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )

fig.suptitle(
    "Comparación de desempeño entre XGBoost y la línea base",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "Figura_2_F1_y_FPR_comparativo.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# =========================================================
# FIGURA 3: Comparación de latencia media de detección
# =========================================================
fig, ax = plt.subplots(figsize=(8, 5))

barras_latencia = ax.bar(modelos, latencias, color=colores, width=0.55)

ax.set_title(
    "Latencia media de detección por campaña",
    fontsize=14,
    fontweight="bold"
)
ax.set_ylabel("Tiempo de detección (segundos)")
ax.set_ylim(0, 320)
ax.grid(axis="y", linestyle="--", alpha=0.4)

for barra, valor in zip(barras_latencia, latencias):
    ax.text(
        barra.get_x() + barra.get_width() / 2,
        valor + 8,
        f"{valor:.2f} s",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )

ax.text(
    0.5,
    300,
    "Reducción de latencia con XGBoost: 82.5%",
    ha="center",
    fontsize=11,
    fontweight="bold",
    color="#006B5B"
)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "Figura_3_Latencia_media_comparativa.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("Figuras generadas correctamente en la carpeta:", OUTPUT_DIR)
print("- Figura_2_F1_y_FPR_comparativo.png")
print("- Figura_3_Latencia_media_comparativa.png")