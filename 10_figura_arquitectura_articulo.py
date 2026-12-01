from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

# Carpeta de salida
OUTPUT_DIR = Path("figuras_articulo")
OUTPUT_DIR.mkdir(exist_ok=True)

# Configuración general
fig, ax = plt.subplots(figsize=(18, 8))
ax.set_xlim(0, 18)
ax.set_ylim(0, 8)
ax.axis("off")

# Título y subtítulo
ax.text(
    9, 7.5,
    "Arquitectura del aporte técnico propuesto",
    ha="center",
    va="center",
    fontsize=23,
    fontweight="bold",
    color="#102A43"
)

ax.text(
    9, 7.1,
    "Pipeline experimental para la detección temprana de campañas password spray",
    ha="center",
    va="center",
    fontsize=14,
    color="#486581"
)

# Definición de las etapas
etapas = [
    {
        "titulo": "Eventos de\nautenticación",
        "detalle": "Fecha y hora\nUsuario · IP\nResultado de acceso",
        "color": "#1687C5",
        "fondo": "#E6F6FF"
    },
    {
        "titulo": "Simulación de\ncampañas",
        "detalle": "Password spray\nEtiquetas de evento\ny campaña",
        "color": "#00A68B",
        "fondo": "#E9FBF5"
    },
    {
        "titulo": "Características\ntemporales\ncausales",
        "detalle": "Ventanas 5 · 15 · 30 min\nFallos/IP · Usuarios/IP\nTasa de fallos",
        "color": "#FC752C",
        "fondo": "#FFF6E5"
    },
    {
        "titulo": "Clasificación\nsupervisada",
        "detalle": "XGBoost principal\nModelos comparativos\nProbabilidad de ataque",
        "color": "#7756C7",
        "fondo": "#F1EDFF"
    },
    {
        "titulo": "Alertas por\nevento",
        "detalle": "Umbral τ = 0.41\nNivel de riesgo\nPrimera alerta",
        "color": "#DB3A4B",
        "fondo": "#FFEDEE"
    },
    {
        "titulo": "Correlación e\nincidentes",
        "detalle": "Agrupación por IP\ny ventana temporal\nIncidente priorizado",
        "color": "#326BBA",
        "fondo": "#E9F3FF"
    }
]

# Posiciones horizontales
posiciones_x = [0.7, 3.6, 6.5, 9.4, 12.3, 15.2]
ancho = 2.1
alto = 2.4
posicion_y = 3.3

# Dibujar etapas y flechas
for i, etapa in enumerate(etapas):
    x = posiciones_x[i]

    # Caja principal
    caja = FancyBboxPatch(
        (x, posicion_y),
        ancho,
        alto,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        linewidth=2,
        edgecolor=etapa["color"],
        facecolor=etapa["fondo"]
    )
    ax.add_patch(caja)

    # Círculo numerado
    circulo = Circle(
        (x + ancho / 2, posicion_y + alto + 0.25),
        0.28,
        facecolor=etapa["color"],
        edgecolor="white",
        linewidth=1.5
    )
    ax.add_patch(circulo)

    ax.text(
        x + ancho / 2,
        posicion_y + alto + 0.25,
        str(i + 1),
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="white"
    )

    # Título de cada caja
    ax.text(
        x + ancho / 2,
        posicion_y + 1.75,
        etapa["titulo"],
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#102A43"
    )

    # Detalle de cada caja
    ax.text(
        x + ancho / 2,
        posicion_y + 0.72,
        etapa["detalle"],
        ha="center",
        va="center",
        fontsize=10.5,
        color="#334E68",
        linespacing=1.5
    )

    # Flecha hacia la siguiente etapa
    if i < len(etapas) - 1:
        flecha = FancyArrowPatch(
            (x + ancho + 0.08, posicion_y + alto / 2),
            (posiciones_x[i + 1] - 0.08, posicion_y + alto / 2),
            arrowstyle="Simple,tail_width=0.8,head_width=8,head_length=10",
            color="#627D98",
            mutation_scale=1
        )
        ax.add_patch(flecha)

# Caja de validación experimental
caja_validacion = FancyBboxPatch(
    (2.0, 1.0),
    14.0,
    0.9,
    boxstyle="round,pad=0.08,rounding_size=0.16",
    linewidth=1.4,
    edgecolor="#D9E2EC",
    facecolor="#F5F7FA"
)
ax.add_patch(caja_validacion)

ax.text(
    9,
    1.45,
    "Validación experimental: métricas por evento "
    "(precisión, recall, F1-score y FPR)\n"
    "y por campaña (campañas detectadas y latencia de detección).",
    ha="center",
    va="center",
    fontsize=12,
    color="#334E68",
    linespacing=1.6
)

# Guardar imagen
output_file = OUTPUT_DIR / "Figura_1_Arquitectura_Aporte_Tecnico.png"

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()

print(f"Figura generada correctamente: {output_file}")