"""
Diagnóstico de calidad del pipeline de detección de password spray.

Analiza:
1. Marcas de tiempo y su unidad.
2. Distribución de eventos por partición y clase.
3. Solapamiento entre fuentes de fondo y fuentes de ataques simulados.
4. Separación de campañas por partición.
5. Coherencia de las ventanas temporales guardadas.
6. Distribución de actividad por dirección IP.

No modifica datasets, modelos ni resultados previos.
Genera un informe de texto independiente en reports/.
"""

from pathlib import Path
from datetime import datetime
import sys

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

FEATURES_FILE = BASE_DIR / "data" / "processed" / "dataset_features.parquet"
CAMPAIGNS_FILE = BASE_DIR / "data" / "processed" / "campaigns.csv"
REPORTS_DIR = BASE_DIR / "reports"

# Número máximo de IPs y eventos por IP que se inspeccionarán para
# verificar las ventanas. Se eligen de forma reproducible.
MAX_IPS_TO_CHECK = 40
MAX_EVENTS_PER_IP = 40
RANDOM_SEED = 42


class Reporter:
    def __init__(self):
        self.lines = []

    def add(self, message=""):
        text = str(message)
        print(text)
        self.lines.append(text)

    def section(self, title):
        self.add()
        self.add("=" * 72)
        self.add(title)
        self.add("=" * 72)

    def save(self):
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        # Nombre con fecha y hora para no reemplazar informes anteriores.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = REPORTS_DIR / f"diagnostico_pipeline_{timestamp}.txt"

        # "x" evita sobrescribir un archivo existente.
        with output.open("x", encoding="utf-8") as file:
            file.write("\n".join(self.lines))

        return output


def format_table(obj):
    if isinstance(obj, pd.Series):
        return obj.to_string()
    return obj.to_string(index=True)


def load_data(report):
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            "No se encontró el dataset de características:\n"
            f"{FEATURES_FILE}\n"
            "Verifica que este script esté en la carpeta pipeline_corregido "
            "y que hayas ejecutado el paso 03."
        )

    report.add(f"Leyendo archivo: {FEATURES_FILE}")
    df = pd.read_parquet(FEATURES_FILE)

    required = {
        "Login Timestamp",
        "User ID",
        "IP Address",
        "dataset_split",
        "is_password_spray_event",
        "campaign_id",
        "login_failed",
        "failed_attempts_ip_5min",
        "failed_attempts_ip_15min",
        "failed_attempts_ip_30min",
        "unique_users_per_ip_30min",
        "failure_rate_ip_30min",
    }

    missing = sorted(required - set(df.columns))

    if missing:
        raise ValueError(
            "El archivo no contiene estas columnas necesarias:\n"
            + "\n".join(f"- {column}" for column in missing)
        )

    return df


def check_timestamps(df, report):
    report.section("1. MARCAS DE TIEMPO")

    raw_timestamps = df["Login Timestamp"]

    report.add(f"Tipo guardado en Parquet: {raw_timestamps.dtype}")

    try:
        unit = raw_timestamps.dt.unit
        report.add(f"Unidad de fecha y hora: {unit}")
    except (AttributeError, TypeError):
        report.add(
            "No se pudo obtener la unidad directamente. "
            "Se requiere revisar el tipo mostrado arriba."
        )
        unit = None

    timestamps = pd.to_datetime(raw_timestamps, errors="coerce")
    invalid = int(timestamps.isna().sum())

    report.add(f"Fechas nulas o inválidas: {invalid:,}")
    report.add(f"Fecha mínima: {timestamps.min()}")
    report.add(f"Fecha máxima: {timestamps.max()}")

    # El código original divide los enteros entre 1e9.
    # La unidad informa cómo interpretar esos enteros.
    if unit == "ns":
        report.add(
            "OBSERVACIÓN: el tipo guardado usa nanosegundos. "
            "Dividir sus enteros entre 1e9 los convierte a segundos."
        )
    elif unit in {"us", "ms", "s"}:
        report.add(
            "ATENCIÓN: el tipo guardado no usa nanosegundos. "
            "Si tenía esta misma unidad durante la ejecución del paso 03, "
            "dividir sus enteros entre 1e9 no produciría segundos correctos."
        )
    else:
        report.add(
            "OBSERVACIÓN: no se pudo determinar automáticamente si la "
            "conversión utilizada por el paso 03 era correcta."
        )

    report.add(
        "IMPORTANTE: la unidad guardada actualmente no demuestra por sí sola "
        "qué unidad se utilizó durante la ejecución original. "
        "La verificación directa de ventanas aparece en la sección 5."
    )

    df["Login Timestamp"] = timestamps


def check_class_distribution(df, report):
    report.section("2. DISTRIBUCIÓN POR PARTICIÓN Y TIPO DE EVENTO")

    counts = pd.crosstab(
        df["dataset_split"],
        df["is_password_spray_event"],
        dropna=False,
    )

    counts = counts.rename(
        columns={
            0: "Fondo_etiqueta_0",
            1: "Spray_simulado_etiqueta_1",
        }
    )

    report.add("Cantidad de eventos:")
    report.add(format_table(counts))

    if "login_failed" in df.columns:
        failure = (
            df.groupby("is_password_spray_event", dropna=False)["login_failed"]
            .agg(total="size", fallidos="sum", tasa_fallos="mean")
        )

        failure["tasa_fallos_pct"] = failure["tasa_fallos"] * 100
        failure = failure.drop(columns=["tasa_fallos"])

        report.add()
        report.add("Intentos fallidos por etiqueta:")
        report.add(format_table(failure))

    unexpected = df.loc[
        ~df["is_password_spray_event"].isin([0, 1]),
        "is_password_spray_event",
    ]

    report.add()
    report.add(f"Etiquetas distintas de 0 o 1: {len(unexpected):,}")
    report.add(
        "NOTA: la etiqueta 0 significa tráfico tratado como fondo; "
        "no garantiza que cada evento sea legítimo."
    )


def check_sources(df, report):
    report.section("3. FUENTES DE FONDO Y DE CAMPAÑAS")

    background = df.loc[df["is_password_spray_event"] == 0]
    attacks = df.loc[df["is_password_spray_event"] == 1]

    background_ips = set(background["IP Address"].dropna().astype(str).unique())
    attack_ips = set(attacks["IP Address"].dropna().astype(str).unique())

    overlap = background_ips & attack_ips

    report.add(f"Fuentes IP únicas en fondo: {len(background_ips):,}")
    report.add(f"Fuentes IP únicas en ataques simulados: {len(attack_ips):,}")
    report.add(f"Fuentes presentes en ambos grupos: {len(overlap):,}")

    if attack_ips:
        report.add(
            "Porcentaje de fuentes de ataque que también aparecen en fondo: "
            f"{100 * len(overlap) / len(attack_ips):.2f}%"
        )

    if not overlap:
        report.add(
            "ATENCIÓN: ninguna fuente de ataque aparece en el fondo. "
            "Esto es coherente con la simulación revisada, pero puede facilitar "
            "la separación de patrones. No demuestra por sí solo que el "
            "modelo use una fuga de información."
        )

    attack_sources = attacks["IP Address"].astype(str)

    synthetic_prefix = attack_sources.str.startswith(
        "simulated-password-spray-"
    )

    report.add()
    report.add(
        "Eventos de ataque con identificador de fuente sintética esperado: "
        f"{int(synthetic_prefix.sum()):,} de {len(attacks):,}"
    )

    report.add(
        "NOTA: el identificador de IP se usa para agrupar eventos. "
        "El modelo recibe características derivadas, no necesariamente "
        "la cadena literal de la IP."
    )


def check_campaigns(df, report):
    report.section("4. CAMPAÑAS Y PARTICIONES")

    campaign_events = df.loc[df["campaign_id"].notna()].copy()

    report.add(
        f"Eventos con identificador de campaña: {len(campaign_events):,}"
    )
    report.add(
        f"Campañas únicas: {campaign_events['campaign_id'].nunique():,}"
    )

    campaigns_per_split = (
        campaign_events.groupby("dataset_split")["campaign_id"]
        .nunique()
        .sort_index()
    )

    report.add()
    report.add("Campañas únicas por partición:")
    report.add(format_table(campaigns_per_split))

    splits_per_campaign = (
        campaign_events.groupby("campaign_id")["dataset_split"]
        .nunique(dropna=False)
    )

    crossing = splits_per_campaign[splits_per_campaign > 1]

    report.add()
    report.add(
        "Campañas cuyos eventos aparecen en más de una partición: "
        f"{len(crossing):,}"
    )

    attack_without_campaign = int(
        (
            (df["is_password_spray_event"] == 1)
            & df["campaign_id"].isna()
        ).sum()
    )

    background_with_campaign = int(
        (
            (df["is_password_spray_event"] == 0)
            & df["campaign_id"].notna()
        ).sum()
    )

    report.add(
        f"Eventos de ataque sin campaign_id: {attack_without_campaign:,}"
    )
    report.add(
        "Eventos de fondo con campaign_id: "
        f"{background_with_campaign:,}"
    )

    if "campaign_start_at" in campaign_events.columns:
        starts = pd.to_datetime(
            campaign_events["campaign_start_at"],
            errors="coerce",
        )

        before_start = (
            campaign_events["Login Timestamp"] < starts
        ).fillna(False)

        report.add(
            "Eventos de campaña con marca anterior a su inicio registrado: "
            f"{int(before_start.sum()):,}"
        )

    if CAMPAIGNS_FILE.exists():
        campaigns = pd.read_csv(CAMPAIGNS_FILE)
        report.add()
        report.add(
            f"Filas en campaigns.csv: {len(campaigns):,}"
        )

        if "campaign_id" in campaigns.columns:
            declared = set(campaigns["campaign_id"].dropna().astype(str))
            observed = set(
                campaign_events["campaign_id"].dropna().astype(str)
            )

            report.add(
                "Campañas declaradas sin eventos observados: "
                f"{len(declared - observed):,}"
            )
            report.add(
                "Campañas con eventos que no figuran en campaigns.csv: "
                f"{len(observed - declared):,}"
            )
    else:
        report.add()
        report.add(
            "No se encontró campaigns.csv; se omitió su comparación."
        )


def check_ip_activity(df, report):
    report.section("5. ACTIVIDAD POR FUENTE")

    activity = (
        df.groupby(["is_password_spray_event", "IP Address"], dropna=False)
        .agg(
            eventos=("User ID", "size"),
            usuarios_distintos=("User ID", "nunique"),
            fallos=("login_failed", "sum"),
        )
        .reset_index()
    )

    for class_value, label in [(0, "Fondo"), (1, "Ataque simulado")]:
        subset = activity.loc[
            activity["is_password_spray_event"] == class_value
        ]

        report.add()
        report.add(f"{label}: {len(subset):,} fuentes")

        if subset.empty:
            continue

        summary = subset[
            ["eventos", "usuarios_distintos", "fallos"]
        ].describe(percentiles=[0.5, 0.9, 0.99])

        report.add(format_table(summary.round(2)))

    report.add()
    report.add(
        "NOTA: estos valores describen todo el periodo disponible, "
        "no una ventana concreta de 30 minutos."
    )


def check_windows(df, report):
    report.section("6. VERIFICACIÓN DE VENTANAS TEMPORALES")

    valid = df.dropna(
        subset=["Login Timestamp", "IP Address", "User ID"]
    ).copy()

    if valid.empty:
        report.add("No hay eventos válidos para comprobar.")
        return

    # Revisamos fuentes con varios eventos para que la comparación sea útil.
    counts = valid.groupby("IP Address").size()
    eligible = counts[counts >= 2].index.to_numpy()

    if len(eligible) == 0:
        report.add("No se encontraron fuentes con al menos dos eventos.")
        return

    rng = np.random.default_rng(RANDOM_SEED)
    number_ips = min(MAX_IPS_TO_CHECK, len(eligible))
    selected_ips = rng.choice(eligible, size=number_ips, replace=False)

    columns_to_check = [
        "failed_attempts_ip_5min",
        "failed_attempts_ip_15min",
        "failed_attempts_ip_30min",
        "unique_users_per_ip_30min",
        "failure_rate_ip_30min",
    ]

    compared = {column: 0 for column in columns_to_check}
    mismatches = {column: 0 for column in columns_to_check}
    skipped_ties = 0
    events_checked = 0

    for ip in selected_ips:
        group = valid.loc[valid["IP Address"] == ip].sort_values(
            "Login Timestamp",
            kind="mergesort",
        ).reset_index(drop=True)

        # En timestamps repetidos no conocemos con certeza el orden interno
        # usado durante la ejecución original. Omitimos los eventos de
        # ese instante para no señalar falsos errores.
        tied = group["Login Timestamp"].duplicated(keep=False)

        candidates = np.flatnonzero(~tied.to_numpy())

        if len(candidates) > MAX_EVENTS_PER_IP:
            candidates = rng.choice(
                candidates,
                size=MAX_EVENTS_PER_IP,
                replace=False,
            )

        skipped_ties += int(tied.sum())

        timestamps = group["Login Timestamp"]
        failures = pd.to_numeric(
            group["login_failed"],
            errors="coerce",
        ).fillna(0)

        for position in candidates:
            timestamp = timestamps.iloc[position]

            # El evento actual está incluido en cada ventana.
            w5 = (timestamps >= timestamp - pd.Timedelta(minutes=5)) & (
                timestamps <= timestamp
            )
            w15 = (timestamps >= timestamp - pd.Timedelta(minutes=15)) & (
                timestamps <= timestamp
            )
            w30 = (timestamps >= timestamp - pd.Timedelta(minutes=30)) & (
                timestamps <= timestamp
            )

            expected = {
                "failed_attempts_ip_5min": float(failures.loc[w5].sum()),
                "failed_attempts_ip_15min": float(failures.loc[w15].sum()),
                "failed_attempts_ip_30min": float(failures.loc[w30].sum()),
                "unique_users_per_ip_30min": float(
                    group.loc[w30, "User ID"].astype(str).nunique()
                ),
                "failure_rate_ip_30min": float(failures.loc[w30].mean()),
            }

            for column, expected_value in expected.items():
                actual = pd.to_numeric(
                    pd.Series([group.iloc[position][column]]),
                    errors="coerce",
                ).iloc[0]

                compared[column] += 1

                if pd.isna(actual) or not np.isclose(
                    float(actual),
                    expected_value,
                    rtol=1e-5,
                    atol=1e-6,
                ):
                    mismatches[column] += 1

            events_checked += 1

    report.add(f"IPs examinadas: {number_ips:,}")
    report.add(f"Eventos examinados: {events_checked:,}")
    report.add(
        f"Eventos con timestamps repetidos omitidos en esas IPs: "
        f"{skipped_ties:,}"
    )
    report.add()
    report.add("Comparación: característica | evaluaciones | diferencias")

    for column in columns_to_check:
        report.add(
            f"{column}: {compared[column]:,} | {mismatches[column]:,}"
        )

    total_mismatches = sum(mismatches.values())

    report.add()

    if total_mismatches:
        report.add(
            "ATENCIÓN: hay diferencias entre las características guardadas "
            "y el recálculo sobre los datos disponibles. Esto requiere "
            "investigación; no identifica por sí solo la causa."
        )
    else:
        report.add(
            "No se encontraron diferencias en la muestra examinada. "
            "Esto no garantiza que todas las ventanas del dataset sean correctas."
        )

    report.add(
        "NOTA: este control usa las marcas de tiempo y eventos del archivo "
        "actual; no recupera los eventos descartados al muestrear el CSV original."
    )


def main():
    report = Reporter()

    try:
        report.add("DIAGNÓSTICO DEL PIPELINE DE PASSWORD SPRAY")
        report.add(f"Fecha local: {datetime.now().isoformat(timespec='seconds')}")
        report.add(f"Versión de Python: {sys.version.split()[0]}")
        report.add(f"Versión de pandas: {pd.__version__}")
        report.add(f"Versión de NumPy: {np.__version__}")

        df = load_data(report)

        report.add(f"Total de filas cargadas: {len(df):,}")

        check_timestamps(df, report)
        check_class_distribution(df, report)
        check_sources(df, report)
        check_campaigns(df, report)
        check_ip_activity(df, report)
        check_windows(df, report)

        report.section("7. ALCANCE DEL DIAGNÓSTICO")

        report.add(
            "Este informe no modifica datos ni modelos. "
            "No confirma por sí solo la representatividad del dataset, "
            "la ausencia total de fugas o el desempeño en un entorno real."
        )

        output = report.save()

        print()
        print(f"Informe generado: {output}")

    except Exception as error:
        print()
        print(f"ERROR: {type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()