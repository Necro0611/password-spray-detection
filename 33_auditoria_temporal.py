"""
Diagnóstico de solo lectura del experimento de password spray.

Comprueba:
1. Plantillas reconstruidas para las campañas de desarrollo.
2. Coincidencia de atributos copiados desde esas plantillas.
3. Empates de timestamp para una misma IP.

No modifica datos, modelos ni reportes.
No necesita leer el CSV original.
"""

from pathlib import Path
import argparse

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

BACKGROUND_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "base_background.parquet"
)

EXPERIMENTAL_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "dataset_experimental.parquet"
)

DEFAULT_RESERVED_FOLDER = (
    BASE_DIR
    / "data"
    / "evaluacion_reservada_20261130_192510_234087"
    / "escenarios_reservados_20261130_193143_095416"
)

SCENARIO_NAMES = [
    "A_rapido_exclusiva",
    "B_lento_exclusiva",
    "C_rapido_compartida",
    "D_lento_compartida",
]

# Atributos copiados de la plantilla y no sobrescritos por el
# generador 02. Se comprueban solo si están disponibles en ambos
# archivos. Coincidir no demuestra de forma absoluta que la fila
# reconstruida haya sido la plantilla original.
TEMPLATE_CHECK_COLUMNS = [
    "Device Type",
    "ASN",
    "Country",
    "Region",
    "City",
    "User Agent String",
    "Browser Name and Version",
    "OS Name and Version",
]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Audita plantillas y empates temporales."
    )

    parser.add_argument(
        "--reserved-folder",
        type=Path,
        default=DEFAULT_RESERVED_FOLDER,
        help=(
            "Carpeta con los cuatro escenarios reservados. "
            "Si no existe, se revisará solo desarrollo."
        ),
    )

    return parser.parse_args()


def heading(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo requerido:\n{path}"
        )


def same_value(left, right):
    """
    Compara valores respetando los nulos.

    Este control se usa para diagnóstico de procedencia, no para
    demostrar identidad criptográfica de las plantillas.
    """
    both_null = left.isna() & right.isna()
    both_present = left.notna() & right.notna()

    result = pd.Series(False, index=left.index)
    result.loc[both_null] = True

    result.loc[both_present] = (
        left.loc[both_present].astype(str)
        == right.loc[both_present].astype(str)
    )

    return result


def reconstruct_partitions(background):
    """
    Reproduce la partición del script 02 a partir de los cuantiles
    temporales de base_background.parquet.
    """
    timestamps = pd.to_datetime(
        background["Login Timestamp"],
        errors="coerce",
    )

    if timestamps.isna().any():
        raise ValueError(
            "El fondo contiene timestamps inválidos o nulos. "
            "No es seguro reconstruir las particiones."
        )

    q70, q85 = timestamps.quantile([0.70, 0.85]).tolist()

    split = pd.Series(
        "test",
        index=background.index,
        dtype="object",
    )

    split.loc[timestamps <= q85] = "validation"
    split.loc[timestamps <= q70] = "train"

    return timestamps, split, q70, q85


def check_development_templates(background, experimental):
    heading("1. PLANTILLAS DEL CONJUNTO DE DESARROLLO")

    required_background = {
        "Login Timestamp",
        "User ID",
    }

    required_experimental = {
        "Login Timestamp",
        "User ID",
        "dataset_split",
        "is_password_spray_event",
        "campaign_id",
        "campaign_start_at",
    }

    missing_background = sorted(
        required_background - set(background.columns)
    )
    missing_experimental = sorted(
        required_experimental - set(experimental.columns)
    )

    if missing_background:
        raise ValueError(
            "Faltan columnas en el fondo: "
            + ", ".join(missing_background)
        )

    if missing_experimental:
        raise ValueError(
            "Faltan columnas en el conjunto experimental: "
            + ", ".join(missing_experimental)
        )

    background = background.copy()
    experimental = experimental.copy()

    (
        background["Login Timestamp"],
        background["reconstructed_split"],
        q70,
        q85,
    ) = reconstruct_partitions(background)

    experimental["Login Timestamp"] = pd.to_datetime(
        experimental["Login Timestamp"],
        errors="coerce",
    )

    experimental["campaign_start_at"] = pd.to_datetime(
        experimental["campaign_start_at"],
        errors="coerce",
    )

    print(f"Corte temporal 70% reconstruido: {q70}")
    print(f"Corte temporal 85% reconstruido: {q85}")

    # El generador 02 conserva el orden de base_background.parquet
    # y selecciona la primera fila del usuario dentro de la partición.
    # No se ordena aquí para reproducir ese comportamiento.
    template_columns = [
        col
        for col in TEMPLATE_CHECK_COLUMNS
        if col in background.columns and col in experimental.columns
    ]

    selected_columns = (
        ["reconstructed_split", "User ID", "Login Timestamp"]
        + template_columns
    )

    if "index" in background.columns:
        selected_columns.append("index")

    templates = background[selected_columns].drop_duplicates(
        subset=["reconstructed_split", "User ID"],
        keep="first",
    )

    rename_map = {
        "reconstructed_split": "dataset_split",
        "Login Timestamp": "template_timestamp",
        "index": "template_original_index",
    }

    for col in template_columns:
        rename_map[col] = f"template__{col}"

    templates = templates.rename(columns=rename_map)

    attacks = experimental.loc[
        experimental["is_password_spray_event"] == 1
    ].copy()

    print(f"Eventos de ataque encontrados: {len(attacks):,}")
    print(
        "Campañas encontradas: "
        f"{attacks['campaign_id'].nunique():,}"
    )

    if attacks.empty:
        raise RuntimeError(
            "No hay eventos etiquetados como ataque."
        )

    if attacks["Login Timestamp"].isna().any():
        raise ValueError(
            "Hay ataques con timestamp inválido."
        )

    if attacks["campaign_start_at"].isna().any():
        raise ValueError(
            "Hay ataques sin inicio de campaña válido."
        )

    joined = attacks.merge(
        templates,
        on=["dataset_split", "User ID"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = joined["_merge"] != "both"

    print(
        "Ataques sin plantilla reconstruida: "
        f"{int(unmatched.sum()):,}"
    )

    matched = joined.loc[~unmatched].copy()

    if matched.empty:
        raise RuntimeError(
            "No se pudo reconstruir ninguna plantilla."
        )

    matched["template_after_start"] = (
        matched["template_timestamp"]
        > matched["campaign_start_at"]
    )

    matched["template_after_attack"] = (
        matched["template_timestamp"]
        > matched["Login Timestamp"]
    )

    matched["template_at_start"] = (
        matched["template_timestamp"]
        == matched["campaign_start_at"]
    )

    matched["template_at_attack"] = (
        matched["template_timestamp"]
        == matched["Login Timestamp"]
    )

    def print_count(label, mask):
        count = int(mask.sum())
        percentage = count / len(matched) * 100
        print(f"{label}: {count:,} ({percentage:.2f}%)")

    print_count(
        "Plantilla posterior al inicio de campaña",
        matched["template_after_start"],
    )

    print_count(
        "Plantilla posterior al evento de ataque",
        matched["template_after_attack"],
    )

    print_count(
        "Plantilla con timestamp igual al inicio",
        matched["template_at_start"],
    )

    print_count(
        "Plantilla con timestamp igual al ataque",
        matched["template_at_attack"],
    )

    print("\nResumen por partición:")

    summary = (
        matched.groupby("dataset_split", dropna=False)
        .agg(
            ataques=("User ID", "size"),
            posteriores_al_inicio=("template_after_start", "sum"),
            posteriores_al_ataque=("template_after_attack", "sum"),
            iguales_al_ataque=("template_at_attack", "sum"),
        )
        .sort_index()
    )

    summary["posteriores_ataque_pct"] = (
        summary["posteriores_al_ataque"]
        / summary["ataques"]
        * 100
    )

    print(summary.to_string(float_format=lambda x: f"{x:.2f}"))

    campaigns = (
        matched.groupby(
            ["dataset_split", "campaign_id"],
            dropna=False,
        )
        .agg(
            algun_evento_con_plantilla_futura=(
                "template_after_attack",
                "any",
            )
        )
    )

    print(
        "\nCampañas con al menos un evento cuya plantilla "
        "reconstruida es posterior al ataque: "
        f"{int(campaigns['algun_evento_con_plantilla_futura'].sum()):,}"
        f" / {len(campaigns):,}"
    )

    print("\nComprobación de atributos copiados:")

    if not template_columns:
        print(
            "No hay atributos disponibles para comparar. "
            "No puede verificarse la reconstrucción con este control."
        )

    mismatch_any = pd.Series(False, index=matched.index)

    for col in template_columns:
        equal = same_value(
            matched[col],
            matched[f"template__{col}"],
        )

        mismatch = ~equal
        mismatch_any |= mismatch

        print(f"- {col}: {int(mismatch.sum()):,} diferencias")

    if template_columns:
        print(
            "Ataques con al menos una diferencia en los atributos "
            f"comparados: {int(mismatch_any.sum()):,}"
        )

    print(
        "\nInterpretación: una plantilla posterior es un riesgo "
        "de información futura en la generación sintética; "
        "este diagnóstico no mide por sí solo su efecto en las métricas."
    )

    print(
        "Una coincidencia de atributos apoya la reconstrucción, "
        "pero no prueba que la fila reconstruida sea la única posible."
    )


def check_timestamp_ties(df, label):
    heading(f"EMPATES TEMPORALES: {label}")

    required = {
        "Login Timestamp",
        "IP Address",
        "is_password_spray_event",
    }

    missing = sorted(required - set(df.columns))

    if missing:
        raise ValueError(
            f"Faltan columnas para {label}: {missing}"
        )

    work = df[
        [
            "Login Timestamp",
            "IP Address",
            "is_password_spray_event",
        ]
    ].copy()

    work["Login Timestamp"] = pd.to_datetime(
        work["Login Timestamp"],
        errors="coerce",
    )

    invalid = (
        work["Login Timestamp"].isna()
        | work["IP Address"].isna()
    )

    print(
        "Eventos con timestamp o IP inválidos: "
        f"{int(invalid.sum()):,}"
    )

    work = work.loc[~invalid].copy()

    group_sizes = (
        work.groupby(
            ["IP Address", "Login Timestamp"],
            dropna=False,
        )
        .size()
    )

    tied_groups = group_sizes.loc[group_sizes > 1]

    tied_mask = work.duplicated(
        subset=["IP Address", "Login Timestamp"],
        keep=False,
    )

    tied_events = work.loc[tied_mask]

    print(f"Eventos examinados: {len(work):,}")
    print(f"Grupos IP/timestamp empatados: {len(tied_groups):,}")
    print(f"Eventos en esos grupos: {len(tied_events):,}")

    print(
        "Eventos de ataque en grupos empatados: "
        f"{int((tied_events['is_password_spray_event'] == 1).sum()):,}"
    )

    print(
        "Eventos de fondo en grupos empatados: "
        f"{int((tied_events['is_password_spray_event'] == 0).sum()):,}"
    )

    if len(tied_groups):
        print(
            "Tamaño máximo de un grupo empatado: "
            f"{int(tied_groups.max()):,}"
        )

    print(
        "Nota: contar empates no demuestra que cambien las "
        "características, predicciones o métricas."
    )


def load_columns_for_ties(path):
    return pd.read_parquet(
        path,
        columns=[
            "Login Timestamp",
            "IP Address",
            "is_password_spray_event",
        ],
    )


def main():
    args = parse_arguments()

    heading("AUDITORÍA TEMPORAL DEL PIPELINE")

    print("Modo: solo lectura")
    print("No se escribirán archivos.")
    print(f"Carpeta del proyecto: {BASE_DIR}")

    require_file(BACKGROUND_FILE)
    require_file(EXPERIMENTAL_FILE)

    print("\nCargando fondo de desarrollo...")
    background = pd.read_parquet(BACKGROUND_FILE)

    print("Cargando conjunto experimental...")
    experimental = pd.read_parquet(EXPERIMENTAL_FILE)

    check_development_templates(
        background,
        experimental,
    )

    check_timestamp_ties(
        experimental,
        "DESARROLLO",
    )

    reserved_folder = args.reserved_folder

    if not reserved_folder.is_absolute():
        reserved_folder = BASE_DIR / reserved_folder

    reserved_folder = reserved_folder.resolve()

    if not reserved_folder.is_dir():
        heading("ESCENARIOS RESERVADOS NO ENCONTRADOS")
        print(f"Carpeta revisada: {reserved_folder}")
        print(
            "La revisión de desarrollo terminó. "
            "Puedes indicar la carpeta correcta con --reserved-folder."
        )
    else:
        for scenario in SCENARIO_NAMES:
            path = reserved_folder / f"{scenario}.parquet"

            if not path.is_file():
                heading(f"ESCENARIO NO ENCONTRADO: {scenario}")
                print(path)
                continue

            print(f"\nCargando columnas de {scenario}...")

            scenario_df = load_columns_for_ties(path)

            check_timestamp_ties(
                scenario_df,
                scenario,
            )

            del scenario_df

    heading("AUDITORÍA TERMINADA")

    print(
        "No se modificaron archivos. "
        "Comparte toda la salida para interpretar los resultados."
    )


if __name__ == "__main__":
    main()