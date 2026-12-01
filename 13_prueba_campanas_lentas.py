"""
Prueba adicional: campañas password spray más lentas.

Objetivo:
    Evaluar los modelos existentes sobre campañas simuladas cuyo
    intervalo entre intentos es mayor al usado durante entrenamiento.

Características:
    - No reentrena modelos.
    - No modifica los umbrales existentes.
    - Conserva intactos los archivos originales.
    - Sustituye únicamente los ataques de la partición test en memoria.
    - Guarda resultados en una carpeta nueva e independiente.

Escenario:
    - 45 campañas.
    - 20 usuarios por campaña.
    - Un intento fallido por usuario.
    - Intervalo constante por campaña, elegido entre 90 y 180 segundos.
"""

from pathlib import Path
from datetime import datetime
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from pipeline_utils import (
    FEATURES,
    baseline_password_spray_rule,
    build_causal_features,
)


BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = (
    BASE_DIR / "data" / "processed" / "dataset_experimental.parquet"
)

MODELS_FILE = BASE_DIR / "artifacts" / "modelos_entrenados.pkl"
SCALER_FILE = BASE_DIR / "artifacts" / "scaler.pkl"
THRESHOLDS_FILE = BASE_DIR / "reports" / "resumen_resultados.json"

OUTPUT_ROOT = BASE_DIR / "reports" / "pruebas_adicionales"

SEED = 2026
CAMPAIGN_COUNT = 45
USERS_PER_CAMPAIGN = 20
MIN_INTERVAL_SECONDS = 90
MAX_INTERVAL_SECONDS = 180


def check_files():
    required = [
        DATASET_FILE,
        MODELS_FILE,
        SCALER_FILE,
        THRESHOLDS_FILE,
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "No se encontraron estos archivos necesarios:\n"
            + "\n".join(missing)
        )


def create_output_dir():
    """
    Crea una carpeta única. No reemplaza resultados anteriores.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_ROOT / f"campanas_lentas_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def load_current_experiment():
    print("Cargando dataset experimental actual...")

    df = pd.read_parquet(DATASET_FILE)

    required_columns = {
        "index",
        "Login Timestamp",
        "User ID",
        "IP Address",
        "Login Successful",
        "dataset_split",
        "is_password_spray_event",
        "campaign_id",
        "campaign_start_at",
    }

    missing = sorted(required_columns - set(df.columns))

    if missing:
        raise ValueError(
            "Faltan columnas en el dataset:\n"
            + "\n".join(f"- {name}" for name in missing)
        )

    df["Login Timestamp"] = pd.to_datetime(
        df["Login Timestamp"],
        errors="coerce",
    )

    if df["Login Timestamp"].isna().any():
        raise ValueError(
            "El dataset contiene marcas de tiempo inválidas."
        )

    return df


def prepare_background(df):
    """
    Conserva todo entrenamiento y validación, y el fondo de test.

    Retira del nuevo escenario los ataques originales de test.
    La operación se realiza solo en memoria.
    """
    original_test_attacks = (
        (df["dataset_split"] == "test")
        & (df["is_password_spray_event"] == 1)
    )

    removed_count = int(original_test_attacks.sum())

    scenario = df.loc[~original_test_attacks].copy()

    test_background = scenario.loc[
        (scenario["dataset_split"] == "test")
        & (scenario["is_password_spray_event"] == 0)
    ].copy()

    if test_background.empty:
        raise RuntimeError("No se encontró tráfico de fondo en test.")

    print(
        "Ataques originales de test retirados del escenario en memoria: "
        f"{removed_count:,}"
    )
    print(f"Eventos de fondo de test: {len(test_background):,}")

    return scenario, test_background


def generate_slow_campaigns(scenario, test_background, rng):
    """
    Genera campañas lentas usando únicamente perfiles de usuarios
    observados antes del inicio de cada campaña.

    El identificador de fuente es sintético y único por campaña.
    """
    print("Generando campañas lentas...")

    test_background = test_background.sort_values(
        ["Login Timestamp", "index"],
        kind="mergesort",
    ).reset_index(drop=True)

    test_min = test_background["Login Timestamp"].min()
    test_max = test_background["Login Timestamp"].max()

    max_duration = pd.Timedelta(
        seconds=(USERS_PER_CAMPAIGN - 1) * MAX_INTERVAL_SECONDS
    )

    # Se dejan márgenes para generar campañas dentro de test.
    start_min = test_min + pd.Timedelta(hours=2)
    start_max = test_max - max_duration - pd.Timedelta(hours=2)

    if start_min >= start_max:
        raise RuntimeError(
            "La partición test no tiene un intervalo suficientemente "
            "amplio para generar las campañas lentas."
        )

    # Para cada usuario se conserva su primera fila observada en test.
    # Una plantilla solo se usa si su timestamp es anterior a la campaña.
    user_templates = (
        test_background.drop_duplicates(subset=["User ID"], keep="first")
        .sort_values("Login Timestamp", kind="mergesort")
        .reset_index(drop=True)
    )

    if len(user_templates) < USERS_PER_CAMPAIGN:
        raise RuntimeError(
            "No hay suficientes usuarios únicos para simular campañas."
        )

    # Evita colisionar con índices negativos ya utilizados.
    existing_min = int(pd.to_numeric(scenario["index"]).min())
    next_index = min(existing_min, 0) - 1

    events = []
    campaigns = []

    for number in range(1, CAMPAIGN_COUNT + 1):
        # Genera el inicio dentro del periodo de prueba.
        fraction = float(rng.random())
        start = start_min + (start_max - start_min) * fraction

        interval = int(
            rng.integers(
                MIN_INTERVAL_SECONDS,
                MAX_INTERVAL_SECONDS + 1,
            )
        )

        eligible = user_templates.loc[
            user_templates["Login Timestamp"] < start
        ]

        if len(eligible) < USERS_PER_CAMPAIGN:
            raise RuntimeError(
                f"La campaña {number} no tiene suficientes usuarios "
                "observados antes de su inicio."
            )

        selected_positions = rng.choice(
            len(eligible),
            size=USERS_PER_CAMPAIGN,
            replace=False,
        )

        selected_users = eligible.iloc[selected_positions]

        campaign_id = f"PS-SLOW-TEST-{number:03d}"
        source_id = f"simulated-slow-spray-test-{number:03d}"

        for position, (_, template) in enumerate(
            selected_users.iterrows()
        ):
            attack = template.copy()

            attack["index"] = next_index
            next_index -= 1

            attack["Login Timestamp"] = start + pd.Timedelta(
                seconds=position * interval
            )
            attack["IP Address"] = source_id
            attack["Login Successful"] = False
            attack["dataset_split"] = "test"
            attack["is_password_spray_event"] = 1
            attack["campaign_id"] = campaign_id
            attack["campaign_start_at"] = start

            events.append(attack)

        campaigns.append(
            {
                "campaign_id": campaign_id,
                "campaign_start_at": start,
                "source_id": source_id,
                "target_users": USERS_PER_CAMPAIGN,
                "attempts_per_user": 1,
                "interval_seconds": interval,
                "duration_seconds": (
                    (USERS_PER_CAMPAIGN - 1) * interval
                ),
            }
        )

    attacks = pd.DataFrame(events)

    if len(attacks) != CAMPAIGN_COUNT * USERS_PER_CAMPAIGN:
        raise RuntimeError(
            "La cantidad de ataques generados no coincide con lo esperado."
        )

    combined = pd.concat(
        [scenario, attacks],
        ignore_index=True,
    ).sort_values(
        ["Login Timestamp", "index"],
        kind="mergesort",
    ).reset_index(drop=True)

    return combined, pd.DataFrame(campaigns)


def calculate_metrics(y_true, predictions):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
    }


def calculate_campaign_latency(test, predictions):
    """
    Calcula la latencia usando campaign_id como etiqueta experimental.

    El promedio y la mediana consideran únicamente campañas detectadas.
    """
    frame = test[
        ["campaign_id", "campaign_start_at", "Login Timestamp"]
    ].copy()

    frame["prediction"] = predictions

    frame = frame.loc[frame["campaign_id"].notna()].copy()

    rows = []

    for campaign_id, group in frame.groupby("campaign_id"):
        alerts = group.loc[group["prediction"] == 1]

        start = pd.to_datetime(
            group["campaign_start_at"].iloc[0]
        )

        if alerts.empty:
            detected = False
            latency = None
        else:
            detected = True
            first_alert = alerts["Login Timestamp"].min()
            latency = float(
                (first_alert - start).total_seconds()
            )

        rows.append(
            {
                "campaign_id": campaign_id,
                "detected": detected,
                "latency_seconds": latency,
            }
        )

    latency_df = pd.DataFrame(rows)

    detected_rows = latency_df.loc[latency_df["detected"]]

    stats = {
        "campaigns_total": int(len(latency_df)),
        "campaigns_detected": int(latency_df["detected"].sum()),
        "campaign_detection_rate": float(
            latency_df["detected"].mean()
        ),
        "mean_latency_seconds": (
            float(detected_rows["latency_seconds"].mean())
            if not detected_rows.empty
            else None
        ),
        "median_latency_seconds": (
            float(detected_rows["latency_seconds"].median())
            if not detected_rows.empty
            else None
        ),
    }

    return latency_df, stats


def evaluate(test, output_dir):
    print("Cargando modelos y umbrales existentes...")

    models = joblib.load(MODELS_FILE)
    scaler = joblib.load(SCALER_FILE)

    with THRESHOLDS_FILE.open("r", encoding="utf-8") as file:
        previous_results = json.load(file)

    missing_features = sorted(set(FEATURES) - set(test.columns))

    if missing_features:
        raise ValueError(
            "Faltan características:\n"
            + "\n".join(missing_features)
        )

    test = test.copy()

    # Se replica el tratamiento numérico del preprocesamiento.
    test.loc[:, FEATURES] = (
        test[FEATURES]
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
    )

    X_test = test[FEATURES].astype("float32")
    X_test_scaled = scaler.transform(X_test)
    y_test = test["is_password_spray_event"].astype(int).to_numpy()

    rows = []
    details = {}

    supervised = [
        ("XGBoost", X_test),
        ("RandomForest", X_test),
        ("LogisticRegression", X_test_scaled),
    ]

    for name, model_input in supervised:
        print(f"Evaluando {name}...")

        model = models[name]["model"]
        threshold = float(previous_results[name]["threshold"])

        scores = model.predict_proba(model_input)[:, 1]
        predictions = (scores >= threshold).astype(int)

        values = calculate_metrics(y_test, predictions)
        latency, campaign_stats = calculate_campaign_latency(
            test,
            predictions,
        )

        latency.to_csv(
            output_dir / f"latencia_{name}.csv",
            index=False,
        )

        result = {
            "model": name,
            "threshold": threshold,
            **values,
            **campaign_stats,
        }

        rows.append(result)
        details[name] = result

    print("Evaluando Isolation Forest...")

    iso = models["IsolationForest"]["model"]
    iso_threshold = float(
        previous_results["IsolationForest"]["threshold"]
    )

    iso_scores = -iso.score_samples(X_test)
    iso_predictions = (iso_scores >= iso_threshold).astype(int)

    iso_values = calculate_metrics(y_test, iso_predictions)
    iso_latency, iso_campaign_stats = calculate_campaign_latency(
        test,
        iso_predictions,
    )

    iso_latency.to_csv(
        output_dir / "latencia_IsolationForest.csv",
        index=False,
    )

    iso_result = {
        "model": "IsolationForest",
        "threshold": iso_threshold,
        **iso_values,
        **iso_campaign_stats,
    }

    rows.append(iso_result)
    details["IsolationForest"] = iso_result

    print("Evaluando regla temporal...")

    baseline_predictions = baseline_password_spray_rule(test)

    baseline_values = calculate_metrics(
        y_test,
        baseline_predictions,
    )

    baseline_latency, baseline_campaign_stats = (
        calculate_campaign_latency(test, baseline_predictions)
    )

    baseline_latency.to_csv(
        output_dir / "latencia_regla_temporal.csv",
        index=False,
    )

    baseline_result = {
        "model": "Regla temporal",
        "threshold": None,
        **baseline_values,
        **baseline_campaign_stats,
    }

    rows.append(baseline_result)
    details["Regla temporal"] = baseline_result

    results_table = pd.DataFrame(rows)

    results_table.to_csv(
        output_dir / "resultados_campanas_lentas.csv",
        index=False,
    )

    with (output_dir / "resumen_campanas_lentas.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            details,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return results_table


def main():
    check_files()
    output_dir = create_output_dir()
    rng = np.random.default_rng(SEED)

    original = load_current_experiment()
    scenario, test_background = prepare_background(original)

    combined, campaigns = generate_slow_campaigns(
        scenario,
        test_background,
        rng,
    )

    campaigns.to_csv(
        output_dir / "campanas_lentas_generadas.csv",
        index=False,
    )

    print(
        f"Escenario construido: {len(combined):,} eventos. "
        "Calculando características causales..."
    )
    print(
        "Este paso puede tardar varios minutos, igual que el paso 03."
    )

    features = build_causal_features(combined)

    test = features.loc[
        features["dataset_split"] == "test"
    ].copy()

    test = test.sort_values(
        "Login Timestamp",
        kind="mergesort",
    ).reset_index(drop=True)

    attack_count = int(test["is_password_spray_event"].sum())
    campaign_count = int(test["campaign_id"].nunique())

    print(f"Eventos totales en test: {len(test):,}")
    print(f"Eventos de ataque lento: {attack_count:,}")
    print(f"Campañas lentas: {campaign_count:,}")

    if attack_count != CAMPAIGN_COUNT * USERS_PER_CAMPAIGN:
        raise RuntimeError(
            "La cantidad final de eventos de ataque no coincide "
            "con la configuración esperada."
        )

    if campaign_count != CAMPAIGN_COUNT:
        raise RuntimeError(
            "La cantidad final de campañas no coincide "
            "con la configuración esperada."
        )

    results = evaluate(test, output_dir)

    print()
    print("RESULTADOS DE LA PRUEBA")
    print(results.to_string(index=False))

    print()
    print("Resultados guardados en:")
    print(output_dir)

    print()
    print(
        "Los modelos, datasets y reportes originales "
        "no fueron reemplazados."
    )


if __name__ == "__main__":
    main()