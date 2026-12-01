"""
Evaluación de escenarios reservados con modelos congelados.

Métodos:
- XGBoost sin históricos IP/ASN.
- XGBoost completo.
- Isolation Forest completo.
- Regla temporal.

Los primeros siete días se usan para construir historial, pero se
excluyen de las métricas.

No reentrena modelos.
No modifica escenarios ni modelos originales.
"""

from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import importlib.util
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
    baseline_password_spray_rule,
    build_causal_features,
)


BASE_DIR = Path(__file__).resolve().parent

ABLATION_FOLDER = (
    BASE_DIR
    / "reports"
    / "estudio_ablacion"
    / "ablacion_20261130_160553_922891"
)

ABLATION_FILE = (
    ABLATION_FOLDER / "modelos_ablacion.pkl"
)

PIPELINE_UTILS_FILE = BASE_DIR / "pipeline_utils.py"

OUTPUT_ROOT = (
    BASE_DIR
    / "reports"
    / "evaluacion_reservada"
)

SCENARIOS = [
    "A_rapido_exclusiva",
    "B_lento_exclusiva",
    "C_rapido_compartida",
    "D_lento_compartida",
]

WINDOW_FEATURES = [
    "failed_attempts_ip_5min",
    "failed_attempts_ip_15min",
    "failed_attempts_ip_30min",
    "unique_users_per_ip_30min",
    "failure_rate_ip_30min",
]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Evalúa los escenarios reservados con modelos congelados."
        )
    )

    parser.add_argument(
        "scenario_folder",
        help=(
            "Carpeta que contiene los cuatro escenarios "
            "y el informe de construcción."
        ),
    )

    return parser.parse_args()


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def load_scenario_report(folder):
    report_file = (
        folder / "informe_escenarios_reservados.json"
    )

    if not report_file.exists():
        raise FileNotFoundError(
            f"No se encontró: {report_file}"
        )

    with report_file.open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    return report, report_file


def find_approved_audit(folder):
    """
    Busca una auditoría aprobada en una subcarpeta auditoria_*.

    Se vuelven a verificar los hashes de los escenarios por separado.
    """
    audit_files = sorted(
        folder.glob("auditoria_*/informe_auditoria.json")
    )

    for audit_file in reversed(audit_files):
        with audit_file.open(
            "r",
            encoding="utf-8",
        ) as file:
            audit = json.load(file)

        if (
            audit.get("status") == "APROBADA"
            and not audit.get("errors")
        ):
            return audit_file

    raise RuntimeError(
        "No se encontró una auditoría aprobada. "
        "Ejecuta y revisa primero el paso 27."
    )


def verify_scenario_files(folder, report):
    verified = {}

    for scenario_name in SCENARIOS:
        info = report["scenarios"][scenario_name]
        file_path = folder / info["file"]

        if not file_path.exists():
            raise FileNotFoundError(
                f"No se encontró: {file_path}"
            )

        actual_hash = sha256_file(file_path)
        expected_hash = info["sha256"]

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"El hash de {scenario_name} no coincide "
                "con el informe de construcción."
            )

        verified[scenario_name] = {
            "path": str(file_path),
            "sha256": actual_hash,
        }

    manifest_path = (
        folder / report["files"]["campaign_manifest"]
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No se encontró: {manifest_path}"
        )

    manifest_hash = sha256_file(manifest_path)

    if manifest_hash != report["files"]["campaign_manifest_sha256"]:
        raise RuntimeError(
            "El hash del manifiesto de campañas no coincide."
        )

    return verified, manifest_path, manifest_hash


def load_frozen_models():
    if not ABLATION_FILE.exists():
        raise FileNotFoundError(
            f"No se encontraron los modelos: {ABLATION_FILE}"
        )

    models = joblib.load(ABLATION_FILE)

    required = {
        "completa",
        "sin_historicos_ip_asn",
    }

    missing = required - set(models)

    if missing:
        raise ValueError(
            f"Faltan variantes de ablación: {sorted(missing)}"
        )

    candidate = models["sin_historicos_ip_asn"]["XGBoost"]
    complete = models["completa"]["XGBoost"]
    isolation = models["completa"]["IsolationForest"]

    # Comprobación de las configuraciones acordadas.
    if not np.isclose(
        float(candidate["threshold"]),
        0.54,
        atol=1e-8,
    ):
        raise RuntimeError(
            "El umbral del XGBoost candidato no coincide con 0.54."
        )

    if not np.isclose(
        float(complete["threshold"]),
        0.65,
        atol=1e-8,
    ):
        raise RuntimeError(
            "El umbral del XGBoost completo no coincide con 0.65."
        )

    if not np.isclose(
        float(isolation["threshold"]),
        0.6949799757017654,
        atol=1e-8,
    ):
        raise RuntimeError(
            "El umbral de Isolation Forest no coincide "
            "con el registrado previamente."
        )

    return {
        "XGBoost_sin_historicos": candidate,
        "XGBoost_completo": complete,
        "IsolationForest_completo": isolation,
    }


def check_window_sample(features):
    """
    Recalcula independientemente una muestra de ventanas por IP.

    Selecciona hasta dos eventos de ataque por campaña que no
    comparten timestamp con otro evento de la misma IP.

    Esto no verifica exhaustivamente todo el dataset.
    """
    required = {
        "index",
        "Login Timestamp",
        "IP Address",
        "User ID",
        "login_failed",
        "campaign_id",
        "is_password_spray_event",
        *WINDOW_FEATURES,
    }

    missing = required - set(features.columns)

    if missing:
        raise ValueError(
            "Faltan columnas para revisar las ventanas: "
            f"{sorted(missing)}"
        )

    attacks = features.loc[
        features["is_password_spray_event"] == 1
    ].copy()

    if attacks.empty:
        raise RuntimeError(
            "No hay ataques para la comprobación de ventanas."
        )

    attack_ips = attacks["IP Address"].dropna().unique()

    subset = features.loc[
        features["IP Address"].isin(attack_ips)
    ].copy()

    checked = 0
    skipped_ties = 0
    differences = {
        name: 0
        for name in WINDOW_FEATURES
    }

    for _, group in subset.groupby(
        "IP Address",
        sort=False,
    ):
        group = group.sort_values(
            ["Login Timestamp", "index"],
            kind="mergesort",
        ).reset_index(drop=True)

        group["Login Timestamp"] = pd.to_datetime(
            group["Login Timestamp"]
        )

        tied = group["Login Timestamp"].duplicated(
            keep=False
        )

        candidate_positions = np.flatnonzero(
            (
                group["is_password_spray_event"].to_numpy()
                == 1
            )
            & ~tied.to_numpy()
        )

        skipped_ties += int(
            (
                (group["is_password_spray_event"] == 1)
                & tied
            ).sum()
        )

        # Revisamos como máximo dos ataques por fuente.
        for position in candidate_positions[:2]:
            current_time = group.loc[
                position,
                "Login Timestamp",
            ]

            timestamps = group["Login Timestamp"]

            w5 = (
                (timestamps >= current_time - pd.Timedelta(minutes=5))
                & (timestamps <= current_time)
            )

            w15 = (
                (timestamps >= current_time - pd.Timedelta(minutes=15))
                & (timestamps <= current_time)
            )

            w30 = (
                (timestamps >= current_time - pd.Timedelta(minutes=30))
                & (timestamps <= current_time)
            )

            failures = pd.to_numeric(
                group["login_failed"],
                errors="raise",
            )

            expected = {
                "failed_attempts_ip_5min": float(
                    failures.loc[w5].sum()
                ),
                "failed_attempts_ip_15min": float(
                    failures.loc[w15].sum()
                ),
                "failed_attempts_ip_30min": float(
                    failures.loc[w30].sum()
                ),
                "unique_users_per_ip_30min": float(
                    group.loc[w30, "User ID"]
                    .astype(str)
                    .nunique()
                ),
                "failure_rate_ip_30min": float(
                    failures.loc[w30].mean()
                ),
            }

            for column, expected_value in expected.items():
                actual = float(
                    group.loc[position, column]
                )

                if not np.isclose(
                    actual,
                    expected_value,
                    rtol=1e-5,
                    atol=1e-6,
                ):
                    differences[column] += 1

            checked += 1

    if checked == 0:
        raise RuntimeError(
            "No se pudieron comprobar ventanas: "
            "todos los eventos candidatos tuvieron empates "
            "o no había eventos válidos."
        )

    if any(differences.values()):
        raise RuntimeError(
            "La revisión muestral encontró diferencias en ventanas: "
            f"{differences}. No se evaluarán los modelos."
        )

    return {
        "attack_events_checked": int(checked),
        "attack_events_skipped_due_to_timestamp_ties": int(
            skipped_ties
        ),
        "differences": differences,
    }


def event_metrics(y_true, prediction):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        prediction,
        labels=[0, 1],
    ).ravel()

    return {
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "precision": float(
            precision_score(
                y_true,
                prediction,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                prediction,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                prediction,
                zero_division=0,
            )
        ),
        "fpr": (
            float(fp / (fp + tn))
            if (fp + tn)
            else 0.0
        ),
    }


def campaign_metrics(evaluation, prediction):
    frame = evaluation[
        [
            "campaign_id",
            "campaign_start_at",
            "Login Timestamp",
        ]
    ].copy().reset_index(drop=True)

    frame["prediction"] = prediction

    frame = frame.loc[
        frame["campaign_id"].notna()
    ].copy()

    rows = []

    for campaign_id, group in frame.groupby(
        "campaign_id",
        sort=True,
    ):
        alerts = group.loc[
            group["prediction"] == 1
        ]

        if alerts.empty:
            detected = False
            latency = None
        else:
            detected = True

            start = pd.Timestamp(
                group["campaign_start_at"].iloc[0]
            )

            first_alert = pd.Timestamp(
                alerts["Login Timestamp"].min()
            )

            latency = float(
                (first_alert - start).total_seconds()
            )

        rows.append(
            {
                "campaign_id": str(campaign_id),
                "detected": detected,
                "latency_seconds": latency,
            }
        )

    result = pd.DataFrame(rows)

    detected_rows = result.loc[
        result["detected"]
    ]

    stats = {
        "campaigns_total": int(len(result)),
        "campaigns_detected": int(
            result["detected"].sum()
        ),
        "campaign_detection_rate": (
            float(result["detected"].mean())
            if len(result)
            else 0.0
        ),
        "mean_latency_seconds": (
            float(
                detected_rows["latency_seconds"].mean()
            )
            if not detected_rows.empty
            else None
        ),
        "median_latency_seconds": (
            float(
                detected_rows["latency_seconds"].median()
            )
            if not detected_rows.empty
            else None
        ),
    }

    return result, stats


def paired_latency_comparison(first, second):
    """
    Compara latencias solo en campañas detectadas por ambos.
    """
    joined = first.merge(
        second,
        on="campaign_id",
        suffixes=("_first", "_second"),
        how="inner",
        validate="one_to_one",
    )

    common = joined.loc[
        joined["detected_first"]
        & joined["detected_second"]
    ].copy()

    return {
        "campaigns_in_both_files": int(len(joined)),
        "detected_by_both": int(len(common)),
        "detected_only_by_first": int(
            (
                joined["detected_first"]
                & ~joined["detected_second"]
            ).sum()
        ),
        "detected_only_by_second": int(
            (
                ~joined["detected_first"]
                & joined["detected_second"]
            ).sum()
        ),
        "detected_by_neither": int(
            (
                ~joined["detected_first"]
                & ~joined["detected_second"]
            ).sum()
        ),
        "mean_first_seconds_common": (
            float(
                common["latency_seconds_first"].mean()
            )
            if not common.empty
            else None
        ),
        "mean_second_seconds_common": (
            float(
                common["latency_seconds_second"].mean()
            )
            if not common.empty
            else None
        ),
    }


def evaluate_scenario(
    scenario_name,
    file_path,
    warmup_end,
    models,
    output_dir,
):
    print()
    print("=" * 72)
    print(f"ESCENARIO: {scenario_name}")
    print("=" * 72)

    df = pd.read_parquet(file_path)

    if str(df["Login Successful"].dtype) not in [
        "bool",
        "boolean",
    ]:
        raise TypeError(
            "Login Successful no es booleano."
        )

    if df["Login Successful"].isna().any():
        raise ValueError(
            "Hay valores nulos en Login Successful."
        )

    print("Calculando características causales...")

    features = build_causal_features(df)

    if len(features) != len(df):
        raise RuntimeError(
            "El cálculo de características cambió la cantidad "
            "de eventos. Revisar antes de continuar."
        )

    window_check = check_window_sample(features)

    print(
        "Ventanas revisadas sin diferencias en "
        f"{window_check['attack_events_checked']} eventos."
    )

    features["Login Timestamp"] = pd.to_datetime(
        features["Login Timestamp"]
    )

    # El historial se usa para generar features, pero no se evalúa.
    evaluation = (
        features.loc[
            features["Login Timestamp"] >= warmup_end
        ]
        .sort_values(
            ["Login Timestamp", "index"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    y_true = (
        evaluation["is_password_spray_event"]
        .astype(int)
        .to_numpy()
    )

    background_count = int((y_true == 0).sum())
    attack_count = int((y_true == 1).sum())

    if attack_count != 1242:
        raise RuntimeError(
            "La cantidad evaluada de ataques no coincide con 1,242."
        )

    if evaluation["campaign_id"].nunique() != 25:
        raise RuntimeError(
            "La cantidad evaluada de campañas no coincide con 25."
        )

    print(
        f"Eventos evaluados: {len(evaluation):,} | "
        f"Fondo: {background_count:,} | "
        f"Ataques: {attack_count:,}"
    )

    results = {}
    campaign_outputs = {}

    for method_name, entry in models.items():
        print(f"Evaluando {method_name}...")

        model = entry["model"]
        feature_names = entry["features"]
        threshold = float(entry["threshold"])

        missing = sorted(
            set(feature_names) - set(evaluation.columns)
        )

        if missing:
            raise ValueError(
                f"Faltan características para {method_name}: "
                f"{missing}"
            )

        X = (
            evaluation[feature_names]
            .replace([np.inf, -np.inf], 0)
            .fillna(0)
            .astype("float32")
        )

        if method_name.startswith("XGBoost"):
            scores = model.predict_proba(X)[:, 1]
        else:
            scores = -model.score_samples(X)

        prediction = (scores >= threshold).astype(int)

        event_result = event_metrics(
            y_true,
            prediction,
        )

        latency, campaign_result = campaign_metrics(
            evaluation,
            prediction,
        )

        results[method_name] = {
            "threshold": threshold,
            **event_result,
            **campaign_result,
        }

        campaign_outputs[method_name] = latency

        latency.to_csv(
            output_dir
            / f"{scenario_name}_{method_name}_campanas.csv",
            index=False,
        )

    print("Evaluando regla temporal...")

    rule_prediction = baseline_password_spray_rule(
        evaluation
    )

    rule_event_result = event_metrics(
        y_true,
        rule_prediction,
    )

    rule_latency, rule_campaign_result = campaign_metrics(
        evaluation,
        rule_prediction,
    )

    results["Regla_temporal"] = {
        "threshold": None,
        **rule_event_result,
        **rule_campaign_result,
    }

    campaign_outputs["Regla_temporal"] = rule_latency

    rule_latency.to_csv(
        output_dir
        / f"{scenario_name}_Regla_temporal_campanas.csv",
        index=False,
    )

    # Comparaciones emparejadas del candidato con los otros métodos.
    candidate = campaign_outputs[
        "XGBoost_sin_historicos"
    ]

    paired = {}

    for other in [
        "XGBoost_completo",
        "IsolationForest_completo",
        "Regla_temporal",
    ]:
        paired[
            f"XGBoost_sin_historicos_vs_{other}"
        ] = paired_latency_comparison(
            candidate,
            campaign_outputs[other],
        )

    return {
        "evaluated_events": int(len(evaluation)),
        "evaluated_background_events": background_count,
        "evaluated_attack_events": attack_count,
        "warmup_excluded_events": int(
            len(features) - len(evaluation)
        ),
        "window_sample_check": window_check,
        "results": results,
        "paired_latency_comparisons": paired,
    }


def main():
    args = parse_arguments()

    scenario_folder = Path(args.scenario_folder)

    if not scenario_folder.is_absolute():
        scenario_folder = BASE_DIR / scenario_folder

    scenario_folder = scenario_folder.resolve()

    if not scenario_folder.exists():
        raise FileNotFoundError(
            f"No se encontró la carpeta: {scenario_folder}"
        )

    report, report_file = load_scenario_report(
        scenario_folder
    )

    audit_file = find_approved_audit(
        scenario_folder
    )

    print("Verificando hashes de escenarios y manifiesto...")

    verified_files, manifest_path, manifest_hash = (
        verify_scenario_files(
            scenario_folder,
            report,
        )
    )

    models = load_frozen_models()

    warmup_end = pd.Timestamp(
        report["protocol"]["warmup_end"]
    )

    output_timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_ROOT
        / f"resultados_{output_timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # Se registra el protocolo antes de calcular predicciones.
    protocol = {
        "evaluation_name": "escenarios_reservados",
        "scenario_folder": str(scenario_folder),
        "warmup_end": str(warmup_end),
        "scenario_report_sha256": sha256_file(report_file),
        "approved_audit_sha256": sha256_file(audit_file),
        "campaign_manifest_sha256": manifest_hash,
        "pipeline_utils_sha256": sha256_file(
            PIPELINE_UTILS_FILE
        ),
        "evaluation_script_sha256": sha256_file(
            Path(__file__).resolve()
        ),
        "models_file": str(ABLATION_FILE),
        "models_file_sha256": sha256_file(ABLATION_FILE),
        "scenario_files": verified_files,
        "methods": {
            name: {
                "threshold": float(entry["threshold"]),
                "features": entry["features"],
            }
            for name, entry in models.items()
        },
        "baseline": {
            "name": "Regla_temporal",
            "definition": (
                "failed_attempts_ip_30min >= 10; "
                "unique_users_per_ip_30min >= 10; "
                "failure_rate_ip_30min >= 0.80"
            ),
        },
        "limitations": [
            (
                "Los escenarios son simulados y proceden "
                "del mismo dataset sintético."
            ),
            (
                "Las mismas 25 campañas se evalúan en "
                "cuatro condiciones emparejadas."
            ),
            (
                "El candidato fue seleccionado a partir "
                "de resultados exploratorios previos."
            ),
            (
                "La latencia no incluye retrasos operativos "
                "de ingesta, procesamiento o notificación."
            ),
        ],
    }

    with (
        output_dir / "protocolo_evaluacion.json"
    ).open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            protocol,
            file,
            ensure_ascii=False,
            indent=2,
        )

    all_results = {}
    table_rows = []

    for scenario_name in SCENARIOS:
        scenario_path = Path(
            verified_files[scenario_name]["path"]
        )

        scenario_result = evaluate_scenario(
            scenario_name=scenario_name,
            file_path=scenario_path,
            warmup_end=warmup_end,
            models=models,
            output_dir=output_dir,
        )

        all_results[scenario_name] = scenario_result

        for method_name, metrics in scenario_result[
            "results"
        ].items():
            table_rows.append(
                {
                    "scenario": scenario_name,
                    "method": method_name,
                    "evaluated_background_events": (
                        scenario_result[
                            "evaluated_background_events"
                        ]
                    ),
                    "evaluated_attack_events": (
                        scenario_result[
                            "evaluated_attack_events"
                        ]
                    ),
                    **metrics,
                }
            )

        # Guarda el avance después de cada escenario.
        pd.DataFrame(table_rows).to_csv(
            output_dir / "resultados_por_escenario.csv",
            index=False,
        )

    summary = {
        "protocol_file": "protocolo_evaluacion.json",
        "scenarios": all_results,
    }

    with (
        output_dir / "resumen_evaluacion_reservada.json"
    ).open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 72)
    print("EVALUACIÓN TERMINADA")
    print("=" * 72)

    print(
        pd.DataFrame(table_rows).to_string(
            index=False
        )
    )

    print()
    print(f"Resultados guardados en: {output_dir}")
    print(
        "Los escenarios y modelos originales "
        "no fueron modificados."
    )


if __name__ == "__main__":
    main()