"""Utilidades comunes para el experimento de password spray.

Las funciones trabajan sobre un DataFrame ya ordenado por tiempo. Las
caracteristicas usan el evento actual y eventos anteriores; nunca eventos futuros.
"""
from __future__ import annotations

from collections import Counter, deque
import numpy as np
import pandas as pd

FEATURES = [
    "hour_of_day", "day_of_week", "is_weekend", "is_office_hours",
    "login_failed", "failed_attempts_ip_5min", "failed_attempts_ip_15min",
    "failed_attempts_ip_30min", "unique_users_per_ip_30min",
    "failure_rate_ip_30min", "success_ratio_ip_prior",
    "asn_failure_rate_prior", "time_since_last_attempt",
    "device_change_from_previous_attempt",
]


def _ip_window_features(group: pd.DataFrame) -> pd.DataFrame:
    """Calcula ventanas por IP sin mirar eventos posteriores."""
    ip_address = group.name
    group = group.sort_values("Login Timestamp").copy()
    # Pandas 3 no incluye la columna de agrupación en GroupBy.apply;
    # se reconstruye explícitamente para conservarla en la salida.
    group["IP Address"] = ip_address
    stamps = (group["Login Timestamp"].astype("datetime64[ns]").astype("int64").to_numpy()/ 1e9)
    users = group["User ID"].astype(str).to_numpy()
    failed = group["login_failed"].astype(int).to_numpy()
    n = len(group)
    f5 = np.zeros(n, dtype=np.int32)
    f15 = np.zeros(n, dtype=np.int32)
    f30 = np.zeros(n, dtype=np.int32)
    unique30 = np.zeros(n, dtype=np.int32)
    rate30 = np.zeros(n, dtype=np.float32)

    events = deque()  # (timestamp, user, failed)
    counts = Counter()
    for i, (ts, user, is_failed) in enumerate(zip(stamps, users, failed)):
        while events and events[0][0] < ts - 1800:
            _, old_user, _ = events.popleft()
            counts[old_user] -= 1
            if counts[old_user] == 0:
                del counts[old_user]
        events.append((ts, user, is_failed))
        counts[user] += 1
        window = list(events)
        f5[i] = sum(x[2] for x in window if x[0] >= ts - 300)
        f15[i] = sum(x[2] for x in window if x[0] >= ts - 900)
        f30[i] = sum(x[2] for x in window)
        unique30[i] = len(counts)
        rate30[i] = f30[i] / len(window)

    group["failed_attempts_ip_5min"] = f5
    group["failed_attempts_ip_15min"] = f15
    group["failed_attempts_ip_30min"] = f30
    group["unique_users_per_ip_30min"] = unique30
    group["failure_rate_ip_30min"] = rate30
    return group


def build_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Login Timestamp"] = pd.to_datetime(df["Login Timestamp"], errors="coerce")
    df = df.dropna(subset=["Login Timestamp", "IP Address", "User ID"]).sort_values(
        ["Login Timestamp", "index"], kind="mergesort"
    ).reset_index(drop=True)
    df["Login Successful"] = df["Login Successful"].astype(bool)
    df["login_failed"] = (~df["Login Successful"]).astype("int8")
    df["hour_of_day"] = df["Login Timestamp"].dt.hour.astype("int8")
    df["day_of_week"] = df["Login Timestamp"].dt.dayofweek.astype("int8")
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype("int8")
    df["is_office_hours"] = df["hour_of_day"].between(8, 18).astype("int8")

    # Cada grupo conserva su orden temporal original.
    df = df.groupby("IP Address", group_keys=False, sort=False).apply(
        _ip_window_features, include_groups=False
    ).reset_index(drop=True).sort_values(["Login Timestamp", "index"], kind="mergesort").reset_index(drop=True)

    # Agregados globales estrictamente anteriores al evento actual.
    ip_total_prior = df.groupby("IP Address").cumcount()
    ip_success_prior = df.groupby("IP Address")["Login Successful"].cumsum().shift(fill_value=0)
    # shift global no respeta grupos; se corrige con un acumulado por grupo desplazado.
    ip_success_prior = df.groupby("IP Address")["Login Successful"].transform(
        lambda s: s.astype(int).cumsum().shift(fill_value=0)
    )
    df["success_ratio_ip_prior"] = np.where(
        ip_total_prior > 0, ip_success_prior / ip_total_prior, 0.0
    ).astype("float32")

    asn_total_prior = df.groupby("ASN").cumcount()
    asn_failed_prior = df.groupby("ASN")["login_failed"].transform(
        lambda s: s.cumsum().shift(fill_value=0)
    )
    df["asn_failure_rate_prior"] = np.where(
        asn_total_prior > 0, asn_failed_prior / asn_total_prior, 0.0
    ).astype("float32")

    df["time_since_last_attempt"] = (
        df.groupby("User ID")["Login Timestamp"].diff().dt.total_seconds().fillna(-1)
        .clip(lower=-1, upper=60 * 60 * 24 * 30).astype("float32")
    )
    previous_device = df.groupby("User ID")["Device Type"].shift()
    df["device_change_from_previous_attempt"] = (
        previous_device.notna() & (previous_device.astype(str) != df["Device Type"].astype(str))
    ).astype("int8")
    return df


def baseline_password_spray_rule(df: pd.DataFrame) -> np.ndarray:
    """Regla reproducible: varios fallos contra varias cuentas desde un origen."""
    return (
        (df["failed_attempts_ip_30min"] >= 10)
        & (df["unique_users_per_ip_30min"] >= 10)
        & (df["failure_rate_ip_30min"] >= 0.80)
    ).astype(int).to_numpy()
