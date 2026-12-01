"""Inserta campañas sintéticas, trazables y separadas por partición temporal."""
from pathlib import Path
import numpy as np
import pandas as pd

INPUT = Path("data/processed/base_background.parquet")
OUTPUT = Path("data/processed/dataset_experimental.parquet")
CAMPAIGNS_OUTPUT = Path("data/processed/campaigns.csv")
SEED = 42
CAMPAIGNS = {"train": 210, "validation": 45, "test": 45}


def _split_from_timestamp(series: pd.Series) -> pd.Series:
    q70, q85 = series.quantile([0.70, 0.85]).tolist()
    return pd.Series(np.where(series <= q70, "train", np.where(series <= q85, "validation", "test")), index=series.index)


def main() -> None:
    rng = np.random.default_rng(SEED)
    base = pd.read_parquet(INPUT)
    base["Login Timestamp"] = pd.to_datetime(base["Login Timestamp"])
    base["dataset_split"] = _split_from_timestamp(base["Login Timestamp"])
    base["is_password_spray_event"] = 0
    base["campaign_id"] = pd.NA
    base["campaign_start_at"] = pd.NaT

    campaigns, events = [], []
    for split, count in CAMPAIGNS.items():
        partition = base.loc[base["dataset_split"] == split].copy()
        start_min = partition["Login Timestamp"].min() + pd.Timedelta(hours=2)
        start_max = partition["Login Timestamp"].max() - pd.Timedelta(hours=2)
        users = partition["User ID"].drop_duplicates().to_numpy()
        if len(users) < 100 or start_min >= start_max:
            raise RuntimeError(f"Partición {split} no tiene rango suficiente para simular campañas.")
        templates = partition.set_index("User ID", drop=False)

        for number in range(1, count + 1):
            campaign_id = f"PS-{split[:3].upper()}-{number:03d}"
            start = start_min + (start_max - start_min) * rng.random()
            target_count = int(rng.integers(20, 61))
            attempts_per_user = int(rng.integers(1, 3))
            interval_seconds = int(rng.integers(12, 31))
            source = f"simulated-password-spray-{split}-{number:03d}"
            targets = rng.choice(users, size=target_count, replace=False)
            position = 0
            for user in targets:
                row = templates.loc[user]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                for _ in range(attempts_per_user):
                    attack = row.copy()
                    attack["index"] = -1 * (len(events) + 1)
                    attack["Login Timestamp"] = start + pd.Timedelta(seconds=position * interval_seconds)
                    attack["IP Address"] = source
                    attack["Login Successful"] = False
                    attack["dataset_split"] = split
                    attack["is_password_spray_event"] = 1
                    attack["campaign_id"] = campaign_id
                    attack["campaign_start_at"] = start
                    events.append(attack)
                    position += 1
            campaigns.append({
                "campaign_id": campaign_id, "dataset_split": split,
                "campaign_start_at": start, "source_id": source,
                "target_users": target_count, "attempts_per_user": attempts_per_user,
                "interval_seconds": interval_seconds,
            })

    attacks = pd.DataFrame(events)
    experimental = pd.concat([base, attacks], ignore_index=True).sort_values(
        ["Login Timestamp", "index"], kind="mergesort"
    ).reset_index(drop=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    experimental.to_parquet(OUTPUT, index=False)
    pd.DataFrame(campaigns).to_csv(CAMPAIGNS_OUTPUT, index=False)
    print(f"Dataset experimental: {len(experimental):,} eventos")
    print(f"Eventos Password Spray: {int(experimental['is_password_spray_event'].sum()):,}")
    print(f"Campañas: {len(campaigns)} | detalle: {CAMPAIGNS_OUTPUT}")


if __name__ == "__main__":
    main()
