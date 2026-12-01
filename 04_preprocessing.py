from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from pipeline_utils import FEATURES

INPUT = Path("data/processed/dataset_features.parquet")
OUT = Path("artifacts")
TARGET = "is_password_spray_event"
METADATA = ["Login Timestamp", "IP Address", "User ID", "campaign_id", "campaign_start_at", "dataset_split"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(INPUT).sort_values("Login Timestamp", kind="mergesort")
    df[FEATURES] = df[FEATURES].replace([float("inf"), float("-inf")], 0).fillna(0)
    train = df.loc[df.dataset_split == "train"].copy()
    validation = df.loc[df.dataset_split == "validation"].copy()
    test = df.loc[df.dataset_split == "test"].copy()
    if not all(len(x) for x in [train, validation, test]):
        raise RuntimeError("Falta al menos una partición; ejecute los pasos 01–03.")

    scaler = StandardScaler().fit(train[FEATURES])
    payload = {
        "X_train": train[FEATURES].astype("float32"), "y_train": train[TARGET].astype("int8"),
        "X_val": validation[FEATURES].astype("float32"), "y_val": validation[TARGET].astype("int8"),
        "X_test": test[FEATURES].astype("float32"), "y_test": test[TARGET].astype("int8"),
        "X_train_scaled": scaler.transform(train[FEATURES]),
        "X_val_scaled": scaler.transform(validation[FEATURES]),
        "X_test_scaled": scaler.transform(test[FEATURES]),
    }
    joblib.dump(payload, OUT / "data_splits.pkl", compress=3)
    joblib.dump(scaler, OUT / "scaler.pkl")
    joblib.dump(FEATURES, OUT / "features_list.pkl")
    test[METADATA + [TARGET] + FEATURES].to_parquet(OUT / "test_metadata.parquet", index=False)
    validation[METADATA + [TARGET] + FEATURES].to_parquet(OUT / "validation_metadata.parquet", index=False)
    for name, frame in [("train", train), ("validation", validation), ("test", test)]:
        print(f"{name}: {len(frame):,} eventos; spray: {int(frame[TARGET].sum()):,}")


if __name__ == "__main__":
    main()
