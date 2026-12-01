from pathlib import Path
import time
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

INFILE = Path("artifacts/data_splits.pkl")
OUTFILE = Path("artifacts/modelos_entrenados.pkl")
SEED = 42


def main() -> None:
    data = joblib.load(INFILE)
    X_train, y_train = data["X_train"], data["y_train"]
    X_train_scaled = data["X_train_scaled"]
    models = {}
    print(f"Train: {len(X_train):,}; eventos spray: {int(y_train.sum()):,}")

    candidates = [
        ("XGBoost", XGBClassifier(
            n_estimators=250, max_depth=6, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.9, tree_method="hist", random_state=SEED,
            eval_metric="logloss", n_jobs=-1, verbosity=0
        ), X_train, y_train),
        ("RandomForest", RandomForestClassifier(
            n_estimators=150, max_depth=14, min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=-1
        ), X_train, y_train),
        ("LogisticRegression", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED, n_jobs=-1
        ), X_train_scaled, y_train),
    ]
    for name, model, x, y in candidates:
        start = time.perf_counter()
        model.fit(x, y)
        models[name] = {"model": model, "training_seconds": time.perf_counter() - start}
        print(f"{name}: {models[name]['training_seconds']:.1f} s")

    # Isolation Forest aprende únicamente el patrón normal; se limita para que sea ejecutable.
    normal = X_train.loc[y_train.to_numpy() == 0]
    normal_sample = normal.sample(n=min(250_000, len(normal)), random_state=SEED)
    start = time.perf_counter()
    iso = IsolationForest(
        n_estimators=200, contamination="auto", max_samples=256,
        random_state=SEED, n_jobs=-1
    ).fit(normal_sample)
    models["IsolationForest"] = {"model": iso, "training_seconds": time.perf_counter() - start}
    print(f"IsolationForest: {models['IsolationForest']['training_seconds']:.1f} s")
    joblib.dump(models, OUTFILE, compress=3)
    print(f"Modelos guardados en {OUTFILE}")


if __name__ == "__main__":
    main()
