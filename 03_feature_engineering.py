from pathlib import Path
from pipeline_utils import build_causal_features

INPUT = Path("data/processed/dataset_experimental.parquet")
OUTPUT = Path("data/processed/dataset_features.parquet")


def main() -> None:
    import pandas as pd
    df = pd.read_parquet(INPUT)
    print(f"Cargando {len(df):,} eventos. Calculando características causales...")
    result = build_causal_features(df)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUTPUT, index=False)
    print(f"Archivo creado: {OUTPUT} | filas: {len(result):,}")


if __name__ == "__main__":
    main()
