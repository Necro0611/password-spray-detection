"""Construye una base experimental desde el CSV de 31M eventos, por bloques."""
from pathlib import Path
import pandas as pd

SOURCE_CSV = Path(r"C:\Users\USUARIO\OneDrive\Documentos\ProyectoTesis\rba-dataset.csv")
OUTPUT = Path("data/processed/base_background.parquet")
CHUNK_SIZE = 500_000
HASH_MODULUS = 20  # ~1.4 millones de eventos benignos; modificar solo si se requiere mayor muestra.
USECOLS = [
    "index", "Login Timestamp", "User ID", "IP Address", "Country", "Region", "City",
    "ASN", "User Agent String", "Browser Name and Version", "OS Name and Version",
    "Device Type", "Login Successful", "Is Attack IP",
]


def main() -> None:
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(f"No se encontró el CSV: {SOURCE_CSV}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    kept = []
    rows_read = 0
    for number, chunk in enumerate(pd.read_csv(SOURCE_CSV, usecols=USECOLS, chunksize=CHUNK_SIZE)):
        rows_read += len(chunk)
        # Is Attack IP se usa solo para formar fondo benigno; NO será etiqueta de entrenamiento.
        selected = chunk[(~chunk["Is Attack IP"]) & (chunk["index"] % HASH_MODULUS == 0)].copy()
        selected.drop(columns=["Is Attack IP"], inplace=True)
        kept.append(selected)
        print(f"Bloque {number + 1}: leídas {rows_read:,}; seleccionadas {sum(map(len, kept)):,}")

    base = pd.concat(kept, ignore_index=True)
    base["Login Timestamp"] = pd.to_datetime(base["Login Timestamp"], errors="coerce")
    base = base.dropna(subset=["Login Timestamp", "IP Address", "User ID"]).sort_values(
        ["Login Timestamp", "index"], kind="mergesort"
    )
    base.to_parquet(OUTPUT, index=False)
    print(f"Base creada: {OUTPUT} | filas: {len(base):,}")
    print(f"Periodo: {base['Login Timestamp'].min()} a {base['Login Timestamp'].max()}")


if __name__ == "__main__":
    main()
