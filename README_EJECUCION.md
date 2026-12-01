# Pipeline experimental de Password Spray

## Preparación

1. Copiar estos archivos a `C:\Users\USUARIO\OneDrive\Documentos\ProyectoTesis`.
2. Crear y activar un entorno virtual; instalar dependencias:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

3. En `01_eda.py`, confirmar que `SOURCE_CSV` coincide con la ubicación del CSV original.

## Ejecución

```powershell
python 01_eda.py
python 02_simular_password_spray.py
python 03_feature_engineering.py
python 04_preprocessing.py
python 05_train_models.py
python 06_evaluation.py
```

No ejecutar el archivo de predicción para generar las métricas de tesis. `07_predecir.py` se reserva para analizar un lote nuevo una vez seleccionado el modelo principal.

## Salidas principales

- `data/processed/campaigns.csv`: campañas simuladas y sus parámetros.
- `reports/resultados_indicadores.csv`: métricas por modelo y regla base.
- `reports/latencia_*.csv`: tiempo de detección por campaña.

## Principios metodológicos aplicados

- `Is Attack IP` no se usa como etiqueta. Solo filtra el fondo benigno inicial.
- La etiqueta de entrenamiento es `is_password_spray_event`, creada por la simulación reproducible.
- El dataset se separa por tiempo; las campañas se generan dentro de una única partición.
- Las características no utilizan datos posteriores al evento.
- Isolation Forest aprende solamente eventos normales.
