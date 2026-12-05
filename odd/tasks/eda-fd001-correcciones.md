# Feature: Correcciones del EDA FD001

## Objective
Regenerar `notebooks/01_eda_FD001.ipynb` con rigor de tesis: corregir errores factuales y sobreinterpretaciones del EDA actual, añadir el análisis del conjunto de test y de monotonicidad por motor, y alinear nombres/columnas y figuras con el resto del proyecto. Contenido en español, tono académico neutro.

## Problem / Why
El EDA actual (23 celdas) es una base sólida pero contiene 3 errores factuales, 2 sobreinterpretaciones y ~9 huecos. Es un artefacto de tesis que se citará en el documento, así que cada afirmación debe estar respaldada por los datos reales.

## Scope
- En alcance: `notebooks/01_eda_FD001.ipynb` y `notebooks/figures/FD001/`.
- Fuera de alcance: `src/`, `configs/`, `scripts/`, `tesis/`. El pipeline/preprocesamiento/entrenamiento se ajusta después.

## Constraints
- Todo el contenido (texto y comentarios) en español.
- Usar `src.data.loader.load_cmapss` / `COLUMN_NAMES` y la columna `time` (no `time_cycles`).
- Figuras en `notebooks/figures/FD001/`, PNG+PDF a 300 DPI.
- El notebook debe ejecutarse sin errores end-to-end con el kernel `python3` de Anaconda (`.venv` NO tiene `nbconvert`).

## Verified data facts (FD001)
- Train 20,631 filas / 100 motores; test 13,096 filas / 100 motores; RUL test 7–145 (11 motores >125, 25 <30).
- Vida útil: mín 128 (motor 39), máx 362 (motor 69), media 206.31.
- 7 sensores constantes (σ<0.01): 1, 5, 6, 10, 16, 18, 19; 14 retenidos.
- `sensor_18 = Nf_dmd`, `sensor_19 = PCNfR_dmd` (NO `T_fan`/`T_bleed`); evidencia `datos/Damage Propagation Modeling.md:239-240`.
- Skewness: `sensor_9 = 2.556`, `sensor_14 = 2.373` (asimetría marcada, no "moderada").
- Spearman agrupado vs por motor: `sensor_11` −0.720 vs −0.813±0.046; `sensor_9` −0.327 vs −0.416±0.584; `sensor_14` −0.209 vs −0.254±0.709. Consistencia de signo ≈0.52.
- Settings `std`: 0.0022 / 0.0003 / 0.0 → régimen casi fijo; el pipeline los conserva (~15 features de ruido).
- `scripts/train_eval.py:174` recorta RUL test con `np.minimum(rul, rul_max)`.
- `preprocessing.py __main__` apunta a `config_FD001.yml` (debería `.yaml`) — solo documentar, no tocar.

## Tasks
- [x] T1. Cargar con el loader y usar `time`; validar contigüidad temporal, duplicados y conteos train/test.
- [x] T2. Corregir errores factuales: motor 39, nombres `sensor_18/19`, lenguaje de skewness.
- [x] T3. Añadir análisis de test set y distribución de RUL (7–145, >125, <30) + recorte a 125 documentado.
- [x] T4. Análisis de monotonicidad por motor (motores corto=39, mediano, largo=69) y consistencia de signo; comparar pooled vs per-engine.
- [x] T5. Outliers por IQR y nota de colinealidad/redundancia (PCA como trabajo futuro).
- [x] T6. Documentar settings constantes y política de warm-up W=30 / `min_periods=1`.
- [x] T7. Regenerar figuras en `notebooks/figures/FD001/` (PNG+PDF 300 DPI), incl. `degradation_trajectories` citada por README.
- [x] T8. Actualizar interpretaciones y resumen ejecutivo con limitaciones y directrices (sin implementar pipeline).
- [x] T9. Ejecutar `nbconvert` y verificar 0 errores.

## Acceptance criteria
- El notebook ejecuta completo sin errores y produce las figuras esperadas.
- Cero afirmaciones factuales incorrectas respecto a los datos verificados.
- Contenido en español y consistente con `time`.
- No se modifica nada fuera de `notebooks/`.

## Checks
- `jupyter nbconvert --execute --to notebook --inplace notebooks/01_eda_FD001.ipynb --ExecutePreprocessor.timeout=1200`
- `ls notebooks/figures/FD001/` (PNG+PDF presentes)

## Progress
- ✅ T1–T9 completadas. Notebook regenerado: 23 → 29 celdas, ejecutado vía nbconvert (exit 0), 0 salidas de error, 14 imágenes embebidas.
- ✅ 14 figuras PNG + 14 PDF en `notebooks/figures/FD001/` (300 DPI). `rul_distribution.*` obsoleto eliminado; `degradation_trajectories` regenerada.
- ✅ Verificación independiente del padre: recomputados pooled vs RUL (sensor_11 −0.718, sensor_9 −0.322, sensor_14 −0.202) y consistencia de signo (1.00/0.71/0.60; media 0.95). Confirma que el valor "≈0.52" previo era erróneo y fue corregido.
- ⚠️ Desviación menor de redondeo en valores pooled (≈0.005) por definición de RUL; sin impacto de fondo.

## Route
- Delegated direct: un writer general (constructor + ejecución + verificación). Trigger: implementación nueva en un artefacto grande con lógica de análisis.
