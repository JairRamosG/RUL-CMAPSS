# Flujo de trabajo — `scripts/optimize.py`

Búsqueda de hiperparámetros con Random Search uniforme + tracking con MLflow.
El motor de evaluación de cada candidato es `evaluate_model_cv`, el mismo que usa
la evaluación final, de modo que tuning y evaluación comparten folds, features y
preprocesamiento.

```mermaid
flowchart TD
    A[Inicio] --> B["parse_args()<br/>--config, --models, --dry-run, --tuned-params-out"]
    B --> C["load_config(config YAML)"]
    C --> D{"optimization.enabled?"}

    D -- "false / ausente" --> E["Log: nada que optimizar<br/>FIN"]
    D -- "true" --> F["validate_optimization_config()<br/>set_seed(seed)"]

    F --> G["prepare_raw_data(config)"]
    G --> H{"dry_run?"}
    H -- "sí" --> I["Filtrar unit_number <= 20"]
    H -- "no" --> J
    I --> J["extract_features()<br/>feature_cols = columnas sin unit_number/time/rul"]

    J --> K["Seleccionar modelos:<br/>optimization.models ∩ --models"]
    K --> L{"Hay modelos válidos?"}
    L -- "no" --> M["Log warning<br/>FIN"]
    L -- "sí" --> N["tuning_cv_folds =<br/>2 si dry_run, si no optimization.cv_folds"]

    N --> O["tuning_config:<br/>evaluation.cv_folds = tuning_cv_folds"]
    O --> P["prepare_cv_feature_selection()<br/>fold_feature_map (sin leakage)"]

    P --> Q["Preparar:<br/>metric_key, baseline_params, out_path"]
    Q --> R["init_mlflow(config)"]
    R --> S["tuned_results = {}"]

    S --> T["Bucle por cada modelo seleccionado"]

    T --> U["definir evaluate_fn(params)<br/>→ evaluate_model_cv()<br/>→ summary[metric_key]"]

    U --> V["mlflow.start_run(model_name)<br/>tags: model_name, subset, stage=optimization"]

    V --> W["optimize_hyperparameters()<br/>Random Search uniforme (random.Random(seed))<br/>evalúa baseline + n_candidates"]

    W --> X["Guardar best_params en tuned_results"]
    X --> Y["MLflow:<br/>log_params(tuned_*)<br/>log_metrics(best_value, baseline_value,<br/>n_candidates_completed)<br/>log_candidates_to_mlflow()"]
    Y --> Z{"Quedan modelos?"}
    Z -- "sí" --> T
    Z -- "no" --> AA

    AA{"tuned_results vacío?"}
    AA -- "sí" --> AB[FIN]
    AA -- "no" --> AC["export_best_params()<br/>JSON de mejores hiperparámetros"]
    AC --> AD["Log: exportado a out_path<br/>FIN"]
```

## Puntos clave

- **Random Search uniforme**: `optimize_hyperparameters` muestrea `n_candidates`
  tuplas del `search_space` con `random.Random(seed)` y evalúa cada una con el
  `evaluate_fn` inyectado. No hay estudio persistente ni sampler bayesiano.
- **Sin reanudación**: no existe base de datos de trials. El seed fijo hace la
  búsqueda reproducible, así que re-ejecutar el script es barato y determinista.
- **`--dry-run`**: recorta los datos a las unidades 1–20, limita a 3 candidatos,
  2 folds y `epochs=2` en los modelos PyTorch para pruebas rápidas.
- **Salida**: JSON con los mejores hiperparámetros por modelo
  (`tuned/config_<subset>_tuned.json` por defecto); los modelos entrenados no se
  conservan. La evaluación final los consume vía `train_eval.py --tuned-params`.
