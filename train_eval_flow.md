# Flujo de trabajo — `scripts/train_eval.py`

Pipeline de entrenamiento, evaluación y tracking de RUL (C-MAPSS). Versión horizontal compacta para diapositivas.

```mermaid
flowchart LR
    classDef setup fill:#E3F2FD,stroke:#1565C0,color:#0D47A1
    classDef data fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20
    classDef feat fill:#FFF8E1,stroke:#F9A825,color:#E65100
    classDef train fill:#F3E5F5,stroke:#6A1B9A,color:#4A148C
    classDef track fill:#E0F7FA,stroke:#00838F,color:#006064

    A["<b>1 · Configuración</b><br/>CLI + config YAML<br/>Hiperparámetros afinados<br/>Semilla reproducible"]:::setup

    B["<b>2 · Preprocesamiento</b><br/>Carga C-MAPSS (train/test)<br/>RUL piecewise<br/>Feature engineering"]:::data

    C["<b>3 · Ventanas temporales</b><br/>Selección de features por fold<br/>Escalado + ventanas (w=30)<br/>Datasets global train/test"]:::feat

    D["<b>4 · Bucle por modelo</b><br/>CV GroupKFold: fit + eval por fold<br/>Reentreno final en 100% train<br/>Métricas en test: RMSE · MAE · NASA<br/>Registro de run en MLflow"]:::train

    E["<b>5 · Resultados</b><br/>Comparación omnibus multimodelo<br/>Tracking final en MLflow"]:::track

    A --> B --> C --> D --> E
```

## Fases

| # | Fase | Qué ocurre |
|---|------|------------|
| 1 | Configuración | CLI, config YAML, tuned params, semilla |
| 2 | Preprocesamiento | Carga C-MAPSS, RUL piecewise, features |
| 3 | Ventanas | Selección por fold, escalado, ventanas temporales |
| 4 | Modelo | CV por folds + reentreno final + test + MLflow |
| 5 | Resultados | Omnibus estadístico + tracking final |
