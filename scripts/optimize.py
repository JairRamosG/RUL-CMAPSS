"""
CLI de búsqueda de hiperparámetros con Random Search.

Uso:
    uv run python scripts/optimize.py --config configs/config_FD001.yaml
    uv run python scripts/optimize.py --config configs/config_FD001.yaml --models random_forest --dry-run
"""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.runtime import configure_threads

configure_threads()

import mlflow

from src.utils.config import load_config
from src.data.pipeline import prepare_raw_data, extract_features
from src.utils.reproducibility import set_seed
from src.evaluation.cross_validation import evaluate_model_cv, prepare_cv_feature_selection
from src.tracking.mlflow_reporter import (
    init_mlflow,
    log_candidates_to_mlflow,
    log_runtime_info,
)
from src.models.optimization import (
    export_best_params,
    optimize_hyperparameters,
    validate_optimization_config,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("optimize")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Búsqueda de hiperparámetros con Random Search y tracking con MLflow",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default="configs/config_FD001.yaml")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tuned-params-out", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    subset = config["subset"]
    opt_cfg = config.get("optimization")

    if not opt_cfg or not opt_cfg.get("enabled"):
        logger.info(f"optimization.enabled = false en {args.config}: nada que optimizar.")
        return

    validate_optimization_config(opt_cfg)
    set_seed(int(opt_cfg.get("seed", 42)))

    train_df, _, _ = prepare_raw_data(config)
    if args.dry_run:
        train_df = train_df[train_df["unit_number"] <= 20]

    train_enriched = extract_features(train_df, config)
    feature_cols = [c for c in train_enriched.columns if c not in {"unit_number", "time", "rul"}]

    opt_space = opt_cfg.get("models", {})
    selected = [m for m in opt_space if args.models is None or m in args.models]
    if not selected:
        logger.warning("Ningún modelo válido para optimizar con los filtros proporcionados")
        return

    # CV de tuning: mismo motor que la evaluación, con optimization.cv_folds
    tuning_cv_folds = 2 if args.dry_run else int(opt_cfg.get("cv_folds", 5))
    tuning_config = {
        **config,
        "evaluation": {**config.get("evaluation", {}), "cv_folds": tuning_cv_folds},
    }
    fold_feature_map, _ = prepare_cv_feature_selection(
        train_enriched, feature_cols, tuning_config, n_folds=tuning_cv_folds
    )

    metric_key = "cv_rmse_mean" if opt_cfg.get("objective", "rmse") == "rmse" else "cv_nasa_mean"
    baseline_params = {m["name"]: m.get("params", {}) for m in config.get("models", [])}
    out_path = Path(args.tuned_params_out) if args.tuned_params_out else Path(
        f"tuned/config_{subset}_tuned.json"
    )

    init_mlflow(config)
    tuned_results: dict[str, dict] = {}

    for model_name in selected:
        def evaluate_fn(params: dict, _name: str = model_name) -> float:
            cv_result = evaluate_model_cv(
                model_name=_name,
                model_params=params,
                train_enriched_df=train_enriched,
                fold_feature_map=fold_feature_map,
                config=tuning_config,
                dry_run=args.dry_run,
            )
            return float(cv_result["summary"][metric_key])

        with mlflow.start_run(run_name=model_name):
            mlflow.set_tags({"model_name": model_name, "subset": subset, "stage": "optimization"})
            log_runtime_info()
            results = optimize_hyperparameters(
                model_name=model_name,
                base_params=baseline_params.get(model_name, {}),
                search_space=opt_space[model_name],
                evaluate_fn=evaluate_fn,
                config=tuning_config,
                dry_run=args.dry_run,
            )
            tuned_results[model_name] = results["best_params"]
            mlflow.log_params({f"tuned_{k}": str(v) for k, v in results["best_params"].items()})
            mlflow.log_metrics({
                "best_value": float(results["best_value"]),
                "baseline_value": float(results["baseline_value"]),
                "n_candidates_completed": float(results["n_candidates_completed"]),
            })
            log_candidates_to_mlflow(
                results["candidates"], model_name, subset, results["objective"]
            )

    if tuned_results:
        path = export_best_params(tuned_results, out_path)
        logger.info("Mejores hiperparámetros exportados exitosamente a %s", path)


if __name__ == "__main__":
    main()
