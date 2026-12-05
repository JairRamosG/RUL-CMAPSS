"""Tests del CLI scripts/optimize.py (Issue #45 — Random Search)."""

import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

import scripts.optimize as cli


RF_SPACE = {"n_estimators": {"type": "int", "low": 100, "high": 500}}
LGBM_SPACE = {"learning_rate": {"type": "float", "low": 0.01, "high": 0.3}}


def make_cli_config(opt_models: dict | None = None) -> dict:
    """Config stub de main(): subset FD001 con bloque optimization valido."""
    if opt_models is None:
        opt_models = {"random_forest": RF_SPACE}
    return {
        "subset": "FD001",
        "optimization": {
            "enabled": True,
            "method": "random",
            "n_candidates": 5,
            "cv_folds": 2,
            "objective": "rmse",
            "direction": "minimize",
            "seed": 42,
            "models": opt_models,
        },
        "models": [{"name": "random_forest", "params": {"n_estimators": 100}}],
        "evaluation": {"cv_folds": 10},
    }


def make_raw_data() -> pd.DataFrame:
    """Data stub de prepare_raw_data: 3 motores x 3 ciclos, columnas base."""
    rows = [
        {"unit_number": unit, "time": t, "rul": float(11 - t)}
        for unit in (1, 2, 3)
        for t in (1, 2, 3)
    ]
    return pd.DataFrame(rows)


def make_enriched_data() -> pd.DataFrame:
    """Data stub de extract_features: la base mas una feature f1."""
    df = make_raw_data()
    df["f1"] = (df["unit_number"] + df["time"]).astype(float)
    return df


class _DummyRun:
    """Context manager de reemplazo para mlflow.start_run (sin run real)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


@pytest.fixture
def main_env(monkeypatch):
    """Stub de todas las dependencias pesadas de main() + grabadores."""
    env = SimpleNamespace(
        config=make_cli_config(),
        config_path=None,
        seed_calls=[],
        optimize_calls=[],
        prepare_cv_calls=[],
        evaluate_cv_calls=[],
        log_candidates_calls=[],
        init_mlflow_calls=0,
    )

    def fake_load_config(config_path):
        env.config_path = config_path
        return env.config

    def fake_prepare_raw_data(config):
        return (make_raw_data(), make_raw_data(), make_raw_data())

    def fake_extract_features(df, config):
        return make_enriched_data()

    def fake_set_seed(seed=None):
        env.seed_calls.append(seed)

    def fake_init_mlflow(config):
        env.init_mlflow_calls += 1

    def fake_prepare_cv_feature_selection(df, feature_cols, config, n_folds=10):
        env.prepare_cv_calls.append({"n_folds": n_folds, "config": config})
        return ({0: ["f1"]}, {"f1": 1})

    def fake_evaluate_model_cv(
        model_name, model_params, train_enriched_df, fold_feature_map,
        config, dry_run=False,
    ):
        env.evaluate_cv_calls.append(
            {
                "model_name": model_name,
                "model_params": model_params,
                "dry_run": dry_run,
            }
        )
        return {"summary": {"cv_rmse_mean": 1.0, "cv_nasa_mean": 2.0}}

    def fake_optimize_hyperparameters(*args, **kwargs):
        env.optimize_calls.append(kwargs)
        return {
            "best_params": {"n_estimators": 10},
            "best_value": 1.0,
            "baseline_value": 2.0,
            "objective": "rmse",
            "n_candidates_completed": 2,
            "candidates": [
                {"number": 0, "params": {"n_estimators": 10}, "value": 1.0}
            ],
        }

    def fake_log_candidates_to_mlflow(candidates, model_name, subset, objective):
        env.log_candidates_calls.append(
            {
                "candidates": candidates,
                "model_name": model_name,
                "subset": subset,
                "objective": objective,
            }
        )

    monkeypatch.setattr(cli, "load_config", fake_load_config)
    monkeypatch.setattr(cli, "prepare_raw_data", fake_prepare_raw_data)
    monkeypatch.setattr(cli, "extract_features", fake_extract_features)
    monkeypatch.setattr(cli, "set_seed", fake_set_seed)
    monkeypatch.setattr(cli, "init_mlflow", fake_init_mlflow)
    monkeypatch.setattr(
        cli, "prepare_cv_feature_selection", fake_prepare_cv_feature_selection
    )
    monkeypatch.setattr(cli, "evaluate_model_cv", fake_evaluate_model_cv)
    monkeypatch.setattr(cli, "optimize_hyperparameters", fake_optimize_hyperparameters)
    monkeypatch.setattr(cli, "log_candidates_to_mlflow", fake_log_candidates_to_mlflow)
    monkeypatch.setattr(cli, "log_runtime_info", lambda: None)
    monkeypatch.setattr(cli.mlflow, "start_run", lambda *args, **kwargs: _DummyRun())
    monkeypatch.setattr(cli.mlflow, "set_tags", lambda tags: None)
    monkeypatch.setattr(cli.mlflow, "log_params", lambda params: None)
    monkeypatch.setattr(cli.mlflow, "log_metrics", lambda metrics: None)
    monkeypatch.setattr(sys, "argv", ["optimize.py"])

    return env


# ---------------------------------------------------------------------------
# 1. parse_args: banderas del CLI
# ---------------------------------------------------------------------------

class TestParseArgs:
    def test_defaults(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["optimize.py"])
        args = cli.parse_args()

        assert args.config == "configs/config_FD001.yaml"
        assert args.models is None
        assert args.dry_run is False
        assert args.tuned_params_out is None

    def test_config_flag(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv", ["optimize.py", "--config", "configs/config_FD004.yaml"]
        )
        assert cli.parse_args().config == "configs/config_FD004.yaml"

    def test_models_subset(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv", ["optimize.py", "--models", "random_forest", "xgboost"]
        )
        assert cli.parse_args().models == ["random_forest", "xgboost"]

    def test_dry_run_flag(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["optimize.py", "--dry-run"])
        assert cli.parse_args().dry_run is True

    def test_tuned_params_out_flag(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv", ["optimize.py", "--tuned-params-out", "tuned/x.json"]
        )
        assert cli.parse_args().tuned_params_out == "tuned/x.json"


# ---------------------------------------------------------------------------
# 2. main(): contrato del CLI completo (dependencias todas stubbed)
# ---------------------------------------------------------------------------

class TestMainCli:
    def test_main_dry_run_exporta_tuned_json(self, tmp_path, monkeypatch, main_env):
        out = tmp_path / "tuned.json"
        monkeypatch.setattr(
            sys,
            "argv",
            ["optimize.py", "--dry-run", "--tuned-params-out", str(out)],
        )

        cli.main()

        assert out.exists()
        assert json.loads(out.read_text(encoding="utf-8")) == {
            "random_forest": {"n_estimators": 10}
        }
        assert len(main_env.optimize_calls) == 1
        call = main_env.optimize_calls[0]
        assert call["dry_run"] is True
        assert call["model_name"] == "random_forest"
        assert callable(call["evaluate_fn"])
        assert call["config"]["evaluation"]["cv_folds"] == 2
        assert main_env.seed_calls == [42]

    def test_main_enabled_false_no_hace_nada(self, tmp_path, monkeypatch, main_env):
        main_env.config["optimization"]["enabled"] = False
        out = tmp_path / "tuned.json"
        monkeypatch.setattr(
            sys, "argv", ["optimize.py", "--tuned-params-out", str(out)]
        )

        cli.main()

        assert main_env.optimize_calls == []
        assert not out.exists()

    def test_main_filtro_models(self, tmp_path, monkeypatch, main_env):
        main_env.config = make_cli_config(
            {"random_forest": RF_SPACE, "lightgbm": LGBM_SPACE}
        )
        out = tmp_path / "tuned.json"
        monkeypatch.setattr(
            sys,
            "argv",
            ["optimize.py", "--models", "lightgbm", "--tuned-params-out", str(out)],
        )

        cli.main()

        assert [call["model_name"] for call in main_env.optimize_calls] == [
            "lightgbm"
        ]

    def test_main_sin_flag_usa_ruta_default(self, tmp_path, monkeypatch, main_env):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["optimize.py"])

        cli.main()

        out = tmp_path / "tuned" / "config_FD001_tuned.json"
        assert out.exists()
        assert json.loads(out.read_text(encoding="utf-8")) == {
            "random_forest": {"n_estimators": 10}
        }

    def test_main_prepare_cv_usa_cv_folds(self, tmp_path, monkeypatch, main_env):
        out = tmp_path / "tuned.json"
        monkeypatch.setattr(
            sys, "argv", ["optimize.py", "--tuned-params-out", str(out)]
        )

        cli.main()

        assert main_env.prepare_cv_calls
        call = main_env.prepare_cv_calls[0]
        assert call["n_folds"] == 2
        assert call["config"]["evaluation"]["cv_folds"] == 2

    def test_main_evaluate_fn_usa_evaluate_model_cv(
        self, tmp_path, monkeypatch, main_env
    ):
        out = tmp_path / "tuned.json"
        monkeypatch.setattr(
            sys, "argv", ["optimize.py", "--tuned-params-out", str(out)]
        )

        cli.main()

        evaluate_fn = main_env.optimize_calls[0]["evaluate_fn"]
        value = evaluate_fn({"n_estimators": 10})

        assert value == 1.0
        assert main_env.evaluate_cv_calls
        assert main_env.evaluate_cv_calls[-1]["model_params"] == {
            "n_estimators": 10
        }

    def test_main_log_candidates(self, tmp_path, monkeypatch, main_env):
        out = tmp_path / "tuned.json"
        monkeypatch.setattr(
            sys, "argv", ["optimize.py", "--tuned-params-out", str(out)]
        )

        cli.main()

        assert len(main_env.log_candidates_calls) == 1
        call = main_env.log_candidates_calls[0]
        assert call["candidates"] == [
            {"number": 0, "params": {"n_estimators": 10}, "value": 1.0}
        ]
        assert call["model_name"] == "random_forest"
        assert call["subset"] == "FD001"
        assert call["objective"] == "rmse"
