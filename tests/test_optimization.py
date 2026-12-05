"""Tests for src/models/optimization.py — Random Search (Issue #45).

Contract under test:
    - sample_from_space(rng, search_space)   YAML space -> params dict
    - validate_optimization_config(opt_cfg)  ValueError on invalid config
    - optimize_hyperparameters(...)          Random Search over evaluate_fn
    - export_best_params(results, out_path)  tuned JSON for train_eval
"""

import json
import logging
import random
from pathlib import Path

import pytest
import yaml

from src.models.optimization import (
    export_best_params,
    optimize_hyperparameters,
    sample_from_space,
    validate_optimization_config,
)


SPACE = {"bias": {"type": "float", "low": 0.0, "high": 10.0}}
CATEGORICAL_SPACE = {"bias": {"type": "categorical", "choices": [1.0, 3.0, 5.0]}}


def make_config(**overrides) -> dict:
    optimization = {
        "n_candidates": 5,
        "cv_folds": 2,
        "objective": "rmse",
        "direction": "minimize",
        "seed": 42,
        "models": {"m": SPACE},
    }
    optimization.update(overrides)
    return {"optimization": optimization}


def evaluate_bias(params: dict) -> float:
    """Lower is better; optimum at bias == 3.0."""
    return abs(params["bias"] - 3.0)


# ---------------------------------------------------------------------------
# 1. sample_from_space
# ---------------------------------------------------------------------------

class TestSampleFromSpace:
    def test_same_seed_is_reproducible(self):
        assert sample_from_space(random.Random(7), SPACE) == sample_from_space(
            random.Random(7), SPACE
        )

    def test_int_stays_in_range_and_step(self):
        space = {"n": {"type": "int", "low": 100, "high": 800, "step": 100}}
        rng = random.Random(0)
        for _ in range(50):
            n = sample_from_space(rng, space)["n"]
            assert 100 <= n <= 800
            assert n % 100 == 0

    def test_float_stays_in_range(self):
        space = {"lr": {"type": "float", "low": 0.01, "high": 0.3}}
        rng = random.Random(0)
        for _ in range(50):
            lr = sample_from_space(rng, space)["lr"]
            assert 0.01 <= lr <= 0.3

    def test_float_log_stays_in_range(self):
        space = {"lr": {"type": "float", "low": 0.001, "high": 0.1, "log": True}}
        rng = random.Random(0)
        for _ in range(50):
            lr = sample_from_space(rng, space)["lr"]
            assert 0.001 <= lr <= 0.1

    def test_categorical_returns_one_choice(self):
        space = {"c": {"type": "categorical", "choices": ["a", "b", "c"]}}
        rng = random.Random(0)
        for _ in range(20):
            assert sample_from_space(rng, space)["c"] in ["a", "b", "c"]

    def test_categorical_supports_list_choices(self):
        space = {"hidden": {"type": "categorical", "choices": [[64, 32], [128, 64]]}}
        sampled = sample_from_space(random.Random(0), space)["hidden"]
        assert sampled in [[64, 32], [128, 64]]

    def test_multiple_params_are_sampled(self):
        space = {
            "n": {"type": "int", "low": 1, "high": 10},
            "lr": {"type": "float", "low": 0.1, "high": 0.9},
            "c": {"type": "categorical", "choices": ["a", "b"]},
        }
        assert set(sample_from_space(random.Random(0), space)) == {"n", "lr", "c"}

    def test_missing_type_raises(self):
        with pytest.raises(ValueError, match="tipo"):
            sample_from_space(random.Random(0), {"n": {"low": 1, "high": 2}})

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError, match="no soportado"):
            sample_from_space(random.Random(0), {"n": {"type": "string"}})

    def test_low_greater_than_high_raises(self):
        with pytest.raises(ValueError, match="no puede ser mayor"):
            sample_from_space(
                random.Random(0), {"n": {"type": "int", "low": 50, "high": 10}}
            )

    def test_missing_bounds_raises(self):
        with pytest.raises(ValueError, match="low y high"):
            sample_from_space(random.Random(0), {"n": {"type": "int"}})

    def test_empty_choices_raises(self):
        with pytest.raises(ValueError, match="vacío"):
            sample_from_space(
                random.Random(0), {"c": {"type": "categorical", "choices": []}}
            )


# ---------------------------------------------------------------------------
# 2. validate_optimization_config
# ---------------------------------------------------------------------------

class TestValidateOptimizationConfig:
    def test_valid_config_passes_through(self):
        cfg = make_config()["optimization"]
        assert validate_optimization_config(cfg) == cfg

    def test_missing_models_raises(self):
        cfg = make_config()["optimization"]
        cfg.pop("models")
        with pytest.raises(ValueError, match="models"):
            validate_optimization_config(cfg)

    def test_empty_models_raises(self):
        with pytest.raises(ValueError, match="models"):
            validate_optimization_config(make_config(models={})["optimization"])

    def test_n_candidates_below_2_raises(self):
        with pytest.raises(ValueError, match="n_candidates"):
            validate_optimization_config(
                make_config(n_candidates=1)["optimization"]
            )

    def test_missing_n_candidates_raises(self):
        cfg = make_config()["optimization"]
        cfg.pop("n_candidates")
        with pytest.raises(ValueError, match="n_candidates"):
            validate_optimization_config(cfg)

    def test_invalid_objective_raises(self):
        with pytest.raises(ValueError, match="objective"):
            validate_optimization_config(
                make_config(objective="mae")["optimization"]
            )

    def test_valid_objectives_accepted(self):
        for objective in ("rmse", "nasa_score"):
            cfg = make_config(objective=objective)["optimization"]
            assert validate_optimization_config(cfg)["objective"] == objective

    def test_invalid_direction_raises(self):
        with pytest.raises(ValueError, match="direction"):
            validate_optimization_config(
                make_config(direction="sideways")["optimization"]
            )

    def test_cv_folds_below_2_raises(self):
        with pytest.raises(ValueError, match="cv_folds"):
            validate_optimization_config(make_config(cv_folds=1)["optimization"])


# ---------------------------------------------------------------------------
# 3. optimize_hyperparameters
# ---------------------------------------------------------------------------

class TestOptimizeHyperparameters:
    def test_returns_required_keys(self):
        result = optimize_hyperparameters(
            "m", {"bias": 5.0}, SPACE, evaluate_bias, make_config()
        )
        assert set(result) >= {
            "best_params",
            "best_value",
            "baseline_value",
            "objective",
            "n_candidates_completed",
            "candidates",
        }

    def test_picks_best_candidate_minimize(self):
        result = optimize_hyperparameters(
            "m", {"bias": 5.0}, CATEGORICAL_SPACE, evaluate_bias,
            make_config(n_candidates=30),
        )
        values = [c["value"] for c in result["candidates"]]
        assert result["best_value"] == min(values)
        assert result["best_params"] == min(
            result["candidates"], key=lambda c: c["value"]
        )["params"]

    def test_picks_best_candidate_maximize(self):
        result = optimize_hyperparameters(
            "m", {"bias": 5.0}, CATEGORICAL_SPACE,
            lambda p: -evaluate_bias(p),
            make_config(n_candidates=30, direction="maximize"),
        )
        values = [c["value"] for c in result["candidates"]]
        assert result["best_value"] == max(values)
        assert result["best_params"] == max(
            result["candidates"], key=lambda c: c["value"]
        )["params"]

    def test_n_candidates_completed(self):
        result = optimize_hyperparameters(
            "m", {"bias": 5.0}, SPACE, evaluate_bias, make_config(n_candidates=5)
        )
        assert result["n_candidates_completed"] == 5
        assert len(result["candidates"]) == 5

    def test_dry_run_caps_at_three(self):
        result = optimize_hyperparameters(
            "m", {"bias": 5.0}, SPACE, evaluate_bias,
            make_config(n_candidates=50), dry_run=True,
        )
        assert result["n_candidates_completed"] == 3

    def test_same_seed_produces_same_result(self):
        runs = [
            optimize_hyperparameters(
                "m", {"bias": 5.0}, SPACE, evaluate_bias,
                make_config(n_candidates=10, seed=123),
            )
            for _ in range(2)
        ]
        assert runs[0]["best_params"] == runs[1]["best_params"]
        assert runs[0]["best_value"] == runs[1]["best_value"]

    def test_candidates_have_expected_structure(self):
        result = optimize_hyperparameters(
            "m", {"bias": 5.0}, SPACE, evaluate_bias, make_config()
        )
        for cand in result["candidates"]:
            assert set(cand) == {"number", "params", "value"}
            assert isinstance(cand["value"], float)

    def test_base_params_are_merged_into_every_evaluation(self):
        seen = []

        def evaluate(params):
            seen.append(dict(params))
            return abs(params.get("bias", 3.0) - 3.0)

        optimize_hyperparameters("m", {"base": 7}, SPACE, evaluate, make_config())
        assert seen
        assert all("base" in params for params in seen)

    def test_baseline_not_beaten_logs_warning(self, caplog):
        far_space = {"bias": {"type": "float", "low": 50.0, "high": 90.0}}
        with caplog.at_level(logging.WARNING):
            optimize_hyperparameters(
                "m", {"bias": 3.0}, far_space, evaluate_bias, make_config()
            )
        assert "baseline" in caplog.text.lower()

    def test_tuned_beating_baseline_does_not_warn(self, caplog):
        with caplog.at_level(logging.WARNING):
            optimize_hyperparameters(
                "m", {"bias": 999.0}, SPACE, evaluate_bias, make_config()
            )
        assert "baseline" not in caplog.text.lower()

    def test_objective_is_recorded(self):
        result = optimize_hyperparameters(
            "m", {"bias": 5.0}, SPACE, evaluate_bias,
            make_config(objective="nasa_score"),
        )
        assert result["objective"] == "nasa_score"

    def test_best_value_beats_terrible_baseline(self):
        result = optimize_hyperparameters(
            "m", {"bias": 999.0}, SPACE, evaluate_bias, make_config(n_candidates=20)
        )
        assert result["best_value"] < result["baseline_value"]


# ---------------------------------------------------------------------------
# 4. export_best_params
# ---------------------------------------------------------------------------

class TestExportBestParams:
    def test_round_trip(self, tmp_path):
        out = tmp_path / "tuned" / "config_FD001_tuned.json"
        results = {"random_forest": {"n_estimators": 500, "max_depth": 18}}
        path = export_best_params(results, out)
        assert path.exists()
        assert json.loads(path.read_text(encoding="utf-8")) == results

    def test_returns_path_object(self, tmp_path):
        assert isinstance(
            export_best_params({"m": {"p": 1}}, tmp_path / "t.json"), Path
        )

    def test_creates_missing_parent_directories(self, tmp_path):
        out = tmp_path / "a" / "b" / "c" / "tuned.json"
        export_best_params({"m": {"p": 1}}, out)
        assert out.exists()

    def test_overwrites_existing_file(self, tmp_path):
        out = tmp_path / "tuned.json"
        export_best_params({"m": {"p": 1}}, out)
        export_best_params({"m": {"p": 2}}, out)
        assert json.loads(out.read_text())["m"]["p"] == 2

    def test_multiple_models_round_trip(self, tmp_path):
        results = {
            "random_forest": {"n_estimators": 300, "max_depth": 12},
            "xgboost": {"learning_rate": 0.05, "max_depth": 8},
        }
        path = export_best_params(results, tmp_path / "t.json")
        assert json.loads(path.read_text()) == results


# ---------------------------------------------------------------------------
# 5. Config integration
# ---------------------------------------------------------------------------

class TestConfigsOptimizationBlock:
    @pytest.mark.parametrize(
        "config_name",
        [
            "config_FD001.yaml",
            "config_FD002.yaml",
            "config_FD003.yaml",
            "config_FD004.yaml",
        ],
    )
    def test_config_has_valid_optimization_block(self, config_name):
        with open(Path("configs") / config_name, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        assert "optimization" in raw
        validate_optimization_config(raw["optimization"])

    def test_configs_use_random_search_for_seven_models(self):
        with open(Path("configs") / "config_FD001.yaml", encoding="utf-8") as fh:
            opt = yaml.safe_load(fh)["optimization"]
        assert opt["method"] == "random"
        assert opt["n_candidates"] == 10
        assert "n_trials" not in opt
        assert set(opt["models"]) == {
            "random_forest",
            "xgboost",
            "lightgbm",
            "svr",
            "mlp",
            "cnn1d",
            "lstm",
        }
