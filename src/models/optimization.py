"""
Módulo de búsqueda de hiperparámetros con Random Search.

    - sample_from_space(rng, search_space)      YAML space -> dict de params
    - validate_optimization_config(opt_cfg)     ValueError on invalid optimization block
    - optimize_hyperparameters(...)             Random Search sobre evaluate_fn
    - export_best_params(results, out_path)     tuned JSON for train_eval --tuned-params
"""

from __future__ import annotations

import json
import logging
import math
import random
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

VALID_OBJECTIVES = ("rmse", "nasa_score")
VALID_DIRECTIONS = ("minimize", "maximize")


def validate_optimization_config(opt_cfg: dict) -> dict:
    """Valida el bloque optimization del YAML (Fail Early, Fail Fast)."""
    if "models" not in opt_cfg:
        raise ValueError("Falta el bloque models en el archivo de configuración")
    if not opt_cfg["models"]:
        raise ValueError("optimization.models debe tener al menos un modelo")
    if int(opt_cfg.get("n_candidates") or 0) < 2:
        raise ValueError(
            f"optimization.n_candidates debe ser >= 2, se tiene: {opt_cfg.get('n_candidates')}"
        )
    if opt_cfg.get("objective") not in VALID_OBJECTIVES:
        raise ValueError(
            f"optimization.objective debe ser uno de {VALID_OBJECTIVES} y es {opt_cfg.get('objective')}"
        )
    if opt_cfg.get("direction") not in VALID_DIRECTIONS:
        raise ValueError(
            f"optimization.direction debe ser uno de {VALID_DIRECTIONS} y es {opt_cfg.get('direction')}"
        )
    if int(opt_cfg.get("cv_folds") or 0) < 2:
        raise ValueError(f"optimization.cv_folds debe ser >= 2 y se tiene {opt_cfg.get('cv_folds')}")
    return opt_cfg


def sample_from_space(rng: random.Random, search_space: dict) -> dict:
    """Muestrea un candidato del search space del YAML con un RNG reproducible."""
    params: dict[str, Any] = {}
    for name, spec in search_space.items():
        if "type" not in spec:
            raise ValueError(f"parameter '{name}' no indica su tipo")

        ptype = spec["type"]
        if ptype == "categorical":
            choices = spec.get("choices") or []
            if not choices:
                raise ValueError(f"parametro categórico '{name}' no puede estar vacío")
            params[name] = rng.choice(choices)

        elif ptype in ("int", "float"):
            low, high = spec.get("low"), spec.get("high")
            if low is None or high is None:
                raise ValueError(f"parameter {name}: {ptype} necesita low y high")
            if low > high:
                raise ValueError(f"el parametro {name}: low={low} no puede ser mayor que high={high}")

            if ptype == "int":
                step = int(spec.get("step", 1))
                params[name] = rng.randrange(int(low), int(high) + 1, step)
            else:
                if spec.get("log"):
                    params[name] = math.exp(rng.uniform(math.log(low), math.log(high)))
                else:
                    params[name] = rng.uniform(low, high)
        else:
            raise ValueError(f"parametro {name} no soportado")
    return params


def optimize_hyperparameters(
    model_name: str,
    base_params: dict,
    search_space: dict,
    evaluate_fn: Callable[[dict], float],
    config: dict,
    dry_run: bool = False,
) -> dict:
    """Random Search sobre un `evaluate_fn` (en el CLI: `evaluate_model_cv`).

    El `config` debe traer `evaluation.cv_folds` alineado con
    `optimization.cv_folds`, y el `fold_feature_map` se precomputa con ese mismo
    número de folds (ver `scripts/optimize.py`).
    """
    opt_cfg = config.get("optimization", {})
    n_candidates = int(opt_cfg.get("n_candidates", 20))
    objective = opt_cfg.get("objective", "rmse")
    direction = opt_cfg.get("direction", "minimize")
    seed = int(opt_cfg.get("seed", 42))
    if dry_run:
        n_candidates = min(3, n_candidates)

    rng = random.Random(seed)
    candidates: list[dict] = []
    for number in range(n_candidates):
        params = sample_from_space(rng, search_space)
        value = float(evaluate_fn({**base_params, **params}))
        candidates.append({"number": number, "params": params, "value": value})

    pick = min if direction == "minimize" else max
    best = pick(candidates, key=lambda c: c["value"])
    baseline_value = float(evaluate_fn(base_params))
    best_value = float(best["value"])

    baseline_beaten = (
        best_value < baseline_value if direction == "minimize" else best_value > baseline_value
    )
    if not baseline_beaten:
        logger.warning(
            "%s: tuned (%.4f) no supera al baseline (%.4f) en '%s'; search space a revisar.",
            model_name, best_value, baseline_value, objective,
        )

    return {
        "best_params": dict(best["params"]),
        "best_value": best_value,
        "baseline_value": baseline_value,
        "objective": objective,
        "n_candidates_completed": len(candidates),
        "candidates": candidates,
    }


def export_best_params(results: dict, out_path) -> Path:
    """Exporta los mejores hiperparámetros a JSON para train_eval --tuned-params."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return out
