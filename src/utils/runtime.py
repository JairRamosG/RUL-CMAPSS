"""Runtime configuration and environment introspection.

This module must stay lightweight: it is imported before numpy, scikit-learn
and torch so that BLAS/OpenMP thread limits are applied before those libraries
initialize their thread pools. Heavy libraries are imported lazily.
"""

import functools
import os
import platform

import psutil

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def configure_threads(limit: int = 1) -> dict[str, str]:
    """Fix BLAS/OpenMP thread counts for fair, reproducible timings.

    Existing environment variables are respected via ``os.environ.setdefault``.

    Args:
        limit: Default thread count applied to every unset variable.

    Returns:
        Mapping of each thread environment variable to its resolved value.
    """
    value = str(limit)
    for var in THREAD_ENV_VARS:
        os.environ.setdefault(var, value)
    return {var: os.environ[var] for var in THREAD_ENV_VARS}


def _get_gpu_info() -> dict:
    """Return GPU information, importing torch lazily to keep import light."""
    try:
        import torch
    except Exception:
        return {"available": False}

    try:
        if not torch.cuda.is_available():
            return {"available": False}
        props = torch.cuda.get_device_properties(0)
        capability = list(torch.cuda.get_device_capability(0))
        return {
            "available": True,
            "name": props.name,
            "total_memory_gb": props.total_memory / (1024 ** 3),
            "capability": capability,
            "cuda_version": torch.version.cuda,
        }
    except Exception:
        return {"available": False}


@functools.lru_cache(maxsize=1)
def get_runtime_info() -> dict:
    """Build a JSON-serializable snapshot of the runtime environment.

    Cached because it is requested once per model run while values are stable.

    Returns:
        Dictionary with ``system``, ``threads`` and ``gpu`` sections.
    """
    cpu_freq = psutil.cpu_freq()
    memory = psutil.virtual_memory()

    return {
        "system": {
            "cpu_count": psutil.cpu_count(logical=False),
            "cpu_count_logical": psutil.cpu_count(logical=True) or os.cpu_count(),
            "cpu_freq": cpu_freq._asdict() if cpu_freq else None,
            "cpu_model": platform.processor(),
            "platform": platform.platform(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "ram_total_gb": memory.total / (1024 ** 3),
            "ram_available_gb": memory.available / (1024 ** 3),
        },
        "threads": {
            var: os.environ.get(var) for var in THREAD_ENV_VARS
        },
        "gpu": _get_gpu_info(),
    }
