"""
Evaluation metrics and resource profiling module.

This module provides functions for evaluating model performance
and profiling computational resource usage.
"""

import time
import functools
import pickle
import threading
from typing import Dict, Any
from contextlib import contextmanager

import psutil
import numpy as np


class ResourceProfiler:
    """Context manager for profiling resource usage.

    Captures elapsed time and peak memory usage during execution. Peak memory
    is sampled by a background thread so short-lived spikes inside the block
    are not missed.

    Attributes:
        elapsed_time: Time elapsed in seconds.
        peak_memory_mb: Peak RSS in megabytes during the block.
        start_memory_mb: RSS in megabytes when the block started.
        peak_memory_delta_mb: Peak RSS minus start RSS in megabytes.
    """

    _SAMPLE_INTERVAL_SEC = 0.05

    def __init__(self):
        """Initialize the profiler."""
        self.elapsed_time: float = 0.0
        self.peak_memory_mb: float = 0.0
        self.start_memory_mb: float = 0.0
        self.peak_memory_delta_mb: float = 0.0
        self._start_time: float = 0.0
        self._process = None
        self._stop_event = None
        self._sampler_thread = None
        self._lock = threading.Lock()
        self._peak_mb: float = 0.0

    def _sample_memory(self, process, stop_event: threading.Event) -> None:
        """Sample process RSS until the stop event is set."""
        while not stop_event.wait(self._SAMPLE_INTERVAL_SEC):
            try:
                rss_mb = process.memory_info().rss / (1024 * 1024)
            except Exception:
                continue
            with self._lock:
                if rss_mb > self._peak_mb:
                    self._peak_mb = rss_mb

    def __enter__(self):
        """Start profiling and the background memory sampler."""
        self._start_time = time.perf_counter()
        self._process = psutil.Process()
        self.start_memory_mb = self._process.memory_info().rss / (1024 * 1024)
        self._peak_mb = self.start_memory_mb
        self._stop_event = threading.Event()
        self._sampler_thread = threading.Thread(
            target=self._sample_memory,
            args=(self._process, self._stop_event),
            daemon=True,
        )
        self._sampler_thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop profiling and calculate final metrics."""
        self._stop_event.set()
        if self._sampler_thread is not None:
            self._sampler_thread.join(timeout=1.0)

        try:
            current_memory = self._process.memory_info().rss / (1024 * 1024)
        except Exception:
            current_memory = self._peak_mb

        with self._lock:
            if current_memory > self._peak_mb:
                self._peak_mb = current_memory
            peak_memory = self._peak_mb

        self.elapsed_time = time.perf_counter() - self._start_time
        self.peak_memory_mb = peak_memory
        self.peak_memory_delta_mb = max(peak_memory - self.start_memory_mb, 0.0)
        return False
    
    def to_dict(self) -> Dict[str, float]:
        """Convert profiler results to dictionary.
        
        Returns:
            Dictionary with elapsed_time and peak_memory_mb keys.
        """
        return {
            "elapsed_time": self.elapsed_time,
            "peak_memory_mb": self.peak_memory_mb,
        }


@contextmanager
def profile_resource_usage():
    """Context manager for profiling resource usage.
    
    Usage:
        with profile_resource_usage() as profiler:
            # Your code here
            pass
        print(f"Time: {profiler.elapsed_time:.2f}s")
        print(f"Peak memory: {profiler.peak_memory_mb:.2f}MB")
    
    Yields:
        ResourceProfiler instance with elapsed_time and peak_memory_mb.
    """
    profiler = ResourceProfiler()
    with profiler:
        yield profiler


def get_system_info() -> Dict[str, Any]:
    """Get system information for profiling context.
    
    Returns:
        Dictionary with system information.
    """
    cpu_info = {
        "cpu_count": psutil.cpu_count(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_freq": psutil.cpu_freq()._asdict() if psutil.cpu_freq() else None,
    }
    
    memory = psutil.virtual_memory()
    memory_info = {
        "total_gb": memory.total / (1024 ** 3),
        "available_gb": memory.available / (1024 ** 3),
        "percent_used": memory.percent,
    }
    
    return {
        "cpu": cpu_info,
        "memory": memory_info,
        "platform": psutil.os.name,
    }


def _unwrap_estimator(model: Any) -> Any:
    """Return the underlying estimator/module when a wrapper is provided."""
    inner = getattr(model, "model", None)
    if inner is None:
        inner = getattr(model, "module", model)
    return inner


def parameter_count(model: Any) -> int:
    """Count trainable parameters for PyTorch models.

    Args:
        model: Wrapper or raw estimator. Sklearn estimators and any other
            non-PyTorch object report 0 parameters.

    Returns:
        Total number of parameters, or 0 on any failure.
    """
    try:
        inner = _unwrap_estimator(model)
        if hasattr(inner, "parameters"):
            return int(sum(p.numel() for p in inner.parameters()))
        return 0
    except Exception:
        return 0


def model_size_mb(model: Any) -> float:
    """Estimate model size in megabytes.

    For PyTorch models the size is derived from parameter storage; for other
    estimators it falls back to the pickled representation.

    Args:
        model: Wrapper or raw estimator.

    Returns:
        Model size in megabytes, or 0.0 on any failure.
    """
    try:
        inner = _unwrap_estimator(model)
        if hasattr(inner, "parameters"):
            size_bytes = sum(
                p.numel() * p.element_size() for p in inner.parameters()
            )
        else:
            size_bytes = len(pickle.dumps(inner))
        return size_bytes / (1024 ** 2)
    except Exception:
        return 0.0


# Profiling decorator
def profile_function(func):
    """Decorator to profile function execution.
    
    Usage:
        @profile_function
        def my_function():
            pass
        
        result, profiler = my_function()
        print(f"Time: {profiler.elapsed_time:.2f}s")
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with profile_resource_usage() as profiler:
            result = func(*args, **kwargs)
        return result, profiler
    return wrapper


# Evaluation metrics
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Root Mean Squared Error.
    
    Args:
        y_true: True values.
        y_pred: Predicted values.
        
    Returns:
        RMSE value.
    """
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Absolute Error.
    
    Args:
        y_true: True values.
        y_pred: Predicted values.
        
    Returns:
        MAE value.
    """
    return np.mean(np.abs(y_true - y_pred))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate the Symmetric Mean Absolute Percentage Error (sMAPE).

    The result is expressed as a percentage in [0, 100]. Each sample
    contributes a term 2 * |y_true - y_pred| / (|y_true| + |y_pred|).
    Terms with a zero denominator contribute 0, so a 0/0 comparison
    counts as 0 while a single-zero comparison counts as 2 (i.e. 200%).

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        sMAPE value as a percentage.

    Raises:
        ValueError: If y_true and y_pred do not have the same shape after
            flattening.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    if y_true.shape != y_pred.shape:
        raise ValueError(
            "y_true and y_pred must have the same shape, "
            f"got {y_true.shape} and {y_pred.shape}"
        )

    denom = np.abs(y_true) + np.abs(y_pred)
    diff = np.abs(y_true - y_pred)
    terms = np.divide(
        2.0 * diff,
        denom,
        out=np.zeros_like(denom, dtype=float),
        where=denom != 0,
    )
    return float(100.0 * np.mean(terms))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate NASA Scoring Function.
    
    The NASA scoring function penalizes overestimation more severely
    than underestimation, as overestimation can lead to catastrophic failure.
    
    Reference:
        Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008).
        Damage propagation modeling for aircraft engine run-to-failure simulation.
        In Proceedings of the 1st International Conference on Prognostics and Health
        Management (PHM 2008). San Diego, CA.
    
    Formula:
        d_i = y_pred_i - y_true_i
        
        If d_i < 0 (underestimation):  s_i = exp(-d_i / 13) - 1
        If d_i >= 0 (overestimation):  s_i = exp(d_i / 10) - 1
        
        NASA Score = sum(s_i)
    
    Args:
        y_true: True RUL values.
        y_pred: Predicted RUL values.
        
    Returns:
        NASA score (lower is better).
    """
    d = y_pred - y_true
    scores = np.where(
        d < 0,
        np.exp(-d / 13) - 1,  # Underestimation
        np.exp(d / 10) - 1    # Overestimation 
    )
    return np.sum(scores)
