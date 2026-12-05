"""Tests for runtime configuration and environment introspection."""

import json
import os

from src.utils.runtime import (
    THREAD_ENV_VARS,
    configure_threads,
    get_runtime_info,
)


class TestConfigureThreads:
    """Tests for configure_threads."""

    def test_sets_all_unset_thread_variables(self, monkeypatch):
        """Unset thread variables are set to the requested limit."""
        for var in THREAD_ENV_VARS:
            monkeypatch.delenv(var, raising=False)

        resolved = configure_threads(limit=3)

        assert resolved == {var: "3" for var in THREAD_ENV_VARS}
        for var in THREAD_ENV_VARS:
            assert os.environ[var] == "3"

    def test_preserves_existing_values(self, monkeypatch):
        """Existing environment values are respected via setdefault."""
        for var in THREAD_ENV_VARS:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("OMP_NUM_THREADS", "7")

        resolved = configure_threads(limit=1)

        assert resolved["OMP_NUM_THREADS"] == "7"
        assert resolved["MKL_NUM_THREADS"] == "1"
        assert resolved["OPENBLAS_NUM_THREADS"] == "1"
        assert resolved["NUMEXPR_NUM_THREADS"] == "1"


class TestGetRuntimeInfo:
    """Tests for get_runtime_info."""

    def setup_method(self):
        """Clear the cache so each test sees the current environment."""
        get_runtime_info.cache_clear()

    def test_returns_expected_sections(self):
        """Runtime info contains system, threads and gpu sections."""
        info = get_runtime_info()

        assert set(info.keys()) >= {"system", "threads", "gpu"}
        assert set(info["system"].keys()) >= {
            "cpu_count",
            "cpu_count_logical",
            "cpu_freq",
            "cpu_model",
            "platform",
            "release",
            "machine",
            "python_version",
            "ram_total_gb",
            "ram_available_gb",
        }
        assert set(info["threads"].keys()) == set(THREAD_ENV_VARS)
        assert "available" in info["gpu"]

    def test_is_json_serializable(self):
        """All runtime values can be serialized to JSON."""
        info = get_runtime_info()

        serialized = json.dumps(info)

        assert isinstance(serialized, str)
        assert json.loads(serialized)["system"]["ram_total_gb"] > 0
