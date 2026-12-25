"""Behaviour of the utils package: errors, data, config, profiling, cache, breaker."""

import json
import time

import numpy as np
import pandas as pd
import pytest

from utils.cache_manager import CacheManager, cached
from utils.circuit_breaker_utils import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerOpenException,
    CircuitBreakerState,
    CircuitBreakerTimeoutException,
)
from utils.config_manager import ConfigManager
from utils.data_validation import DataPreprocessor, DataValidator, ValidationConfig
from utils.error_handler import (
    APGIError,
    ErrorCategory,
    ErrorHandler,
    ErrorSeverity,
    handle_error,
    retry_on_error,
)
from utils.performance_profiler import PerformanceProfiler


class TestErrors:
    def test_handler_counts_and_calls_back(self):
        handler, seen = ErrorHandler(), []
        handler.register_handler(ErrorCategory.DATA, seen.append)
        for category in (ErrorCategory.DATA, ErrorCategory.DATA, ErrorCategory.IO):
            error = handler.handle_error(category, ErrorSeverity.LOW, "NO_SUCH_TEMPLATE")
            assert isinstance(error, APGIError)
        stats = handler.get_error_statistics()
        assert stats["total_errors"] == 3
        assert stats["most_frequent_category"] == "DATA"
        assert [info.code for info in seen] == ["NO_SUCH_TEMPLATE"] * 2

    def test_handle_error_wraps_and_reraises(self):
        original = ValueError("bad value")
        wrapped = handle_error(original, context={"where": "test"})
        assert wrapped.original_error is original
        assert wrapped.to_dict()["context"] == {"where": "test"}
        with pytest.raises(APGIError, match="bad value"):
            handle_error(original, reraise=True)

    def test_retry(self):
        calls = []

        @retry_on_error(max_retries=2, delay=0, exceptions=(OSError,))
        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise OSError("again")
            return "done"

        assert flaky() == "done"
        assert len(calls) == 3


class TestData:
    @staticmethod
    def frame(n=100):
        return pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=n, freq="10ms"),
                "eeg_fz": np.sin(np.arange(n) / 5),
                "pupil_diameter": np.full(n, 4.0),
                "eda": np.linspace(1, 2, n),
            }
        )

    def test_file_validation(self, tmp_path):
        self.frame().to_csv(tmp_path / "good.csv", index=False)
        self.frame().drop(columns="eda").to_csv(tmp_path / "bad.csv", index=False)
        validator = DataValidator()
        assert validator.validate_file_format(tmp_path / "good.csv")["format_valid"]
        assert "eda" in str(validator.validate_file_format(tmp_path / "bad.csv")["errors"])
        assert validator.validate_file_format(tmp_path / "none.csv")["errors"]

    def test_quality_counts_missing(self):
        frame = self.frame()
        frame.loc[:9, "eda"] = np.nan
        quality = DataValidator(config=ValidationConfig()).validate_data_quality(frame)
        assert quality["missing_data"]["eda"] == {"count": 10, "percentage": 10.0}

    def test_resample_rate_is_in_hertz(self):
        # 100 Hz for one second, down to 20 Hz: 20 rows, each the mean of 5
        frame = self.frame().assign(label="rest")
        out = DataPreprocessor().resample_data(frame, 20)
        assert len(out) == 20
        assert out["timestamp"].diff().dropna().unique() == [pd.Timedelta("50ms")]
        assert out["eda"][0] == pytest.approx(frame["eda"][:5].mean())
        assert set(out["label"]) == {"rest"}
        with pytest.raises(ValueError):
            DataPreprocessor().resample_data(frame, 0)

    def test_loaded_csv_can_be_resampled(self, tmp_path):
        self.frame().to_csv(tmp_path / "x.csv", index=False)
        pre = DataPreprocessor()
        assert len(pre.resample_data(pre.load_data(tmp_path / "x.csv"), 10)) == 10


class TestConfig:
    def test_change_save_and_reload(self, tmp_path):
        path = tmp_path / "config.json"
        manager = ConfigManager(str(path))
        manager.set_parameter("model", "tau_S", "0.4")
        manager.save_config()
        assert ConfigManager(str(path)).get_config("model").tau_S == 0.4

    def test_out_of_range_and_unknown_are_refused(self, tmp_path):
        manager = ConfigManager(str(tmp_path / "config.json"))
        for section, name, value in (("model", "tau_S", 9.0), ("model", "x", 1), ("x", "y", 1)):
            with pytest.raises(ValueError):
                manager.set_parameter(section, name, value)

    @pytest.mark.parametrize("text", ["{not json", '{"model": {"tau_S": 99}}'])
    def test_bad_file_falls_back_to_defaults(self, tmp_path, text):
        path = tmp_path / "config.json"
        path.write_text(text)
        default = ConfigManager(str(tmp_path / "other.json")).get_config("model").tau_S
        assert ConfigManager(str(path)).get_config("model").tau_S == default
        assert path.read_text() == text  # the user's file is left as it was


class TestProfiler:
    def test_function_and_context(self):
        profiler = PerformanceProfiler()
        try:

            @profiler.profile_function("math")
            def half(x):
                return 1 / x

            assert half(2) == 0.5
            with pytest.raises(ZeroDivisionError):
                half(0)
            (profile,) = profiler.function_profiles.values()
            assert (profile.call_count, profile.errors) == (2, 1)
            assert len(profiler.get_metrics_by_category("math")) == 2
            with profiler.profile_context("block"):
                pass
            assert profiler.get_metrics_by_category("context")[0].name == "block"
        finally:
            profiler.system_monitor.stop_monitoring()


class TestCache:
    @pytest.fixture
    def cache(self, tmp_path):
        return CacheManager(tmp_path / "cache")

    @pytest.mark.parametrize("value", ["text", {"a": [1, 2.5, None]}, (1, 2), {1: "int key"}, 0])
    def test_round_trip(self, cache, value):
        cache.set("k", value)
        back = cache.get("k")
        assert back == value and type(back) is type(value)
        assert cache.get_stats()["hits"] == 1

    def test_arrays_and_frames(self, cache):
        frame = pd.DataFrame({"a": [1, 2]})
        cache.set("k", frame)
        pd.testing.assert_frame_equal(cache.get("k"), frame)

    def test_a_new_value_replaces_one_of_another_format(self, cache):
        cache.set("k", "json value")
        cache.set("k", np.arange(3))
        np.testing.assert_array_equal(cache.get("k"), np.arange(3))
        assert cache.delete("k") and cache.get("k") is None

    def test_expiry(self, cache):
        cache.set("short", 1, ttl=0.05)
        cache.set("also", 2, ttl=0.05)
        cache.set("long", 3, ttl=60)
        assert cache.get("short") == 1
        time.sleep(0.06)
        assert cache.get("short") is None
        cache.cleanup_expired()
        assert cache.get("long") == 3
        assert cache.get_stats()["total_entries"] == 1

    def test_eviction_drops_the_least_recently_used(self, tmp_path):
        cache = CacheManager(tmp_path / "c", max_size_mb=1)
        for name in ("a", "b", "c"):
            cache.set(name, "x" * 400_000)
            time.sleep(0.01)
        assert cache.get("a") is None
        assert cache.get("c") is not None
        assert sum(f.stat().st_size for f in cache.cache_dir.iterdir()) < 1024**2

    def test_clear_leaves_other_files(self, cache):
        (cache.cache_dir / "results.json").write_text("{}")
        cache.set("k", 1)
        cache.clear()
        assert cache.get("k") is None
        assert (cache.cache_dir / "results.json").exists()

    def test_corrupt_entry_is_a_miss(self, cache):
        cache.set("k", 1)
        for path in cache.cache_dir.glob("*.json"):
            if path != cache.metadata_file:
                path.write_text("{")
        assert cache.get("k", "default") == "default"

    def test_decorator_caches_none(self, cache):
        calls = []

        @cached(cache_manager=cache)
        def nothing(x):
            calls.append(x)

        assert nothing(1) is None and nothing(1) is None
        assert calls == [1]

    def test_survives_a_restart(self, cache):
        cache.set("k", {"v": 1})
        assert CacheManager(cache.cache_dir).get("k") == {"v": 1}
        assert json.loads(cache.metadata_file.read_text())


class TestCircuitBreaker:
    @staticmethod
    def fail():
        raise ValueError("down")

    def breaker(self, **config):
        return CircuitBreaker(CircuitBreakerConfig(name="test", **config))

    def test_opens_and_recovers(self):
        breaker = self.breaker(failure_threshold=2, recovery_timeout=0.05, success_threshold=2)
        for _ in range(2):
            with pytest.raises(ValueError):
                breaker.call(self.fail)
        with pytest.raises(CircuitBreakerOpenException):
            breaker.call(lambda: 1)
        time.sleep(0.06)
        assert breaker.call(lambda: 1) == 1
        assert breaker.state == CircuitBreakerState.HALF_OPEN
        breaker.call(lambda: 1)
        assert breaker.state == CircuitBreakerState.CLOSED

    def test_failed_probe_opens_again(self):
        breaker = self.breaker(failure_threshold=1, recovery_timeout=0.05)
        with pytest.raises(ValueError):
            breaker.call(self.fail)
        time.sleep(0.06)
        with pytest.raises(ValueError):
            breaker.call(self.fail)
        assert breaker.state == CircuitBreakerState.OPEN

    def test_timeout_returns_promptly(self):
        breaker = self.breaker(timeout=0.05)
        started = time.monotonic()
        with pytest.raises(CircuitBreakerTimeoutException):
            breaker.call(time.sleep, 1)
        assert time.monotonic() - started < 0.7
