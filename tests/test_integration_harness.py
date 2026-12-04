# Copyright 2026 GridFM Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the two-mode integration test harness in integrationtests/."""

import json

import pytest

from integrationtests import test_base_set as it


@pytest.fixture
def baseline_file(tmp_path, monkeypatch):
    path = tmp_path / "calibration_baseline.json"
    monkeypatch.setenv("GRIDFM_CALIBRATION_BASELINE", str(path))
    return path


def test_metrics_equal():
    keys = ["a", "b"]
    assert it.metrics_equal({"a": 1.0, "b": 2.0}, {"a": 1.0, "b": 2.0 + 1e-11}, keys)
    assert not it.metrics_equal({"a": 1.0, "b": 2.0}, {"a": 1.0, "b": 2.1}, keys)
    assert not it.metrics_equal({"a": 1.0}, {"a": 1.0, "b": 2.0}, keys)


def test_equivalence_calibrate_stops_early_when_deterministic(baseline_file):
    calls = []

    def run_once(run_name, seed):
        calls.append((run_name, seed))
        return {"m": 1.0}

    it._run_integration_test(
        test_key="pf",
        label="PF",
        metric_keys=["m"],
        run_once=run_once,
        test_mode=it.MODE_EQUIVALENCE,
        calibrate_runs=5,
        ci_level=0.995,
        calibrate_pad=0.01,
    )

    assert len(calls) == 2
    assert all(seed is None for _, seed in calls)
    assert it.read_baseline_deterministic("pf") is True
    bounds = it.read_baseline("pf")
    assert bounds["m"] == pytest.approx((0.99, 1.01))


def test_equivalence_calibrate_runs_all_when_noisy(baseline_file):
    values = [1.0, 1.1, 0.9, 1.05, 0.95]
    calls = []

    def run_once(run_name, seed):
        calls.append((run_name, seed))
        return {"m": values[len(calls) - 1]}

    it._run_integration_test(
        test_key="pf",
        label="PF",
        metric_keys=["m"],
        run_once=run_once,
        test_mode=it.MODE_EQUIVALENCE,
        calibrate_runs=5,
        ci_level=0.995,
        calibrate_pad=0.01,
    )

    assert len(calls) == 5
    assert it.read_baseline_deterministic("pf") is False


def test_equivalence_assert_skips_retries_when_deterministic(baseline_file):
    it.write_baseline("pf", {"m": (0.99, 1.01)}, deterministic=True)
    calls = []

    def run_once(run_name, seed):
        calls.append(run_name)
        return {"m": 1.5}

    with pytest.raises(AssertionError, match="outside calibrated bounds"):
        it._run_integration_test(
            test_key="pf",
            label="PF",
            metric_keys=["m"],
            run_once=run_once,
            test_mode=it.MODE_EQUIVALENCE,
            calibrate_runs=0,
            ci_level=0.995,
            calibrate_pad=0.01,
        )

    assert calls == ["run1"]


def test_equivalence_assert_stops_on_duplicate_retry_for_legacy_baseline(baseline_file):
    # Legacy baseline without the "deterministic" key.
    it.write_baseline("pf", {"m": (0.99, 1.01)})
    calls = []

    def run_once(run_name, seed):
        calls.append(run_name)
        return {"m": 1.5}

    with pytest.raises(AssertionError, match="outside calibrated bounds"):
        it._run_integration_test(
            test_key="pf",
            label="PF",
            metric_keys=["m"],
            run_once=run_once,
            test_mode=it.MODE_EQUIVALENCE,
            calibrate_runs=0,
            ci_level=0.995,
            calibrate_pad=0.01,
        )

    assert calls == ["run1", "retry2"]


def test_equivalence_assert_retries_and_passes_when_noisy(baseline_file):
    it.write_baseline("pf", {"m": (0.99, 1.01)}, deterministic=False)
    outputs = [1.2, 1.15, 1.0]
    calls = []

    def run_once(run_name, seed):
        calls.append(run_name)
        return {"m": outputs[len(calls) - 1]}

    it._run_integration_test(
        test_key="pf",
        label="PF",
        metric_keys=["m"],
        run_once=run_once,
        test_mode=it.MODE_EQUIVALENCE,
        calibrate_runs=0,
        ci_level=0.995,
        calibrate_pad=0.01,
    )

    assert calls == ["run1", "retry2", "retry3"]


def test_multi_seed_calibrate_and_eval_passes_on_improvement(baseline_file, capsys):
    # Seed equivalence baseline first to verify multi-seed does not clobber it.
    it.write_baseline("opf", {"m": (0.99, 1.01)}, deterministic=True)

    cal_seeds = []

    def run_cal(run_name, seed):
        cal_seeds.append(seed)
        return {"m": 1.0 + 0.01 * seed}

    it._run_integration_test(
        test_key="opf",
        label="OPF",
        metric_keys=["m"],
        run_once=run_cal,
        test_mode=it.MODE_MULTI_SEED,
        calibrate_runs=3,
        ci_level=0.995,
        calibrate_pad=0.01,
    )

    assert cal_seeds == [0, 1, 2]
    data = json.loads(baseline_file.read_text())
    assert "opf" in data["bounds"]
    assert data["multi_seed"]["opf"]["seeds"] == [0, 1, 2]

    # Improvement (below lower bound) must pass in multi-seed mode.
    eval_seeds = []

    def run_eval_better(run_name, seed):
        eval_seeds.append(seed)
        return {"m": 0.5 + 0.01 * seed}

    it._run_integration_test(
        test_key="opf",
        label="OPF",
        metric_keys=["m"],
        run_once=run_eval_better,
        test_mode=it.MODE_MULTI_SEED,
        calibrate_runs=0,
        ci_level=0.995,
        calibrate_pad=0.01,
    )

    assert eval_seeds == [0, 1, 2]
    out = capsys.readouterr().out
    assert "| Metric | Baseline mean [min–max] |" in out
    assert "BETTER" in out


def test_multi_seed_eval_fails_on_regression(baseline_file, capsys):
    it.write_multi_seed_baseline(
        "opf",
        [0, 1, 2],
        {0: {"m": 1.0}, 1: {"m": 1.0}, 2: {"m": 1.0}},
        {"m": (0.99, 1.01)},
    )

    def run_eval_worse(run_name, seed):
        return {"m": 1.5}

    with pytest.raises(AssertionError, match="exceeds calibrated upper bound"):
        it._run_integration_test(
            test_key="opf",
            label="OPF",
            metric_keys=["m"],
            run_once=run_eval_worse,
            test_mode=it.MODE_MULTI_SEED,
            calibrate_runs=0,
            ci_level=0.995,
            calibrate_pad=0.01,
        )

    assert "REGRESSION" in capsys.readouterr().out


def test_write_baseline_clears_stale_deterministic_flag(baseline_file):
    it.write_baseline("pf", {"m": (0.99, 1.01)}, deterministic=True)
    assert it.read_baseline_deterministic("pf") is True
    it.write_baseline("pf", {"m": (0.99, 1.01)}, deterministic=None)
    assert it.read_baseline_deterministic("pf") is False


def test_execute_and_live_output_caps_threads_only_on_cuda(monkeypatch):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)

    captured = {}

    def fake_run(cmd, *, text, shell, check, env):
        captured["env"] = env

    monkeypatch.setattr(it.subprocess, "run", fake_run)

    monkeypatch.setattr(it, "_has_cuda", lambda: True)
    it.execute_and_live_output("echo ok")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert captured["env"][var] == "1"

    # Caller override is preserved via setdefault.
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    it.execute_and_live_output("echo ok")
    assert captured["env"]["OMP_NUM_THREADS"] == "4"

    # CPU-only runs do not pin the main process to 1 thread.
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(it, "_has_cuda", lambda: False)
    it.execute_and_live_output("echo ok")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert var not in captured["env"]
