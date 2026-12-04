import pytest
import subprocess
import os
import glob
import json
import platform
import warnings
import importlib.metadata as importlib_metadata
import pandas as pd
import yaml
import shutil
import zipfile
import gdown
import tempfile
import numpy as np
from scipy import stats


def _cpu_model() -> str:
    """Best-effort CPU model string.

    Linux: /proc/cpuinfo (platform.processor() is usually empty).
    macOS: sysctl machdep.cpu.brand_string (platform.processor() is just "arm").
    """
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def environment_fingerprint() -> dict:
    """
    Capture the full hardware + software stack that can shift training numerics.

    Calibrated metric bounds are only valid for the environment they were
    measured in; this fingerprint lets the assertion run detect (and warn about)
    a mismatched baseline. See compute_bounds / read_baseline.
    """
    fp = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "cpu": _cpu_model(),
        "gpus": [],
        "cuda": None,
        "cudnn": None,
    }
    for pkg in ("torch", "numpy", "scipy", "gridfm_graphkit", "gridfm_datakit"):
        try:
            fp[f"{pkg}_version"] = importlib_metadata.version(pkg.replace("_", "-"))
        except importlib_metadata.PackageNotFoundError:
            fp[f"{pkg}_version"] = None
    try:
        import torch

        fp["cuda"] = torch.version.cuda
        if torch.backends.cudnn.is_available():
            fp["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            fp["gpus"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
    except Exception:
        pass
    return fp


def warn_on_fingerprint_mismatch(saved: dict, current: dict) -> None:
    """Emit a loud warning listing every field that differs (warn-and-proceed)."""
    if not saved:
        warnings.warn(
            "Calibration baseline has no environment fingerprint; cannot verify "
            "it was calibrated on this machine.",
            stacklevel=2,
        )
        return
    diffs = []
    for key in sorted(set(saved) | set(current)):
        if saved.get(key) != current.get(key):
            diffs.append(
                f"    {key}: baseline={saved.get(key)!r}  current={current.get(key)!r}",
            )
    if diffs:
        warnings.warn(
            "Calibration baseline was measured in a DIFFERENT environment; "
            "metric bounds may not hold here. Re-run `pytest integrationtests --calibrate` "
            "(or `--calibrate N`) on the unchanged code to "
            "recalibrate on this machine before making changes. Differing fields:\n"
            + "\n".join(diffs),
            stacklevel=2,
        )


# Machine-specific calibrated metric bounds are written/read here. The bounds
# depend on hardware, CUDA/cuDNN and library versions, so this file is NOT
# committed -- each machine calibrates its own baseline before asserting.
# Override the location with the GRIDFM_CALIBRATION_BASELINE env var.
DEFAULT_BASELINE_PATH = os.path.join(
    os.path.dirname(__file__),
    "calibration_baseline.json",
)

MODE_EQUIVALENCE = "equivalence"
MODE_MULTI_SEED = "multi-seed"
DETERMINISM_ATOL = 1e-9
MAX_RETRIES = 5


def baseline_path() -> str:
    return os.environ.get("GRIDFM_CALIBRATION_BASELINE", DEFAULT_BASELINE_PATH)


def metrics_equal(
    a: dict,
    b: dict,
    metric_keys: list,
    atol: float = DETERMINISM_ATOL,
) -> bool:
    """Return True when every metric in ``metric_keys`` matches within ``atol``."""
    return all(
        k in a and k in b and abs(float(a[k]) - float(b[k])) <= atol
        for k in metric_keys
    )


def compute_bounds(
    all_runs: list,
    metric_keys: list,
    confidence_interval: float,
    pad: float,
) -> dict:
    """
    Compute per-metric (lo, hi) bounds from calibration runs.

    lo/hi = mean +/- max(student-t margin of error, pad * |mean|)

    The ``pad`` floor keeps the interval from collapsing to zero width when the
    std across same-machine deterministic runs is (near) zero, while metrics
    whose mean is exactly 0 (hard physical constraints) stay exactly (0, 0).
    """
    n = len(all_runs)
    alpha_half = (1 + confidence_interval) / 2
    t_crit = stats.t.ppf(alpha_half, df=max(n - 1, 1))
    bounds = {}
    for key in metric_keys:
        values = [run[key] for run in all_runs if key in run]
        if not values:
            continue
        arr = np.array(values, dtype=float)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        me = t_crit * std / np.sqrt(len(arr))  # student-t margin of error
        half_width = max(me, pad * abs(mean))
        bounds[key] = (mean - half_width, mean + half_width)
    return bounds


def write_baseline(
    test_key: str,
    bounds: dict,
    *,
    deterministic: bool | None = None,
) -> None:
    """Merge this test's calibrated equivalence bounds into the baseline JSON on disk.

    Each test's bounds are stamped with the environment fingerprint they were
    calibrated in, stored *per test* under ``fingerprints[test_key]``. Only the
    current ``test_key`` is touched; other tests' bounds and fingerprints are
    left untouched.
    """
    path = baseline_path()
    data = {}
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
    data.setdefault("bounds", {})
    data.setdefault("fingerprints", {})
    data.pop("fingerprint", None)
    data["bounds"][test_key] = {k: list(v) for k, v in bounds.items()}
    data["fingerprints"][test_key] = environment_fingerprint()
    if deterministic is not None:
        data.setdefault("deterministic", {})
        data["deterministic"][test_key] = bool(deterministic)
    elif "deterministic" in data:
        data["deterministic"].pop(test_key, None)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    print(f"\nCalibrated bounds for '{test_key}' written to {path}")


def read_baseline(test_key: str) -> dict:
    """Load this test's calibrated equivalence bounds, or fail with a hint.

    Warns (but proceeds) if the baseline's environment fingerprint differs from
    the current machine's.
    """
    path = baseline_path()
    assert os.path.exists(path), (
        f"No calibration baseline at {path}. Bounds are machine-specific -- "
        f"calibrate on THIS machine first before making changes to the code:\n"
        f"    pytest integrationtests --calibrate -s"
    )
    with open(path, "r") as f:
        data = json.load(f)
    bounds = data.get("bounds", {})
    assert test_key in bounds, (
        f"Baseline {path} has no entry for '{test_key}'. Calibrate on this "
        f"machine first:\n"
        f"    pytest integrationtests --calibrate -s"
    )
    saved_fp = data.get("fingerprints", {}).get(test_key, data.get("fingerprint", {}))
    warn_on_fingerprint_mismatch(saved_fp, environment_fingerprint())
    return {k: tuple(v) for k, v in bounds[test_key].items()}


def read_baseline_deterministic(test_key: str) -> bool:
    """Return True if calibration recorded that ``test_key`` is deterministic here."""
    path = baseline_path()
    if not os.path.exists(path):
        return False
    with open(path, "r") as f:
        data = json.load(f)
    return bool(data.get("deterministic", {}).get(test_key, False))


def write_multi_seed_baseline(
    test_key: str,
    seeds: list[int],
    runs_by_seed: dict[int, dict],
    bounds: dict,
) -> None:
    """Save multi-seed baseline runs and bounds under ``multi_seed[test_key]``."""
    path = baseline_path()
    data = {}
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
    data.setdefault("multi_seed", {})
    data["multi_seed"][test_key] = {
        "seeds": list(seeds),
        "runs": {str(s): runs_by_seed[s] for s in seeds},
        "bounds": {k: list(v) for k, v in bounds.items()},
        "fingerprint": environment_fingerprint(),
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    print(f"\nMulti-seed baseline for '{test_key}' (seeds={seeds}) written to {path}")


def read_multi_seed_baseline(test_key: str) -> dict:
    """Load this test's multi-seed baseline, or fail with a calibration hint."""
    path = baseline_path()
    assert os.path.exists(path), (
        f"No calibration baseline at {path}. Calibrate on main first:\n"
        f"    pytest integrationtests --mode multi-seed --calibrate -s"
    )
    with open(path, "r") as f:
        data = json.load(f)
    entry = data.get("multi_seed", {}).get(test_key)
    assert entry is not None, (
        f"Baseline {path} has no multi-seed entry for '{test_key}'. Calibrate "
        f"on main first:\n"
        f"    pytest integrationtests --mode multi-seed --calibrate -s"
    )
    warn_on_fingerprint_mismatch(
        entry.get("fingerprint", {}),
        environment_fingerprint(),
    )
    return {
        "seeds": [int(s) for s in entry["seeds"]],
        "runs": {int(s): v for s, v in entry["runs"].items()},
        "bounds": {k: tuple(v) for k, v in entry["bounds"].items()},
    }


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def execute_and_live_output(cmd) -> None:
    env = os.environ.copy()
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # On GPU runs, cap BLAS/OpenMP threads to 1 for the training subprocess so
    # spawned DataLoader workers do not oversubscribe CPU cores. Leave CPU-only
    # runs at the system default so intra-op parallelism is not throttled.
    if _has_cuda():
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
    subprocess.run(cmd, text=True, shell=True, check=True, env=env)


def collect_metrics_from_log(log_base: str, metric_keys: list) -> dict:
    """Find the latest run's metrics CSV and return a dict of {metric: value}."""
    exp_dirs = glob.glob(os.path.join(log_base, "*"))
    assert len(exp_dirs) > 0, f"No experiment directories found in {log_base}/"
    latest_exp_dir = sorted(exp_dirs, key=os.path.getctime)[-1]
    run_dirs = glob.glob(os.path.join(latest_exp_dir, "*"))
    assert len(run_dirs) > 0, f"No run directories found in {latest_exp_dir}"
    latest_run_dir = max(run_dirs, key=os.path.getmtime)
    metrics_file = os.path.join(
        latest_run_dir,
        "artifacts",
        "test",
        "case14_ieee_metrics.csv",
    )
    assert os.path.exists(metrics_file), f"Metrics file not found: {metrics_file}"
    df = pd.read_csv(metrics_file)
    return dict(zip(df["Metric"], df["Value"].astype(float)))


def print_calibration_stats(
    all_runs: list,
    metric_keys: list,
    bounds: dict,
    confidence_interval: float = 0.995,
) -> None:
    """
    Print per-metric stats across calibration runs:
      - mean and std with Bessel's correction (ddof=1)
      - the calibrated (lo, hi) bounds as computed by ``compute_bounds``

    The lo/hi columns are the SAME bounds that get written to the baseline and
    asserted against -- they are not recomputed here. This keeps the printed
    interval coherent with the enforced one (in particular it reflects the
    ``--pad`` floor, so deterministic near-zero-std runs still show a non-zero
    width instead of a collapsed ``lo == hi == mean``).

    Args:
        all_runs: list of per-run metric dicts
        metric_keys: list of metric names to report
        bounds: {metric: (lo, hi)} as returned by ``compute_bounds``
        confidence_interval: confidence level used to compute ``bounds`` (for
            display in the header only).
    """
    n = len(all_runs)
    ci_pct = f"{confidence_interval * 100:g}"
    col_w = max(len(k) for k in metric_keys) + 2
    header = f"  {'Metric':<{col_w}}  {'Mean':>10}  {'Std(ddof=1)':>12}  {f'Bound {ci_pct}% lo':>12}  {f'Bound {ci_pct}% hi':>12}"
    print(f"\n===== Calibration Results (n={n}, CI={confidence_interval}) =====")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for key in metric_keys:
        values = [run[key] for run in all_runs if key in run]
        if not values or key not in bounds:
            print(f"  {key:<{col_w}}  {'no data':>10}")
            continue
        arr = np.array(values, dtype=float)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        lo, hi = bounds[key]
        print(
            f"  {key:<{col_w}}  {mean:>10.4f}  {std:>12.4f}  {lo:>12.4f}  {hi:>12.4f}",
        )
    print("=" * (len(header)) + "\n")


def prepare_training_config(seed: int | None = None):
    """
    Modify the PF training config to set epochs to 20, hidden_size to 12, and workers to 8.
    """
    config_path = "examples/config/HGNS_PF_datakit_case14.yaml"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if "training" not in config:
        config["training"] = {}
    if "model" not in config:
        config["model"] = {}
    if "data" not in config:
        config["data"] = {}

    config["training"]["epochs"] = 20
    config["model"]["hidden_size"] = 12
    config["data"]["workers"] = 8
    if seed is not None:
        config["seed"] = int(seed)

    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(
        f"Training config updated: epochs={config['training']['epochs']}, "
        f"hidden_size={config['model']['hidden_size']}, "
        f"workers={config['data']['workers']}, seed={config.get('seed')}",
    )

    return config_path


def prepare_opf_training_config(seed: int | None = None):
    """
    Modify the OPF training config to set epochs to 20, hidden_size to 12, and workers to 8.
    """
    config_path = "examples/config/HGNS_OPF_datakit_case14.yaml"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if "training" not in config:
        config["training"] = {}
    if "model" not in config:
        config["model"] = {}
    if "data" not in config:
        config["data"] = {}

    config["training"]["epochs"] = 20
    config["model"]["hidden_size"] = 12
    config["data"]["workers"] = 8
    if seed is not None:
        config["seed"] = int(seed)

    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(
        f"OPF training config updated: epochs={config['training']['epochs']}, "
        f"hidden_size={config['model']['hidden_size']}, "
        f"workers={config['data']['workers']}, seed={config.get('seed')}",
    )

    return config_path


def print_equivalence_report(
    metrics: dict,
    checks: dict,
    attempt: int,
) -> list[str]:
    """Print every metric against its two-sided bounds and return failure messages."""
    failures = []
    print(f"\n===== Equivalence Check (attempt {attempt}) =====")
    for metric_name, (lo, hi) in checks.items():
        if metric_name not in metrics:
            msg = f"Metric '{metric_name}' not found in CSV"
            print(f"  {metric_name}: MISSING")
            failures.append(msg)
            continue
        value = metrics[metric_name]
        if lo <= value <= hi:
            status = "PASS"
        elif value < lo:
            status = "BELOW"
            failures.append(
                f"Metric '{metric_name}' value {value} is outside calibrated bounds [{lo}, {hi}]",
            )
        else:
            status = "ABOVE"
            failures.append(
                f"Metric '{metric_name}' value {value} is outside calibrated bounds [{lo}, {hi}]",
            )
        print(f"  {metric_name}: {value:.6f}  bounds=[{lo:.6f}, {hi:.6f}]  {status}")
    return failures


def print_multi_seed_comparison(
    metric_keys: list[str],
    seeds: list[int],
    base_runs: dict[int, dict],
    new_runs: dict[int, dict],
    bounds: dict,
) -> list[str]:
    """Print a Markdown comparison table across seeds and return regressions.

    All tracked metrics are lower-is-better, so values below ``lo`` pass
    (marked ``BETTER``) and only means above ``hi`` are reported as regressions.
    """
    regressions = []
    print(f"\n===== Multi-Seed Comparison (seeds={seeds}) =====")
    print(
        "| Metric | Baseline mean [min–max] | New mean [min–max] | Change | Upper bound | Status |",
    )
    print("|---|---|---|---|---|---|")
    for key in metric_keys:
        if key not in bounds:
            continue
        lo, hi = bounds[key]
        base_vals = [float(base_runs[s][key]) for s in seeds if key in base_runs[s]]
        new_vals = [float(new_runs[s][key]) for s in seeds if key in new_runs[s]]
        if not base_vals:
            regressions.append(f"Metric '{key}' not found in baseline")
            continue
        if not new_vals:
            regressions.append(f"Metric '{key}' not found in CSV")
            continue
        b_mean, b_min, b_max = (
            float(np.mean(base_vals)),
            float(np.min(base_vals)),
            float(np.max(base_vals)),
        )
        n_mean, n_min, n_max = (
            float(np.mean(new_vals)),
            float(np.min(new_vals)),
            float(np.max(new_vals)),
        )
        if b_mean != 0.0:
            pct = f"{(n_mean - b_mean) / abs(b_mean) * 100:+.1f}%"
        else:
            pct = "0.0%" if n_mean == 0.0 else "n/a"

        if n_mean > hi:
            status = "REGRESSION"
            regressions.append(
                f"Metric '{key}' mean {n_mean:.6f} exceeds calibrated upper bound {hi:.6f} "
                f"(baseline mean {b_mean:.6f})",
            )
        elif n_mean < lo:
            status = "BETTER"
        else:
            status = "PASS"

        print(
            f"| {key} | {b_mean:.4f} [{b_min:.4f}–{b_max:.4f}] "
            f"| {n_mean:.4f} [{n_min:.4f}–{n_max:.4f}] "
            f"| {pct} | {hi:.4f} | {status} |",
        )
    print()
    return regressions


def _run_integration_test(
    *,
    test_key: str,
    label: str,
    metric_keys: list[str],
    run_once,
    test_mode: str,
    calibrate_runs: int,
    ci_level: float,
    calibrate_pad: float,
) -> None:
    """Shared calibration and assertion driver for ``equivalence`` and ``multi-seed`` modes.

    Args:
        test_key: Baseline section key (``"pf"`` or ``"opf"``).
        label: Human-readable label for log lines (``"PF"`` or ``"OPF"``).
        metric_keys: Metrics collected and checked for this test.
        run_once: Callable ``(run_name: str, seed: int | None) -> dict`` that
            trains one model and returns ``{metric: value}``.
        test_mode: ``"equivalence"`` or ``"multi-seed"``.
        calibrate_runs: Number of calibration passes (0 = assert mode).
        ci_level: Student-t confidence level for calibration bounds.
        calibrate_pad: Relative half-width floor for calibration bounds.
    """
    if test_mode == MODE_MULTI_SEED:
        print(
            "\n[multi-seed mode] Only use this mode for PRs whose training or metric "
            "changes were agreed with maintainers in an issue beforehand. Reviewers "
            "may also ask for tests on other datasets before approving the PR.",
        )
        if calibrate_runs > 0:
            seeds = list(range(calibrate_runs))
            runs_by_seed = {}
            for i, seed in enumerate(seeds):
                print(
                    f"\n--- {label} Multi-seed calibration {i + 1}/{len(seeds)} (seed={seed}) ---",
                )
                runs_by_seed[seed] = run_once(f"cal_seed{seed}", seed)
            all_runs = [runs_by_seed[s] for s in seeds]
            bounds = compute_bounds(all_runs, metric_keys, ci_level, calibrate_pad)
            print_calibration_stats(
                all_runs,
                metric_keys,
                bounds,
                confidence_interval=ci_level,
            )
            write_multi_seed_baseline(test_key, seeds, runs_by_seed, bounds)
            return

        baseline = read_multi_seed_baseline(test_key)
        seeds = baseline["seeds"]
        new_runs = {}
        for i, seed in enumerate(seeds):
            print(
                f"\n--- {label} Multi-seed evaluation {i + 1}/{len(seeds)} (seed={seed}) ---",
            )
            new_runs[seed] = run_once(f"eval_seed{seed}", seed)

        regressions = print_multi_seed_comparison(
            metric_keys,
            seeds,
            baseline["runs"],
            new_runs,
            baseline["bounds"],
        )
        assert not regressions, (
            f"{label} multi-seed check found regressions:\n" + "\n".join(regressions)
        )
        return

    # --- Equivalence mode (default): fixed seed, two-sided bounds ---
    if calibrate_runs > 0:
        all_runs = []
        is_deterministic = None
        for run_i in range(calibrate_runs):
            print(f"\n--- {label} Calibration run {run_i + 1}/{calibrate_runs} ---")
            all_runs.append(run_once(f"cal{run_i + 1}", None))
            if run_i == 1:
                if metrics_equal(all_runs[0], all_runs[1], metric_keys):
                    is_deterministic = True
                    if calibrate_runs > 2:
                        print(
                            f"{label} runs 1 and 2 produced identical metrics; "
                            "stopping calibration early.",
                        )
                    break
                is_deterministic = False

        bounds = compute_bounds(all_runs, metric_keys, ci_level, calibrate_pad)
        print_calibration_stats(
            all_runs,
            metric_keys,
            bounds,
            confidence_interval=ci_level,
        )
        write_baseline(test_key, bounds, deterministic=is_deterministic)
        return

    checks = read_baseline(test_key)
    is_deterministic = read_baseline_deterministic(test_key)
    prev_metrics = None
    last_failures = []

    for attempt in range(1, MAX_RETRIES + 1):
        run_name = "run1" if attempt == 1 else f"retry{attempt}"
        if attempt == 1:
            print(f"\n--- {label} Equivalence run 1 ---")
        else:
            print(
                f"\n--- {label} Retry attempt {attempt}/{MAX_RETRIES} after metric interval failure ---",
            )
        metrics = run_once(run_name, None)
        failures = print_equivalence_report(metrics, checks, attempt)
        if not failures:
            return
        last_failures = failures
        if is_deterministic:
            print(
                f"{label} baseline is deterministic on this machine; "
                "skipping further retries.",
            )
            break
        if prev_metrics is not None and metrics_equal(
            prev_metrics,
            metrics,
            metric_keys,
        ):
            print(
                f"{label} attempt {attempt} produced identical metrics to attempt "
                f"{attempt - 1}; skipping further retries.",
            )
            break
        prev_metrics = metrics

    raise AssertionError(
        f"{label} equivalence check failed:\n" + "\n".join(last_failures),
    )


@pytest.fixture
def cleanup_test_artifacts():
    """
    Backup modified files and remove generated artifacts after the test.
    """
    training_config = "examples/config/HGNS_PF_datakit_case14.yaml"
    backup_config = training_config + ".bak"

    if os.path.exists(training_config):
        shutil.copy2(training_config, backup_config)

    yield

    # Restore training config
    if os.path.exists(backup_config):
        shutil.move(backup_config, training_config)

    # Remove downloaded config
    config_file = "integrationtests/default.yaml"
    if os.path.exists(config_file):
        os.remove(config_file)

    # Remove generated directories
    for d in ["data_out", "logs"]:
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)


def test_train_pf(
    cleanup_test_artifacts,
    test_mode,
    calibrate_runs,
    ci_level,
    calibrate_pad,
):
    """
    Integration test for power flow (PF): download case14 data, train, and check PBE Mean.

    Supports ``--mode equivalence`` (default: fixed seed, two-sided bounds) and
    ``--mode multi-seed`` (distinct seeds 0..N-1, one-sided no-regression check).
    Pass ``--calibrate [N]`` to record a baseline before changing code.
    """
    pf_metric_keys = ["PBE Mean"]

    data_dir = "data_out"

    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        print("Data directory not found or empty, downloading pre-generated data...")

        gdrive_file_id = "1NtE_4Fn3-1_BNWidZVFeSTfXf3-B50Yr"
        zip_filename = "case14_ieee.10000_scenarios_2_variants.zip"
        gdrive_url = f"https://drive.google.com/uc?id={gdrive_file_id}"

        print(f"Downloading {zip_filename} from Google Drive...")
        gdown.download(gdrive_url, zip_filename, quiet=False)

        print(f"Extracting {zip_filename}...")
        with zipfile.ZipFile(zip_filename, "r") as zf:
            zf.extractall(".")

        os.remove(zip_filename)
        # Drop any pre-built processed/ cache shipped in the zip so the test
        # rebuilds it from raw/ with the current format version.
        stale_processed = os.path.join(data_dir, "case14_ieee", "processed")
        if os.path.exists(stale_processed):
            shutil.rmtree(stale_processed)
        print(f"Data extracted to '{data_dir}'.")
    else:
        print(f"Data directory '{data_dir}' already exists, skipping download.")

    def _run_once(run_name: str, seed: int | None) -> dict:
        training_config_path = prepare_training_config(seed=seed)
        execute_and_live_output(
            f"gridfm_graphkit train "
            f"--config {training_config_path} "
            f"--data_path data_out/ "
            f"--exp_name exp1 "
            f"--run_name {run_name} "
            f"--log_dir logs "
            f"--mp_context spawn "
            f"--deterministic warn",
        )
        return collect_metrics_from_log("logs", pf_metric_keys)

    _run_integration_test(
        test_key="pf",
        label="PF",
        metric_keys=pf_metric_keys,
        run_once=_run_once,
        test_mode=test_mode,
        calibrate_runs=calibrate_runs,
        ci_level=ci_level,
        calibrate_pad=calibrate_pad,
    )


@pytest.fixture
def cleanup_opf_test_artifacts():
    """
    Backup modified files and remove generated artifacts after the OPF test.
    """
    training_config = "examples/config/HGNS_OPF_datakit_case14.yaml"
    backup_config = training_config + ".bak"

    if os.path.exists(training_config):
        shutil.copy2(training_config, backup_config)

    yield

    if os.path.exists(backup_config):
        shutil.move(backup_config, training_config)

    for d in ["data_out_opf", "logs_opf"]:
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)


def test_train_opf(
    cleanup_opf_test_artifacts,
    test_mode,
    calibrate_runs,
    ci_level,
    calibrate_pad,
):
    """
    Integration test for OPF: download case14 data, train, and check OPF metrics.

    Supports ``--mode equivalence`` (default: fixed seed, two-sided bounds) and
    ``--mode multi-seed`` (distinct seeds 0..N-1, one-sided no-regression check).
    Pass ``--calibrate [N]`` to record a baseline before changing code.
    """
    opf_metric_keys = [
        "Avg. active res. (MW)",
        "Avg. reactive res. (MVar)",
        "RMSE PG generators (MW)",
        "Mean optimality gap (%)",
        "Mean branch thermal violation from (MVA)",
        "Mean branch thermal violation to (MVA)",
        "Mean branch angle difference violation (radians)",
        "Mean Qg violation PV buses",
        "Mean Qg violation REF buses",
        "Mean Qg violation",
    ]

    opf_data_dir = "data_out_opf"

    if not os.path.exists(opf_data_dir) or not os.listdir(opf_data_dir):
        print(
            "OPF data directory not found or empty, downloading pre-generated data...",
        )

        gdrive_file_id = "1p5f5mRvmBQh8lZpIyWWbTbU42aHAIsdT"  # pragma: allowlist secret
        zip_filename = "case14_ieee.10000_scenarios_2_variants_opf.zip"
        gdrive_url = f"https://drive.google.com/uc?id={gdrive_file_id}"

        print(f"Downloading {zip_filename} from Google Drive...")
        gdown.download(gdrive_url, zip_filename, quiet=False)

        print(f"Extracting {zip_filename}...")
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(zip_filename, "r") as zf:
                zf.extractall(tmpdir)
            shutil.move(os.path.join(tmpdir, "data_out"), opf_data_dir)

        os.remove(zip_filename)
        print(f"OPF data extracted to '{opf_data_dir}'.")
    else:
        print(f"OPF data directory '{opf_data_dir}' already exists, skipping download.")

    def _run_once(run_name: str, seed: int | None) -> dict:
        training_config_path = prepare_opf_training_config(seed=seed)
        execute_and_live_output(
            f"gridfm_graphkit train "
            f"--config {training_config_path} "
            f"--data_path {opf_data_dir}/ "
            f"--exp_name exp_opf "
            f"--run_name {run_name} "
            f"--log_dir logs_opf "
            f"--mp_context spawn "
            f"--deterministic warn",
        )
        return collect_metrics_from_log("logs_opf", opf_metric_keys)

    _run_integration_test(
        test_key="opf",
        label="OPF",
        metric_keys=opf_metric_keys,
        run_once=_run_once,
        test_mode=test_mode,
        calibrate_runs=calibrate_runs,
        ci_level=ci_level,
        calibrate_pad=calibrate_pad,
    )
