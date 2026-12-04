import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--mode",
        type=str,
        choices=["equivalence", "multi-seed"],
        default="equivalence",
        help="Integration test mode. 'equivalence' (default) checks that results "
        "do not change (fixed seed=0, two-sided bounds). 'multi-seed' runs "
        "distinct seeds (0..N-1) and prints a comparison table for PRs that "
        "change training or metrics after maintainer approval in an issue.",
    )
    parser.addoption(
        "--calibrate",
        type=int,
        nargs="?",
        const=5,
        default=0,
        help="Calibrate metric bounds instead of asserting. Omit for normal assert mode "
        "(default 0). --calibrate alone runs up to 5 calibration passes; --calibrate N "
        "runs up to N. Example: pytest integrationtests --calibrate -s",
    )
    parser.addoption(
        "--ci",
        type=float,
        default=0.995,
        help="Confidence interval level for calibration stats (default 0.995). "
        "Example: pytest integrationtests --calibrate -s --ci 0.995",
    )
    parser.addoption(
        "--pad",
        type=float,
        default=0.01,
        help="Relative padding added to each calibrated bound as a floor on the "
        "margin of error (default 0.01 = 1%%). Absorbs residual same-machine "
        "jitter; metrics whose mean is 0 stay exactly (0, 0).",
    )


@pytest.fixture
def test_mode(request):
    """Integration test mode via --mode ('equivalence' by default)."""
    return request.config.getoption("--mode")


@pytest.fixture
def calibrate_runs(request):
    """Number of calibration runs via --calibrate (Omitted = assert mode; flag alone = 5)."""
    return request.config.getoption("--calibrate")


@pytest.fixture
def ci_level(request):
    """Student-t confidence level for calibrated bounds via --ci (0.995 if omitted)."""
    return request.config.getoption("--ci")


@pytest.fixture
def calibrate_pad(request):
    """Relative half-width floor for calibrated bounds via --pad (0.01 if omitted)."""
    return request.config.getoption("--pad")
