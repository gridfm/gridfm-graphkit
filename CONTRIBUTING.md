# Contributing to GridFM

Thank you for your interest in contributing to GridFM. This document explains our contribution process and procedures:

* [Scope: What Belongs in This Repository](#Scope-What-Belongs-in-This-Repository)
* [How to Contribute a Bug Fix or Change](#How-to-Contribute-a-Bug-Fix-or-Change)
* [Running the Integration Tests](#Running-the-Integration-Tests)
* [Development Workflow](#Development-Workflow)
* [Coding Style](#Coding-Style)

For a description of the roles and responsibilities of the various members of the GridFM community, see the [governance policies], and for further details, see the project's [Technical Charter]. Briefly, Contributors are anyone who submits content to the project, Committers review and approve such submissions, and the Technical Steering Committee provides general project oversight.

If you just need help or have a question, refer to [SUPPORT.md](SUPPORT.md).

## Scope: What Belongs in This Repository

`gridfm-graphkit` is a **library** for training, finetuning, and interacting with a
foundation model for the electric power grid. Contributions that extend or improve
this core belong here — for example:

* Layers, positional encodings, and loss functions.
* Training, finetuning, and evaluation logic.
* Data loading, transforms, and shared utilities.
* Changes to the models in `gridfm_graphkit/models/`.
* Bug fixes, performance improvements, tests, and documentation for the above.

**New model architectures are not added to this repository.** Publish a new model
as its own package instead. The package registers the model through the
`gridfm_graphkit.plugins` entry-point group. graphkit loads every package in that
group at startup. The model can then be selected with `model.type` in the YAML
config.

To start, fork
[gridfm-graphkit-module-template](https://github.com/gridfm/gridfm-graphkit-module-template).
It is a working plugin with a registered model, a custom transform, PF, OPF and SE
configs, and tests. Its README lists what graphkit needs from a model.

A new transform, positional encoding, or loss works with any model. Open a
separate pull request for it here.

**Application-specific contributions belong in a companion GridFM applications
repository, not here.** If your contribution is an end-to-end application, a
deployment, or a pipeline/notebook/experiment tied to one specific use case or
study, please contribute it to the relevant GridFM applications repository instead
of adding it to the core library. Keeping application-specific code out of the core
keeps this library focused, broadly reusable, and free of use-case-specific
dependencies.

If you are unsure whether a contribution is "core" or "application-specific", open
an issue to discuss it before starting work.

## How to Contribute a Bug Fix or Change

To contribute code to the project, first read over the [governance policies] page to understand the roles involved.

Each contribution must meet the [PEP 8] and include..

* Tests and documentation to explain the functionality.
* Any new files have [copyright and license headers]
* A [Developer Certificate of Origin signoff].
* Submitted to the project as a pull request.

GridFM is licensed under the [Apache 2.0 license]. Contributions should abide by that standard license.

Project committers will review the contribution in a timely manner, and advise of any changes needed to merge the request.

## Running the Integration Tests

The integration tests in `integrationtests/` check that training metrics match a
baseline recorded on your machine. Bounds depend on your CPU/GPU, CUDA, and
library versions, so `integrationtests/calibration_baseline.json` is
git-ignored. Always calibrate on `main` first, then run the tests on your
branch.

**Prerequisite.** The tests log to MLflow. If you do not run an MLflow server,
enable the local file store:

```bash
export MLFLOW_ALLOW_FILE_STORE=true
```

### Choose the right mode

There are two modes, selected with `--mode`:

| Mode | Flag | Use when |
|------|------|----------|
| **`equivalence`** *(default)* | *(omit `--mode`)* | Your PR must **keep training results the same** (refactors, speedups, CLI, DataLoader, non-training bug fixes). |
| **`multi-seed`** | `--mode multi-seed` | Your PR **intentionally changes training or metrics** (losses, model, optimizer, preprocessing, hyperparameters). **Only use after discussing the change with maintainers in a GitHub issue first.** |

### Mode 1: `equivalence` (default)

Use this mode for all standard PRs. It trains with a fixed seed (`seed: 0`) and
asserts two-sided bounds so both regressions and unexpected shifts are caught.

1. Calibrate on `main` (before making your changes):

   ```bash
   pytest integrationtests --calibrate -s
   ```

   Calibration runs up to 5 passes and stops after 2 passes if runs 1 and 2
   produce identical metrics. It writes bounds and your environment fingerprint
   to `integrationtests/calibration_baseline.json`.

2. Apply your code changes.

3. Run the assertion tests against that baseline:

   ```bash
   pytest integrationtests -s
   ```

   Every metric is printed against its `[lo, hi]` bounds. On deterministic
   hardware, a failure stops immediately instead of repeating identical runs. On
   non-deterministic hardware, the test retries up to 5 times.

### Mode 2: `multi-seed` (only for approved training or metric changes)

**Policy.** Do not use `--mode multi-seed` unless you have already opened a
GitHub issue and agreed with maintainers that your PR should change training
results or metrics. Passing `--mode multi-seed` on `case14_ieee` is not
guaranteed to be enough on its own: **reviewers may require additional tests on
other datasets before approving the PR.**

This mode runs distinct seeds (`0..N-1`, default `N = 5`) on both `main` and
your branch, prints a paired comparison table, and fails if any metric mean
regresses above the calibrated upper bound (improvements pass).

1. Calibrate on `main` across seeds `0..4`:

   ```bash
   pytest integrationtests --mode multi-seed --calibrate -s
   ```

   This writes per-seed results and bounds under `multi_seed` in
   `integrationtests/calibration_baseline.json` without overwriting your
   `equivalence` baseline.

2. Apply your code changes.

3. Evaluate the exact same seeds on your branch:

   ```bash
   pytest integrationtests --mode multi-seed -s
   ```

4. Paste the printed Markdown comparison table into your PR description, along
   with the link to the issue where maintainers approved the change.

### Options

Passed to `pytest`:

| Flag | Default | Meaning |
|------|---------|---------|
| `--mode {equivalence,multi-seed}` | `equivalence` | `equivalence`: fixed seed, two-sided bounds. `multi-seed`: seeds `0..N-1`, one-sided no-regression check and PR table. |
| `--calibrate [N]` | `0` (assert mode) | `--calibrate` alone sets `N = 5`; `--calibrate N` sets `N` runs. Writes bounds and skips assertions. In `equivalence` mode, stops after 2 runs when metrics are identical. |
| `--ci C` | `0.995` | Confidence level for the Student-t interval during calibration. |
| `--pad P` | `0.01` | Relative floor on each bound's half-width (`P * |mean|`) during calibration. Metrics whose mean is `0` stay `(0, 0)`. |

### If the environment fingerprint does not match

Each baseline stores the hardware and library versions it was measured with. If
your current environment differs during an assertion run, the test prints a
warning listing the differing fields and continues. When you see that warning,
recalibrate on `main` in your current environment before trusting the results.


[PEP 8]: https://peps.python.org/pep-0008/
[Apache 2.0 license]: LICENSE
[governance policies]: GOVERNANCE.md
[Technical Charter]: https://github.com/lf-energy/foundation/blob/main/project_charters/gridfm_charter.pdf
[copyright and license headers]: https://github.com/lf-energy/tac/blob/main/process/contribution_guidelines.md#license
[Developer Certificate of Origin signoff]: https://github.com/lf-energy/tac/blob/main/process/contribution_guidelines.md#contribution-sign-off

# Contribution Checklist ✅

Before opening a PR, make sure you complete all steps:

### 1. Development setup

- [ ] Install the `dev` and `test` extras, `torch-scatter` and `torch-sparse`.

  `torch-scatter` and `torch-sparse` are not on PyPI. Their wheels are on
  `data.pyg.org`. The wheel must match your PyTorch version and your hardware.
  Pick the tag for your hardware:

  | Hardware | Tag |
  |----------|-----|
  | No NVIDIA GPU (including Apple silicon) | `cpu` |
  | NVIDIA GPU, `nvidia-smi` reports CUDA Version 12.6 or higher | `cu126` |
  | RTX 50xx and other Blackwell GPUs, Linux only, CUDA Version 13.0 or higher | `cu130` |

  `nvidia-smi` shows the CUDA Version in the top-right corner.

  From the repository root, run the command for your tag. CPU:

  ```bash
  pip install -e ".[dev,test]" "torch==2.12.*" torch-scatter torch-sparse --extra-index-url https://download.pytorch.org/whl/cpu -f https://data.pyg.org/whl/torch-2.12.0+cpu.html
  ```

  For a GPU, replace `cpu` with `cu126` or `cu130` in both URLs.

  > **Note:** The PyTorch version in the `data.pyg.org` URL (`2.12.0`) must
  > match the `torch` pin. If you change the `torch` pin in `pyproject.toml`,
  > update this URL, the URLs in `README.md` and `docs/install/installation.md`,
  > and run `uv lock`.

  **No wheel for your platform?** Build `torch-scatter` and `torch-sparse` from
  source. Install torch first, because the build compiles against it:
  ```bash
  pip install "torch==2.12.*"
  pip install torch-scatter torch-sparse --no-build-isolation
  ```
  The build needs a C++ compiler. A GPU build also needs a CUDA toolkit with
  `nvcc`.

* [ ] Install the git hooks (this repo runs pre-commit hooks at the **pre-push** stage):
  ```bash
  pre-commit install
  ```

* [ ] Create a new branch for your feature from `main`.


### 2. Code quality

* [ ] Write clear, readable code with self-explanatory variable names.
* [ ] Comment code where needed.
* [ ] Prefer the clearest implementation if multiple options have similar complexity.

### 3. Code style & documentation

* [ ] Add Google-style Python docstrings for all functions/classes.
* [ ] **Double-check that no debug prints or temporary files are left in the code.**
* [ ] Update documentation and `README.md` whenever relevant.

### 4. Configuration & dependencies

* [ ] Add any new dependencies to `pyproject.toml`.
* [ ] If introducing new parameters, update all relevant YAML files:

  * `examples/config`
  * `tests/config`

### 5. Testing
* [ ] Ask your favorite code assistant to identify bugs and edge cases.
* [ ] Add unit tests covering:

  * Core functionality of your changes.
  * Potential edge cases.
* [ ] Run all tests:

  ```bash
  MLFLOW_ALLOW_FILE_STORE=true pytest tests/
  ```
* [ ] Run integration tests, see [Running the Integration Tests](#running-the-integration-tests).

### 6. Pre-commit & linting

The hooks run automatically on `git push`. To run them manually before pushing:

* [ ] Run the hooks on all files:

  ```bash
  pre-commit run --all-files
  ```
* [ ] Fix any issues.
* [ ] Re-run the hooks after any code changes.

### 7. Documentation build

* [ ] Build docs and check rendering:

  ```bash
  mkdocs build
  mkdocs serve
  ```

### 8. Pull request

* [ ] **Rebase your branch onto the latest `main` before opening a PR.**
* [ ] **Sign off all commits** with the Developer Certificate of Origin (`git commit -s`). See [Developer Certificate of Origin signoff].
* [ ] Open a PR with a short description of your changes.
* [ ] Ensure code, tests, and documentation are clear and complete.
