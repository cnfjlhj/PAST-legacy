# PAST · Legacy snapshot

> **For new experiments or citations, use [PAST](https://github.com/cnfjlhj/PAST).** The [current project page](https://cnfjlhj.github.io/PAST/) includes the interactive comparisons and video.
>
> This snapshot is useful if an older run points here. It includes PAST and Current-only. The [current implementation](https://github.com/cnfjlhj/PAST#method) also includes the UG-TTT comparison path.

**Reusing Trainable States, Not Just Solutions: Policy-Archive Search at Test Time for Automated Discovery** · ICLR 2027

Haijian Lu · Yuanhao Zeng · Kai Wu · Wei Wang (corresponding author) · Jing Liu

[Project page](https://cnfjlhj.github.io/PAST/) · [Policy Archive](core/policy_archive.py) · [Selector tests](tests/test_policy_archive_ema_selector.py)

PAST lets a search resume learning from an earlier model while keeping the solutions discovered since that model was saved. ProgressEMA chooses a training parent using both the best reward a policy has achieved and the improvement observed when a child is evaluated.

The archive records paths to checkpoints. To resume an old run you will need the original weights and checkpoints. You can still run the [selector example](#try-the-selector) with just Python.

The training pipeline covers CP26, AC1, and Erdős. It builds on [nanodiscover](https://github.com/cheongalc/nanodiscover) and [TTT-Discover](https://github.com/test-time-training/discover).

## Try the selector

Run from the repository root with Python 3.10. This example uses two illustrative rewards, not paper measurements. At the first update the root is the only eligible policy.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from core.policy_archive import PolicyArchive

with TemporaryDirectory() as tmp:
    archive = PolicyArchive(
        Path(tmp) / 'archive.json', expected_rollouts=2,
        selector='exact_max_ema_progress_v1', exploit_probability=0.7,
        ema_eta=0.95, selector_seed=0,
    )
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[0.3, 0.6])
    print(archive.select_training_parent(epoch=0).policy_id)  # policy-root
```

The implementation uses the Python standard library. With pytest installed, run:

```bash
python -m pytest -q tests/test_policy_archive_ema_selector.py
```

The tests cover delayed parent-to-child updates, selection with negative progress, persistence, and deterministic selection on retry.

## Training and evaluation

The [training loop](main.py) connects the [solution archive](core/archive.py), [generator](core/generator.py), [evaluator](core/evaluator.py), [trainer](core/trainer.py), and the existing [Policy Archive](core/policy_archive.py). Both PAST and Current-only are included. UG-TTT is an external comparison baseline; its implementation is not included.

### CPU tests

Use Python 3.12 for the training-code test suite. The standalone selector example above remains usable with Python 3.10. With [uv](https://docs.astral.sh/uv/) installed:

```bash
uv run --no-project --python 3.12 --with-requirements requirements-test.txt \
  python -m pytest -q -m 'not runtime' tests/
```

These tests check archives, selectors, task verifiers, and orchestration without starting model training. Tests marked `runtime` require additional training-stack dependencies and compatible hardware.

### CUDA smoke run

Use a dedicated Linux environment with compatible NVIDIA drivers. Keep training and candidate evaluation in separate environments:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv venv --python 3.12 .venv-eval-cp26
uv pip install --python .venv-eval-cp26/bin/python -r tasks/circle_packing/requirements.txt
```

Apply the [per-row LoRA dispatch patch](patches/README.md) to the dedicated, pinned Ray environment before generation. Candidate evaluation executes model-generated Python: use isolated, disposable workers without credentials, private data, or access to shared services. A Python virtual environment alone is not a security boundary.

```bash
export NANODISCOVER_CIRCLE_PACKING_CONFIG=qwen3_8b_4xH100
export NANODISCOVER_CIRCLE_PACKING_N=26
export NANODISCOVER_EVAL_PYTHON="$PWD/.venv-eval-cp26/bin/python"
export NANODISCOVER_LOG_ROOT="$PWD/logs/cp26-smoke"
export NANODISCOVER_METHOD=past
export NANODISCOVER_PAST_POLICY_SELECTOR=exact_max_ema_progress_v1
export NANODISCOVER_PAST_EXPLOIT_PROBABILITY=0.7
export NANODISCOVER_PAST_EMA_ETA=0.95
export NANODISCOVER_PAST_HISTORICAL_RULE=ema_argmax
export NANODISCOVER_PAST_SELECTOR_SEED=0
bash tasks/circle_packing/launchers/single_node/run_smoke.sh
```

This smoke configuration uses one update, one parent, and two candidates. It checks the pipeline, not the paper results. See [Ascend setup](NPU_SETUP.md) for the separate NPU runtime.

### Paper-scale settings

The paper uses 8 solution parents × 8 candidates per direct batch, 50 updates, and a 32,768-token context. Historical revisits add another 64 candidates. Configure 64 evaluation workers. Use `NANODISCOVER_METHOD=past` with the selector above, or `current_only` to continue training only from the latest policy.

The [CP26](tasks/circle_packing/launchers/README.md), [AC1](tasks/ac1/launchers/README.md), and [Erdős](tasks/erdos/launchers/README.md) launchers load hardware presets. These presets are not the paper configurations. For example, the full CP26 four-H100 preset sets 8 × 64 candidates and 48 evaluator workers, and its shell exports override earlier settings. Use a separate preset with the intended batch and worker counts and inspect the effective configuration before launching. Default `run_all.sh` invocations do not establish a matched-budget comparison.

## Citation

```bibtex
@inproceedings{lu2027past,
  title = {Reusing Trainable States, Not Just Solutions: Policy-Archive Search at Test Time for Automated Discovery},
  author = {Lu, Haijian and Zeng, Yuanhao and Wu, Kai and Wang, Wei and Liu, Jing},
  booktitle = {International Conference on Learning Representations},
  year = {2027}
}
```

## Credits and terms

PAST extends [nanodiscover](https://github.com/cheongalc/nanodiscover), included with its author's permission, and builds on TTT-Discover and Ray. The [MIT license](LICENSE) covers original PAST contributions. Third-party components retain their applicable terms and attribution; see [third-party notices](THIRD_PARTY_NOTICES.md).
