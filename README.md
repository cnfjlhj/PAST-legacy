# PAST · Policy-Archive Search at Test Time

**Reusing Trainable States, Not Just Solutions: Policy-Archive Search at Test Time for Automated Discovery** · ICLR 2027

Haijian Lu · Yuanhao Zeng · Kai Wu · Wei Wang (corresponding author) · Jing Liu

[Project page](https://cnfjlhj.github.io/PAST/) · [Policy Archive](core/policy_archive.py) · [Selector tests](tests/test_policy_archive_ema_selector.py)

PAST lets a search resume learning from an earlier model while keeping the solutions discovered since that model was saved. ProgressEMA chooses a training parent using both the best reward a policy has achieved and the improvement observed when a child is evaluated.

This standalone package contains the Policy Archive and the ProgressEMA selector. It records checkpoint references, not model weights. It does not include the model trainer, generation runtime, task evaluators or the full experiment pipeline. The experiments build on [nanodiscover](https://github.com/cheongalc/nanodiscover) and [TTT-Discover](https://github.com/test-time-training/discover).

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

## Citation

```bibtex
@inproceedings{lu2027past,
  title = {Reusing Trainable States, Not Just Solutions: Policy-Archive Search at Test Time for Automated Discovery},
  author = {Lu, Haijian and Zeng, Yuanhao and Wu, Kai and Wang, Wei and Liu, Jing},
  booktitle = {International Conference on Learning Representations},
  year = {2027}
}
```

The [MIT license](LICENSE) covers the original PAST code and tests in this package.
