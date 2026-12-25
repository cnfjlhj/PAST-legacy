import json

import pytest

from core.policy_archive import PolicyArchive


def _adapter(tmp_path, name: str, contents: bytes):
    path = tmp_path / name
    path.mkdir()
    (path / "adapter_model.safetensors").write_bytes(contents)
    return path


def _append_evaluated_child(
    archive: PolicyArchive,
    tmp_path,
    *,
    parent_policy_id: str,
    transition_epoch: int,
    child_score: float,
    name: str,
):
    archive.selection_events.append(
        {
            "epoch": transition_epoch,
            "role": "training_parent",
            "policy_id": parent_policy_id,
            "reason": "test_transition",
            "scores": {},
        }
    )
    child = archive.append_child(
        parent_policy_id=parent_policy_id,
        adapter_path=str(_adapter(tmp_path, name, name.encode())),
        optimizer_state_dir=None,
    )
    archive.record_direct_batch(
        child.policy_id,
        epoch=transition_epoch + 1,
        rewards=[child_score],
    )
    return child


def test_exact_max_exploitation_preserves_tiny_strict_score_difference(tmp_path):
    archive = PolicyArchive(
        tmp_path / "archive.json",
        expected_rollouts=1,
        selector="exact_max_ema_progress_v1",
        exploit_probability=1.0,
        ema_eta=0.95,
        selector_seed=7,
    )
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[2.6359830849179833])
    child = _append_evaluated_child(
        archive,
        tmp_path,
        parent_policy_id=root.policy_id,
        transition_epoch=0,
        child_score=2.6359830849180073,
        name="tiny-better-child",
    )

    selected = archive.select_training_parent(epoch=1)
    assert selected.policy_id == child.policy_id
    event = archive.selection_events[-1]
    assert event["branch"] == "exact_max_exploitation"
    assert event["exact_scores"][child.policy_id] > event["exact_scores"][root.policy_id]


def test_signed_ema_updates_parent_from_completed_child_progress(tmp_path):
    archive = PolicyArchive(
        tmp_path / "archive.json",
        expected_rollouts=1,
        selector="exact_max_ema_progress_v1",
        exploit_probability=0.0,
        ema_eta=0.8,
        selector_seed=11,
    )
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[1.0])

    _append_evaluated_child(
        archive,
        tmp_path,
        parent_policy_id=root.policy_id,
        transition_epoch=0,
        child_score=2.0,
        name="positive-child",
    )
    assert archive.ema_progress_scores()[root.policy_id] == 1.0

    archive.record_training_parent_batch(root.policy_id, epoch=1, rewards=[2.5])
    _append_evaluated_child(
        archive,
        tmp_path,
        parent_policy_id=root.policy_id,
        transition_epoch=1,
        child_score=2.0,
        name="negative-child",
    )

    # 0.2 * (+1.0) + 0.8 * (-0.5) = -0.2.  Negative EMA is retained.
    assert archive.ema_progress_scores()[root.policy_id] == pytest.approx(-0.2)
    assert [item.signed_delta for item in archive.progress_observations] == [1.0, -0.5]
    assert archive.progress_observations[-1].ema_before == 1.0
    assert archive.progress_observations[-1].ema_after == pytest.approx(-0.2)


def test_progress_observation_and_ema_are_idempotent_across_retry_and_reload(tmp_path):
    path = tmp_path / "archive.json"
    archive = PolicyArchive(
        path,
        expected_rollouts=1,
        selector="exact_max_ema_progress_v1",
        exploit_probability=0.7,
        ema_eta=0.95,
        selector_seed=13,
    )
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[3.0])
    child = _append_evaluated_child(
        archive,
        tmp_path,
        parent_policy_id=root.policy_id,
        transition_epoch=0,
        child_score=3.000000000000001,
        name="idempotent-child",
    )
    archive.record_direct_batch(child.policy_id, epoch=1, rewards=[3.000000000000001])
    assert len(archive.progress_observations) == 1

    reloaded = PolicyArchive(
        path,
        expected_rollouts=1,
        selector="exact_max_ema_progress_v1",
        exploit_probability=0.7,
        ema_eta=0.95,
        selector_seed=13,
    )
    assert len(reloaded.progress_observations) == 1
    assert reloaded.ema_progress_scores() == archive.ema_progress_scores()


def test_retry_durably_repairs_missing_progress_after_direct_batch(tmp_path):
    """A retry must persist derived EMA state if only the direct batch survived."""

    path = tmp_path / "archive.json"
    kwargs = dict(
        expected_rollouts=1,
        selector="exact_max_ema_progress_v1",
        exploit_probability=0.7,
        ema_eta=0.95,
        selector_seed=19,
    )
    archive = PolicyArchive(path, **kwargs)
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[1.0])
    child = _append_evaluated_child(
        archive,
        tmp_path,
        parent_policy_id=root.policy_id,
        transition_epoch=0,
        child_score=1.25,
        name="recoverable-child",
    )

    # Model a crash boundary: the direct batch is durable, while the derived
    # progress record is absent.  Retrying the same direct observation should
    # reconstruct and checkpoint the missing record exactly once.
    payload = json.loads(path.read_text())
    payload["progress_observations"] = []
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    recovering = PolicyArchive(path, **kwargs)
    recovering.record_direct_batch(child.policy_id, epoch=1, rewards=[1.25])
    assert len(recovering.progress_observations) == 1
    assert recovering.progress_observations[0].signed_delta == 0.25

    reloaded = PolicyArchive(path, **kwargs)
    assert len(reloaded.progress_observations) == 1
    assert reloaded.ema_progress_scores()[root.policy_id] == 0.25


def test_historical_ema_argmax_accepts_negative_values_and_selects_least_negative(tmp_path):
    archive = PolicyArchive(
        tmp_path / "archive.json",
        expected_rollouts=1,
        selector="exact_max_ema_progress_v1",
        exploit_probability=0.0,
        ema_eta=1.0,
        historical_rule="ema_argmax",
        selector_seed=17,
    )
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[10.0])
    child_a = _append_evaluated_child(
        archive,
        tmp_path,
        parent_policy_id=root.policy_id,
        transition_epoch=0,
        child_score=9.0,
        name="child-a",
    )
    archive.record_training_parent_batch(child_a.policy_id, epoch=1, rewards=[9.0])
    _append_evaluated_child(
        archive,
        tmp_path,
        parent_policy_id=child_a.policy_id,
        transition_epoch=1,
        child_score=8.5,
        name="child-b",
    )

    assert archive.ema_progress_scores()[root.policy_id] == -1.0
    assert archive.ema_progress_scores()[child_a.policy_id] == -0.5
    selected = archive.select_training_parent(epoch=2)
    assert selected.policy_id == child_a.policy_id
    assert archive.selection_events[-1]["branch"] == "historical_ema_argmax"


def test_selector_draw_is_deterministic_and_persisted(tmp_path):
    path = tmp_path / "archive.json"
    kwargs = dict(
        expected_rollouts=1,
        selector="exact_max_ema_progress_v1",
        exploit_probability=0.7,
        ema_eta=0.95,
        historical_rule="ema_rank",
        selector_seed=1234,
    )
    archive = PolicyArchive(path, **kwargs)
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[1.0])
    _append_evaluated_child(
        archive,
        tmp_path,
        parent_policy_id=root.policy_id,
        transition_epoch=0,
        child_score=2.0,
        name="deterministic-child",
    )
    first = archive.select_training_parent(epoch=1)
    event = archive.selection_events[-1]
    assert 0.0 <= event["branch_draw"] < 1.0

    reloaded = PolicyArchive(path, **kwargs)
    second = reloaded.select_training_parent(epoch=1)
    assert second.policy_id == first.policy_id
    assert reloaded.selection_events[-1] == event


def test_selector_configuration_drift_is_rejected(tmp_path):
    path = tmp_path / "archive.json"
    PolicyArchive(
        path,
        expected_rollouts=1,
        selector="exact_max_ema_progress_v1",
        exploit_probability=0.7,
        ema_eta=0.95,
        selector_seed=1,
    )
    with pytest.raises(RuntimeError, match="selector configuration differs"):
        PolicyArchive(
            path,
            expected_rollouts=1,
            selector="exact_max_ema_progress_v1",
            exploit_probability=0.7,
            ema_eta=0.8,
            selector_seed=1,
        )


def test_v2_archive_cannot_silently_switch_to_ema_selector(tmp_path):
    path = tmp_path / "archive.json"
    payload = {
        "schema_version": "nanodiscover-past/v2",
        "expected_rollouts": 1,
        "puct": {"c": 1.0, "prior": "uniform", "G": 1},
        "nodes": [],
        "selection_events": [],
    }
    path.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="fresh v3 archive"):
        PolicyArchive(
            path,
            expected_rollouts=1,
            selector="exact_max_ema_progress_v1",
        )
