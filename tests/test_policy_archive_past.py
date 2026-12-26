from core.policy_archive import ACTIVE, PENDING, PolicyArchive
from main import reconcile_past_training_results
import utils


def test_pending_child_is_mandatory_then_puct_selects(tmp_path):
    archive = PolicyArchive(tmp_path / "policy_archive.json", expected_rollouts=2)
    root = archive.select(epoch=0)
    assert root.status == PENDING
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[1.0, 2.0])
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"child")
    child = archive.append_child(parent_policy_id=root.policy_id, adapter_path=str(adapter), optimizer_state_dir=None)
    assert child.status == PENDING
    assert archive.select(epoch=1).policy_id == child.policy_id
    archive.record_direct_batch(child.policy_id, epoch=1, rewards=[2.0, 3.0])
    assert archive.nodes[child.policy_id].status == ACTIVE
    assert archive.select_training_parent(epoch=1).policy_id == child.policy_id


def test_incomplete_direct_batch_is_rejected(tmp_path):
    archive = PolicyArchive(tmp_path / "policy_archive.json", expected_rollouts=8)
    root = archive.select(epoch=0)
    try:
        archive.record_direct_batch(root.policy_id, epoch=0, rewards=[1.0])
    except RuntimeError as exc:
        assert "incomplete PAST direct batch" in str(exc)
    else:
        raise AssertionError("incomplete direct batch was accepted")


def test_same_hash_child_is_rejected(tmp_path):
    archive = PolicyArchive(tmp_path / "policy_archive.json", expected_rollouts=1)
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[1.0])

    parent_adapter = tmp_path / "parent"
    parent_adapter.mkdir()
    (parent_adapter / "adapter_model.safetensors").write_bytes(b"same")
    parent = archive.append_child(
        parent_policy_id=root.policy_id,
        adapter_path=str(parent_adapter),
        optimizer_state_dir=None,
    )

    duplicate_adapter = tmp_path / "duplicate"
    duplicate_adapter.mkdir()
    (duplicate_adapter / "adapter_model.safetensors").write_bytes(b"same")
    try:
        archive.append_child(
            parent_policy_id=parent.policy_id,
            adapter_path=str(duplicate_adapter),
            optimizer_state_dir=None,
        )
    except RuntimeError as exc:
        assert "byte-identical" in str(exc)
    else:
        raise AssertionError("byte-identical PAST child was accepted")


def test_resume_reconciles_full_completed_epoch_prefix_idempotently(tmp_path):
    run_dir = tmp_path / "run"
    archive = PolicyArchive(run_dir / "policy_archive.json", expected_rollouts=1)
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[1.0])

    for epoch, contents in ((0, b"epoch-zero"), (1, b"epoch-one")):
        archive.selection_events.append(
            {
                "epoch": epoch,
                "role": "training_parent",
                "policy_id": root.policy_id,
                "reason": "test",
                "scores": {},
            }
        )
        adapter = run_dir / f"adapter-{epoch}"
        adapter.mkdir(parents=True)
        (adapter / "adapter_model.safetensors").write_bytes(contents)
        subdir = utils.epoch_subdir(run_dir, epoch)
        utils.write_json(
            subdir.training,
            {
                "epoch": epoch,
                "metrics": {},
                "adapter_path": str(adapter),
                "optimizer_state_dir": str(run_dir / f"optimizer-{epoch}"),
                "skipped": False,
            },
        )
    archive.checkpoint()

    reconcile_past_training_results(archive, run_dir=run_dir, current_epoch=2)
    children = [node for node in archive.nodes.values() if node.parent_policy_id == root.policy_id]
    assert len(children) == 2
    assert {node.adapter_path for node in children} == {
        str((run_dir / "adapter-0").resolve()),
        str((run_dir / "adapter-1").resolve()),
    }

    reconcile_past_training_results(archive, run_dir=run_dir, current_epoch=2)
    children = [node for node in archive.nodes.values() if node.parent_policy_id == root.policy_id]
    assert len(children) == 2


def test_historical_training_parent_batch_updates_n_q_and_is_idempotent(tmp_path):
    archive = PolicyArchive(tmp_path / "policy_archive.json", expected_rollouts=2)
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[1.0, 3.0])
    assert archive.nodes[root.policy_id].n == 1
    assert archive.nodes[root.policy_id].q == 3.0

    archive.record_training_parent_batch(root.policy_id, epoch=1, rewards=[2.0, 5.0])
    node = archive.nodes[root.policy_id]
    assert node.n == 2
    assert node.q == 4.0  # mean(max([1,3]), max([2,5]))
    assert [batch.batch_kind for batch in node.direct_batches] == [
        "direct_evaluation", "training_parent_fresh"
    ]

    # Resume of the same durable fresh-batch artifact must not count it twice.
    archive.record_training_parent_batch(root.policy_id, epoch=1, rewards=[2.0, 5.0])
    assert archive.nodes[root.policy_id].n == 2
    assert archive.nodes[root.policy_id].q == 4.0

    reloaded = PolicyArchive(tmp_path / "policy_archive.json", expected_rollouts=2)
    assert reloaded.nodes[root.policy_id].n == 2
    assert reloaded.nodes[root.policy_id].q == 4.0


def test_historical_training_parent_batch_rejects_conflicting_retry(tmp_path):
    archive = PolicyArchive(tmp_path / "policy_archive.json", expected_rollouts=2)
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[1.0, 2.0])
    archive.record_training_parent_batch(root.policy_id, epoch=1, rewards=[3.0, 4.0])
    try:
        archive.record_training_parent_batch(root.policy_id, epoch=1, rewards=[3.0, 5.0])
    except RuntimeError as exc:
        assert "conflicting PAST training_parent_fresh observation" in str(exc)
    else:
        raise AssertionError("conflicting fresh parent observation was accepted")


def test_fresh_historical_observation_changes_next_puct_choice(tmp_path):
    archive = PolicyArchive(tmp_path / "policy_archive.json", expected_rollouts=1)
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[10.0])

    adapter = tmp_path / "child-adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"child")
    child = archive.append_child(
        parent_policy_id=root.policy_id,
        adapter_path=str(adapter),
        optimizer_state_dir=None,
    )
    assert archive.select(epoch=1).policy_id == child.policy_id
    archive.record_direct_batch(child.policy_id, epoch=1, rewards=[9.0])

    # This is the fresh result of selecting root as the historical parent at
    # epoch 1.  It turns root's Q from 10 to mean(10, 0)=5 and N from 1 to 2.
    archive.record_training_parent_batch(root.policy_id, epoch=1, rewards=[0.0])
    assert archive.nodes[root.policy_id].n == 2
    assert archive.nodes[root.policy_id].q == 5.0

    # The next PUCT decision must consume the changed N/Q, not retain root's
    # original one-observation advantage.  Here the active child now wins.
    selected = archive.select_training_parent(epoch=2)
    assert selected.policy_id == child.policy_id
    scores = archive.selection_events[-1]["scores"]
    assert scores[root.policy_id] < scores[child.policy_id]


def test_v1_policy_archive_is_rejected_to_prevent_resuming_stale_puct_stats(tmp_path):
    path = tmp_path / "policy_archive.json"
    archive = PolicyArchive(path, expected_rollouts=1)
    payload = utils.read_json(path)
    payload["schema_version"] = "nanodiscover-past/v1"
    utils.write_json(path, payload)
    try:
        PolicyArchive(path, expected_rollouts=1)
    except RuntimeError as exc:
        assert "v2 is required" in str(exc)
    else:
        raise AssertionError("v1 archive with missing historical-parent N/Q was accepted")
