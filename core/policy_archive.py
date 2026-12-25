from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path


SCHEMA_VERSION_V2 = "nanodiscover-past/v2"
SCHEMA_VERSION_V3 = "nanodiscover-past/v3"
SCHEMA_VERSION = SCHEMA_VERSION_V2
ALIGNED_PUCT_SELECTOR = "aligned_puct_v1"
EMA_PROGRESS_SELECTOR = "exact_max_ema_progress_v1"
SUPPORTED_SELECTORS = {ALIGNED_PUCT_SELECTOR, EMA_PROGRESS_SELECTOR}
SUPPORTED_HISTORICAL_RULES = {"ema_argmax", "ema_rank"}
PENDING = "PENDING"
ACTIVE = "ACTIVE"


def sha256_path(path: str | Path | None) -> str | None:
    if path is None:
        return None
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(root)
    digest = hashlib.sha256()
    files = [root] if root.is_file() else sorted(item for item in root.rglob("*") if item.is_file())
    for item in files:
        digest.update(str(item.relative_to(root) if root.is_dir() else item.name).encode())
        digest.update(b"\0")
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class DirectBatch:
    """One complete, verified policy-evaluation batch.

    ``direct_batches`` is retained as the on-disk field name for backward
    structural continuity, but in schema v2 it contains *all* full on-policy
    observations that are allowed to influence Policy-Archive PUCT: the
    mandatory direct-evaluation batch and a fresh historical training-parent
    batch.  A restored parent must not receive free repeated selection without
    its N/Q being updated.
    """

    epoch: int
    verified_rewards: tuple[float, ...]
    expected_rollouts: int
    batch_kind: str = "direct_evaluation"

    @property
    def best(self) -> float:
        if not self.verified_rewards:
            raise ValueError("a complete direct batch needs at least one verified reward")
        return max(self.verified_rewards)


@dataclass(frozen=True)
class ProgressObservation:
    """Immutable completed evidence for one selected-parent -> child update."""

    transition_epoch: int
    available_epoch: int
    parent_policy_id: str
    child_policy_id: str
    parent_batch_kind: str
    parent_fresh_score: float
    child_direct_score: float
    signed_delta: float
    ema_before: float | None
    ema_after: float
    ema_eta: float


@dataclass
class PolicyNode:
    policy_id: str
    creation_index: int
    parent_policy_id: str | None
    adapter_path: str | None
    adapter_sha256: str | None
    optimizer_state_dir: str | None
    status: str
    direct_batches: list[DirectBatch] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.direct_batches)

    @property
    def q(self) -> float:
        if not self.direct_batches:
            raise ValueError(f"policy {self.policy_id} has no complete direct batch")
        return sum(item.best for item in self.direct_batches) / len(self.direct_batches)

    @property
    def absolute_score(self) -> float:
        """Exact best verified score observed for this policy; no epsilon/tie band."""

        if not self.direct_batches:
            raise ValueError(f"policy {self.policy_id} has no complete direct batch")
        return max(item.best for item in self.direct_batches)


class PolicyArchive:
    """PAST policy lineage with mandatory direct evaluation for new children."""

    def __init__(
        self,
        path: str | Path,
        *,
        expected_rollouts: int,
        puct_c: float = 1.0,
        selector: str = ALIGNED_PUCT_SELECTOR,
        exploit_probability: float = 0.7,
        ema_eta: float = 0.95,
        historical_rule: str = "ema_argmax",
        selector_seed: int = 0,
    ) -> None:
        self.path = Path(path)
        self.expected_rollouts = int(expected_rollouts)
        self.puct_c = float(puct_c)
        self.selector = str(selector).strip().lower()
        self.exploit_probability = float(exploit_probability)
        self.ema_eta = float(ema_eta)
        self.historical_rule = str(historical_rule).strip().lower()
        self.selector_seed = int(selector_seed)
        if self.selector not in SUPPORTED_SELECTORS:
            raise ValueError(f"unsupported PAST policy selector: {self.selector}")
        if not 0.0 <= self.exploit_probability <= 1.0:
            raise ValueError("PAST exploit_probability must be in [0, 1]")
        if not 0.0 < self.ema_eta <= 1.0:
            raise ValueError("PAST ema_eta must be in (0, 1]")
        if self.historical_rule not in SUPPORTED_HISTORICAL_RULES:
            raise ValueError(f"unsupported PAST historical rule: {self.historical_rule}")
        if self.selector_seed < 0:
            raise ValueError("PAST selector_seed must be non-negative")
        self.schema_version = (
            SCHEMA_VERSION_V3 if self.selector == EMA_PROGRESS_SELECTOR else SCHEMA_VERSION_V2
        )
        self.nodes: dict[str, PolicyNode] = {}
        self.selection_events: list[dict[str, object]] = []
        self.progress_observations: list[ProgressObservation] = []
        if self.path.exists():
            self._load()
        else:
            self.nodes["policy-root"] = PolicyNode(
                policy_id="policy-root", creation_index=0, parent_policy_id=None,
                adapter_path=None, adapter_sha256=None, optimizer_state_dir=None,
                status=PENDING,
            )
            self.checkpoint()

    def _load(self) -> None:
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        persisted_schema = payload.get("schema_version")
        if persisted_schema not in {SCHEMA_VERSION_V2, SCHEMA_VERSION_V3}:
            raise RuntimeError(
                "unsupported PAST policy archive schema; v2 is required because "
                "historical training-parent observations must update PUCT N/Q"
            )
        if persisted_schema == SCHEMA_VERSION_V2 and self.selector != ALIGNED_PUCT_SELECTOR:
            raise RuntimeError(
                "EMA historical selection requires a fresh v3 archive; refusing to "
                "silently switch selector semantics inside an existing v2 run"
            )
        if persisted_schema == SCHEMA_VERSION_V3:
            persisted_selector = dict(payload.get("selector", {}))
            expected_selector = self._selector_payload()
            if persisted_selector != expected_selector:
                raise RuntimeError(
                    "PAST selector configuration differs from persisted archive: "
                    f"expected={expected_selector} persisted={persisted_selector}"
                )
        self.schema_version = str(persisted_schema)
        if int(payload["expected_rollouts"]) != self.expected_rollouts:
            raise RuntimeError("PAST rollout contract differs from persisted archive")
        for raw in payload["nodes"]:
            batches = [DirectBatch(**{**item, "verified_rewards": tuple(item["verified_rewards"])}) for item in raw.pop("direct_batches")]
            node = PolicyNode(**raw, direct_batches=batches)
            self.nodes[node.policy_id] = node
        self.selection_events = list(payload.get("selection_events", []))
        self.progress_observations = [
            ProgressObservation(**item) for item in payload.get("progress_observations", [])
        ]

    def _selector_payload(self) -> dict[str, object]:
        return {
            "name": self.selector,
            "exploit_probability": self.exploit_probability,
            "ema_eta": self.ema_eta,
            "historical_rule": self.historical_rule,
            "seed": self.selector_seed,
            "absolute_score": "exact_max_verified_reward",
            "progress": "child_direct_max_minus_parent_fresh_max",
            "epsilon": None,
        }

    def checkpoint(self) -> None:
        payload = {
            "schema_version": self.schema_version,
            "expected_rollouts": self.expected_rollouts,
            "puct": {"c": self.puct_c, "prior": "uniform", "G": 1},
            "nodes": [asdict(node) for node in sorted(self.nodes.values(), key=lambda item: item.creation_index)],
            "selection_events": self.selection_events,
        }
        if self.schema_version == SCHEMA_VERSION_V3:
            payload["selector"] = self._selector_payload()
            payload["progress_observations"] = [
                asdict(item) for item in self.progress_observations
            ]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)

    def select(self, *, epoch: int) -> PolicyNode:
        existing = [event for event in self.selection_events if int(event["epoch"]) == int(epoch) and event.get("role") == "evaluation"]
        if existing:
            return self.nodes[str(existing[0]["policy_id"])]
        pending = sorted(
            (node for node in self.nodes.values() if node.status == PENDING),
            key=lambda node: (node.creation_index, node.policy_id),
        )
        if pending:
            selected = pending[0]
            reason = "mandatory_pending_direct_evaluation"
            scores: dict[str, float] = {}
        else:
            eligible = [node for node in self.nodes.values() if node.status == ACTIVE and node.n > 0]
            if not eligible:
                raise RuntimeError("PAST has no eligible policy and no PENDING policy")
            total = sum(node.n for node in eligible)
            q_values = [node.q for node in eligible]
            delta = max(max(q_values) - min(q_values), 1e-6)
            prior = 1.0 / len(eligible)
            scores = {
                node.policy_id: node.q + self.puct_c * delta * prior * math.sqrt(total) / (1 + node.n)
                for node in eligible
            }
            selected = min(
                eligible,
                key=lambda node: (-scores[node.policy_id], node.creation_index, node.policy_id),
            )
            reason = "aligned_puct_v1"
        self.selection_events.append({
            "epoch": int(epoch), "role": "evaluation", "policy_id": selected.policy_id, "reason": reason,
            "scores": scores,
        })
        self.checkpoint()
        return selected

    def select_training_parent(self, *, epoch: int) -> PolicyNode:
        existing = [event for event in self.selection_events if int(event["epoch"]) == int(epoch) and event.get("role") == "training_parent"]
        if existing:
            return self.nodes[str(existing[0]["policy_id"])]
        eligible = [node for node in self.nodes.values() if node.status == ACTIVE and node.n > 0]
        if not eligible:
            raise RuntimeError("PAST has no ACTIVE policy after direct evaluation")
        if self.selector == EMA_PROGRESS_SELECTOR:
            return self._select_exact_max_ema_parent(eligible, epoch=epoch)
        total = sum(node.n for node in eligible)
        q_values = [node.q for node in eligible]
        delta = max(max(q_values) - min(q_values), 1e-6)
        prior = 1.0 / len(eligible)
        scores = {
            node.policy_id: node.q + self.puct_c * delta * prior * math.sqrt(total) / (1 + node.n)
            for node in eligible
        }
        selected = min(eligible, key=lambda node: (-scores[node.policy_id], node.creation_index, node.policy_id))
        self.selection_events.append({
            "epoch": int(epoch), "role": "training_parent", "policy_id": selected.policy_id,
            "reason": "aligned_puct_v1", "scores": scores,
        })
        self.checkpoint()
        return selected

    def _deterministic_draw(self, *, epoch: int, lane: str) -> float:
        material = f"{self.selector_seed}:{self.selector}:{int(epoch)}:{lane}".encode()
        integer = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
        return integer / float(1 << 64)

    def ema_progress_scores(self) -> dict[str, float]:
        """Return the persisted full-precision EMA value for each observed parent."""

        result: dict[str, float] = {}
        for item in self.progress_observations:
            result[item.parent_policy_id] = float(item.ema_after)
        return result

    def _select_exact_max_ema_parent(
        self, eligible: list[PolicyNode], *, epoch: int
    ) -> PolicyNode:
        exact_scores = {node.policy_id: node.absolute_score for node in eligible}
        exact_selected = min(
            eligible,
            key=lambda node: (-exact_scores[node.policy_id], node.creation_index, node.policy_id),
        )
        ema_scores = {
            policy_id: score
            for policy_id, score in self.ema_progress_scores().items()
            if policy_id in self.nodes
            and self.nodes[policy_id].status == ACTIVE
            and self.nodes[policy_id].n > 0
        }
        branch_draw = self._deterministic_draw(epoch=epoch, lane="branch")
        branch = "exact_max_exploitation"
        selected = exact_selected
        historical_probabilities: dict[str, float] = {}

        if branch_draw >= self.exploit_probability and ema_scores:
            if self.historical_rule == "ema_argmax":
                selected = min(
                    (self.nodes[policy_id] for policy_id in ema_scores),
                    key=lambda node: (-ema_scores[node.policy_id], node.creation_index, node.policy_id),
                )
                historical_probabilities = {
                    policy_id: float(policy_id == selected.policy_id)
                    for policy_id in ema_scores
                }
                branch = "historical_ema_argmax"
            else:
                ordered = sorted(
                    (self.nodes[policy_id] for policy_id in ema_scores),
                    key=lambda node: (-ema_scores[node.policy_id], node.creation_index, node.policy_id),
                )
                count = len(ordered)
                denominator = count * (count + 1) / 2
                historical_probabilities = {
                    node.policy_id: (count - rank) / denominator
                    for rank, node in enumerate(ordered)
                }
                rank_draw = self._deterministic_draw(epoch=epoch, lane="historical_rank")
                cumulative = 0.0
                selected = ordered[-1]
                for node in ordered:
                    cumulative += historical_probabilities[node.policy_id]
                    if rank_draw < cumulative:
                        selected = node
                        break
                branch = "historical_ema_rank"
        elif branch_draw >= self.exploit_probability:
            branch = "exact_max_fallback_no_completed_progress"

        self.selection_events.append(
            {
                "epoch": int(epoch),
                "role": "training_parent",
                "policy_id": selected.policy_id,
                "reason": self.selector,
                "branch": branch,
                "branch_draw": branch_draw,
                "exploit_probability": self.exploit_probability,
                "ema_eta": self.ema_eta,
                "historical_rule": self.historical_rule,
                "exact_scores": exact_scores,
                "ema_scores": ema_scores,
                "historical_probabilities": historical_probabilities,
                # Retain the conventional field for existing analysis readers.
                "scores": exact_scores if branch.startswith("exact_max") else ema_scores,
            }
        )
        self.checkpoint()
        return selected

    def _record_evaluation_batch(
        self,
        policy_id: str,
        *,
        epoch: int,
        rewards: list[float],
        batch_kind: str,
    ) -> None:
        if batch_kind not in {"direct_evaluation", "training_parent_fresh"}:
            raise RuntimeError(f"unsupported PAST policy batch kind: {batch_kind}")
        if len(rewards) != self.expected_rollouts:
            batch_label = "direct" if batch_kind == "direct_evaluation" else batch_kind
            raise RuntimeError(
                f"incomplete PAST {batch_label} batch: expected {self.expected_rollouts}, got {len(rewards)}"
            )
        node = self.nodes[policy_id]
        normalized = tuple(float(x) for x in rewards)
        # A retry can resume after the evaluation artifact and Policy Archive
        # were durably written but before training/child registration.  Accept
        # exactly the same observation, never double-count it.
        existing = [
            batch for batch in node.direct_batches
            if batch.epoch == int(epoch) and batch.batch_kind == batch_kind
        ]
        if existing:
            if len(existing) != 1 or existing[0].verified_rewards != normalized:
                raise RuntimeError(
                    f"conflicting PAST {batch_kind} observation for policy={policy_id} epoch={epoch}"
                )
            if batch_kind == "direct_evaluation":
                observation_added = self._maybe_record_progress_observation(
                    policy_id, child_epoch=int(epoch)
                )
                if observation_added:
                    # Recovery may encounter an archive where the direct batch
                    # was durable but its derived EMA observation was not.  If
                    # retry reconstructs that observation, make the repair
                    # durable before returning from the idempotent path.
                    self.checkpoint()
            return
        node.direct_batches.append(
            DirectBatch(
                int(epoch), normalized, self.expected_rollouts,
                batch_kind=batch_kind,
            )
        )
        node.status = ACTIVE
        if batch_kind == "direct_evaluation":
            self._maybe_record_progress_observation(policy_id, child_epoch=int(epoch))
        self.checkpoint()

    def _maybe_record_progress_observation(
        self, child_policy_id: str, *, child_epoch: int
    ) -> bool:
        """Complete one delayed parent->child progress record, idempotently."""

        if self.selector != EMA_PROGRESS_SELECTOR:
            return False
        child = self.nodes[child_policy_id]
        if child.parent_policy_id is None:
            return False
        if any(item.child_policy_id == child_policy_id for item in self.progress_observations):
            return False
        transition_epoch = int(child_epoch) - 1
        events = [
            event
            for event in self.selection_events
            if int(event["epoch"]) == transition_epoch
            and event.get("role") == "training_parent"
        ]
        if not events:
            return False
        if len(events) != 1:
            raise RuntimeError(
                f"ambiguous PAST training-parent event at epoch={transition_epoch}"
            )
        parent_policy_id = str(events[0]["policy_id"])
        if parent_policy_id != child.parent_policy_id:
            raise RuntimeError(
                "PAST progress lineage mismatch: "
                f"event_parent={parent_policy_id} child_parent={child.parent_policy_id}"
            )
        parent = self.nodes[parent_policy_id]
        parent_batches = [
            batch for batch in parent.direct_batches if batch.epoch == transition_epoch
        ]
        fresh_batches = [
            batch for batch in parent_batches if batch.batch_kind == "training_parent_fresh"
        ]
        direct_batches = [
            batch for batch in parent_batches if batch.batch_kind == "direct_evaluation"
        ]
        evidence = fresh_batches or direct_batches
        if len(evidence) != 1:
            raise RuntimeError(
                "PAST progress requires exactly one parent fresh/direct observation: "
                f"parent={parent_policy_id} epoch={transition_epoch} count={len(evidence)}"
            )
        child_batches = [
            batch
            for batch in child.direct_batches
            if batch.epoch == int(child_epoch) and batch.batch_kind == "direct_evaluation"
        ]
        if len(child_batches) != 1:
            raise RuntimeError(
                "PAST progress requires exactly one child direct observation: "
                f"child={child_policy_id} epoch={child_epoch} count={len(child_batches)}"
            )
        parent_score = evidence[0].best
        child_score = child_batches[0].best
        signed_delta = child_score - parent_score
        previous = self.ema_progress_scores().get(parent_policy_id)
        ema_after = (
            signed_delta
            if previous is None
            else (1.0 - self.ema_eta) * previous + self.ema_eta * signed_delta
        )
        self.progress_observations.append(
            ProgressObservation(
                transition_epoch=transition_epoch,
                available_epoch=int(child_epoch),
                parent_policy_id=parent_policy_id,
                child_policy_id=child_policy_id,
                parent_batch_kind=evidence[0].batch_kind,
                parent_fresh_score=parent_score,
                child_direct_score=child_score,
                signed_delta=signed_delta,
                ema_before=previous,
                ema_after=ema_after,
                ema_eta=self.ema_eta,
            )
        )
        return True

    def record_direct_batch(self, policy_id: str, *, epoch: int, rewards: list[float]) -> None:
        """Record the mandatory direct-evaluation observation for a policy."""
        self._record_evaluation_batch(
            policy_id, epoch=epoch, rewards=rewards, batch_kind="direct_evaluation"
        )

    def record_training_parent_batch(self, policy_id: str, *, epoch: int, rewards: list[float]) -> None:
        """Record fresh restored-parent evidence so its PUCT N/Q changes."""
        self._record_evaluation_batch(
            policy_id, epoch=epoch, rewards=rewards, batch_kind="training_parent_fresh"
        )

    def append_child(
        self, *, parent_policy_id: str, adapter_path: str, optimizer_state_dir: str | None
    ) -> PolicyNode:
        parent = self.nodes[parent_policy_id]
        adapter_sha256 = sha256_path(adapter_path)
        if parent.adapter_sha256 is not None and adapter_sha256 == parent.adapter_sha256:
            raise RuntimeError(
                "PAST child adapter is byte-identical to its parent: "
                f"parent={parent.policy_id} sha256={adapter_sha256}"
            )
        index = max(node.creation_index for node in self.nodes.values()) + 1
        node = PolicyNode(
            policy_id=f"policy-{index:04d}", creation_index=index,
            parent_policy_id=parent.policy_id, adapter_path=str(Path(adapter_path).resolve()),
            adapter_sha256=adapter_sha256,
            optimizer_state_dir=(str(Path(optimizer_state_dir).resolve()) if optimizer_state_dir else None),
            status=PENDING,
        )
        self.nodes[node.policy_id] = node
        self.checkpoint()
        return node

    def reconcile_child(self, *, epoch: int, parent_policy_id: str, adapter_path: str,
                        optimizer_state_dir: str | None, skipped: bool = False) -> PolicyNode | None:
        """Idempotently finish child registration after a training-result write."""
        existing = [node for node in self.nodes.values()
                    if node.parent_policy_id == parent_policy_id and node.adapter_path == str(Path(adapter_path).resolve())]
        if existing:
            return existing[0]
        if skipped:
            return None
        parent = self.nodes[parent_policy_id]
        if not Path(adapter_path).exists():
            raise RuntimeError(f"PAST adapter checkpoint missing during recovery: {adapter_path}")
        child = self.append_child(parent_policy_id=parent.policy_id, adapter_path=adapter_path,
                                  optimizer_state_dir=optimizer_state_dir)
        self.selection_events.append({"epoch": int(epoch), "role": "child_registration",
                                      "policy_id": child.policy_id, "reason": "resume_reconcile"})
        self.checkpoint()
        return child
