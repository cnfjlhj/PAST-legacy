from types import SimpleNamespace

import main


def cfg(offset):
    return SimpleNamespace(campaign_seed_offset=offset, past_training_seed_lane_offset=500000)


def test_direct_seed_ranges_are_paired_and_nonoverlapping():
    assert main.direct_rollout_seed_base(cfg(0), epoch=0, rollout_count=64) == 0
    assert main.direct_rollout_seed_base(cfg(0), epoch=49, rollout_count=64) == 3136
    assert main.direct_rollout_seed_base(cfg(10_000_000), epoch=0, rollout_count=64) == 10_000_000
    assert main.direct_rollout_seed_base(cfg(20_000_000), epoch=49, rollout_count=64) == 20_003_136


def test_past_fresh_batch_uses_disjoint_dedicated_lane():
    c = cfg(10_000_000)
    assert main.past_training_rollout_seed_base(c, epoch=0, rollout_count=64) == 10_500_000
    assert main.past_training_rollout_seed_base(c, epoch=49, rollout_count=64) == 10_503_136
    direct_last = main.direct_rollout_seed_base(c, epoch=49, rollout_count=64) + 63
    fresh_first = main.past_training_rollout_seed_base(c, epoch=0, rollout_count=64)
    assert direct_last < fresh_first
