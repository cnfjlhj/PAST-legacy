from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "tasks/circle_packing/launchers/single_node/run_npu_smoke.sh"
SETUP_GUIDE = ROOT / "NPU_SETUP.md"


def test_npu_launcher_has_valid_shell_syntax():
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)


def test_npu_launcher_preserves_ascend_contract():
    text = LAUNCHER.read_text()
    for required in (
        "NANODISCOVER_GENERATOR_ACCELERATOR_TYPE",
        "Ascend910B3",
        "NANODISCOVER_GENERATOR_RESOURCE_KEY",
        "NPU",
        "NANODISCOVER_SEQUENCE_PARALLEL_SIZE",
        "NANODISCOVER_USE_REMOVE_PADDING",
        "NANODISCOVER_TRAINER_LOGPROB_COMPUTE_DTYPE",
        "NANODISCOVER_REFERENCE_LOGPROB_VOCAB_CHUNK_SIZE",
        "NANODISCOVER_LORA_TARGET_MODULES",
        "lm_head",
    ):
        assert required in text


def test_npu_setup_matches_launcher_defaults():
    text = SETUP_GUIDE.read_text()
    for setting in (
        "NANODISCOVER_GENERATOR_DATA_PARALLEL_SIZE=2",
        "NANODISCOVER_TRAINER_NUM_WORKERS=2",
        "NANODISCOVER_SEQUENCE_PARALLEL_SIZE=2",
        "NANODISCOVER_GENERATOR_ACCELERATOR_TYPE=Ascend910B3",
        "NANODISCOVER_GENERATOR_RESOURCE_KEY=NPU",
        "NANODISCOVER_REFERENCE_LOGPROB_VOCAB_CHUNK_SIZE=1024",
    ):
        assert setting in text
