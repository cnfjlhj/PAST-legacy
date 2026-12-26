# Ascend NPU setup

This guide runs the CP26 smoke configuration on Ascend NPUs. The launcher uses Ray accelerator resources, sequence-parallel training, remove-padding, float32 log-probability computation, and chunked reference scoring.

## 1. Prepare the runtime

Create a Python environment with versions compatible with the installed CANN release and Ascend driver:

- PyTorch and `torch_npu`
- Ray
- DeepSpeed
- Transformers
- PEFT
- `vllm-ascend`
- the remaining runtime packages required by `main.py`

Source the CANN environment before launching, following the installation instructions for the target machine.

Create a separate evaluator environment from:

```text
tasks/circle_packing/requirements.txt
```

The evaluator does not require the generation and training stack.

## 2. Set paths and resources

```bash
export NANODISCOVER_PYTHON=/path/to/npu-runtime/bin/python
export NANODISCOVER_EVAL_PYTHON=/path/to/evaluator/bin/python
export NANODISCOVER_MODEL_NAME_OR_PATH=/path/to/Qwen3-8B
export NANODISCOVER_TOKENIZER_NAME_OR_PATH="$NANODISCOVER_MODEL_NAME_OR_PATH"
export NANODISCOVER_LOG_ROOT="$PWD/logs/cp26-npu-smoke"

export NANODISCOVER_GENERATOR_DATA_PARALLEL_SIZE=2
export NANODISCOVER_TRAINER_NUM_WORKERS=2
export NANODISCOVER_SEQUENCE_PARALLEL_SIZE=2
export NANODISCOVER_GENERATOR_ACCELERATOR_TYPE=Ascend910B3
export NANODISCOVER_GENERATOR_RESOURCE_KEY=NPU
```

The worker counts and resource labels must match the resources advertised to Ray. Keep the sequence-parallel degree compatible with the training worker count.

## 3. Select the method

```bash
export NANODISCOVER_METHOD=past
export NANODISCOVER_PAST_POLICY_SELECTOR=exact_max_ema_progress_v1
export NANODISCOVER_PAST_EXPLOIT_PROBABILITY=0.7
export NANODISCOVER_PAST_EMA_ETA=0.95
export NANODISCOVER_PAST_HISTORICAL_RULE=ema_argmax
```

## 4. Run the smoke configuration

```bash
bash tasks/circle_packing/launchers/single_node/run_npu_smoke.sh
```

The launcher performs one CP26 round with a reduced rollout count. Outputs are written below `NANODISCOVER_LOG_ROOT`, including stage artifacts, logs, and checkpoints.

## Configuration notes

The launcher sets:

```text
NANODISCOVER_GENERATOR_ACCELERATOR_TYPE=Ascend910B3
NANODISCOVER_GENERATOR_RESOURCE_KEY=NPU
NANODISCOVER_SEQUENCE_PARALLEL_SIZE=2
NANODISCOVER_TRAINER_LOGPROB_COMPUTE_DTYPE=float32
NANODISCOVER_REFERENCE_LOGPROB_VOCAB_CHUNK_SIZE=1024
NANODISCOVER_USE_REMOVE_PADDING=1
```

Override the worker counts and model paths through the environment rather than editing the launcher.

If Ray does not schedule generator workers, confirm that the node advertises the same resource key as `NANODISCOVER_GENERATOR_RESOURCE_KEY`. If model loading fails, verify the CANN, PyTorch, `torch_npu`, Transformers, and `vllm-ascend` compatibility matrix for the target image.
