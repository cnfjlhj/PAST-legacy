# Patches

## Ray Data LLM LoRA fix (`vllm_engine_stage.py`)

The CUDA setup pins `ray[llm]==2.54.0`. The bundled stage forwards each row's LoRA request to the generation engine. Without per-row dispatch, training can update an adapter while generation still uses the base model.

For background, see [Ray pull request #62609](https://github.com/ray-project/ray/pull/62609). Apply the replacement only to the dedicated environment for the pinned version.

After installing `requirements.txt`, apply the patch by replacing the affected file in your Ray installation:

```bash
cp patches/vllm_engine_stage.py \
  "$(python3 -c 'import ray, os; print(os.path.dirname(ray.__file__))')/llm/_internal/batch/stages/vllm_engine_stage.py"
```

Run this from the repository root with your runtime venv activated.
