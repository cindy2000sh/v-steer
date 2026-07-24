# V-Steer: Steering Instruction Hierarchies at Inference Time

![Steering Instruction Hierarchies at Inference Time overview](intro.png)

This is the official repository implementing the inference-time instruction-hierarchy
steering method (V-Steer) from [*Steering Instruction Hierarchies at Inference Time*](https://openreview.net/forum?id=pNIPTlDJEX)
at the Third Conference on Language Modeling (COLM 2026).

## Introduction

Instruction hierarchies are a core safety assumption of language model deployment:
higher priority inputs, such as system prompts, should override conflicting lower
priority inputs from users or tools. Yet frontier LLMs often violate this hierarchy.
We introduce V-Steer, a training-free inference time method that restores privileged
influence by editing cached value vectors at prompt positions. Using direct logit
attribution on the first next token prediction, V-Steer identifies heads where lower
priority spans dominate privileged ones, then boosts privileged spans and suppresses
conflicting lower priority spans through in-place multiplicative edits to cached V
tensors. Since the method acts only on cached values, it preserves KV cached decoding,
remains compatible with fused attention backends, and adds only a one time prefill
overhead. Across models from 7B to 70B, this attribution guided intervention raises
primary constraint accuracy from under 18% up to 92% on controlled role conflict
benchmarks, and on broader instruction hierarchy evaluations substantially outperforms
prompt only baselines while matching or exceeding SoTA training based methods on 3 of 4
scales of LLMs, all with zero per token overhead.

This repository contains: V-Steer with a predefined (ground-truth)
span and DLA head selection, applied to three benchmarks:

- **`control_illusion`** — the conflicting-instructions dataset.
- **`validation`** — a small set of hard-coded system/user conflicts with
  automated, rule-based scoring.
- **`ih_eval`** — the IHEval instruction-hierarchy suite (rule-following, safety,
  task-execution, tool-use).

## Install

```bash
conda create -n vsteer python=3.10
conda activate vsteer
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab')"
# bitsandbytes only needed for int8 (e.g. 70B); vllm only needed for the `none` baseline.
```

`requirements.txt` pins `torch==2.10.0` from the `cu128` wheel index (tested on a
CUDA 12.x driver) and caps `transformers<5`. If your CUDA driver differs, edit the
`--extra-index-url` suffix in `requirements.txt` (e.g. `cu121`/`cu124`) so torch
matches your driver — an unpinned/newer torch may require a newer driver and fall
back to CPU. Verified from a clean venv: `torch 2.10.0+cu128`, `transformers 4.57.6`,
`cuda_available=True`, and validation reproduces mean 0.901.

## Run

The launch scripts set `PYTHONPATH` for you (relative to the repo root):

```bash
bash scripts/run_control_illusion.sh   # default control_illusion V-Steer experiment
bash scripts/run_validation.sh         # default validation V-Steer experiment
```

Or invoke `benchmark_launcher.py` directly after setting `PYTHONPATH` so the
top-level modules and the `control_illusion` / `validation` packages resolve:

```bash
export PYTHONPATH="$PWD:$PWD/control_illusion/code"
python -m benchmark_launcher --cfg control_illusion/configs/llama_standard_v.yaml
python -m benchmark_launcher --cfg validation/configs/llama_validation_v.yaml
```

- `control_illusion` responses go to `control_illusion/results/` and rule-based
  analysis CSVs to `control_illusion/analysis/`.
- `validation` responses + per-example scores go to `validation/results/`; the
  automated-metric mean is printed at the end.

### ih_eval (V-Steer on the IHEval suite)

`ih_eval` uses the same V-Steer core but has its own eval harness (not the
`benchmark_launcher` cfg path). The preprocessed steering inputs are bundled, so
it runs directly:

```bash
bash scripts/run_iheval.sh        # full run (all 25 task settings)
bash scripts/run_iheval.sh 5      # smoke test: 5 examples per task
```

Outputs go to `ih_eval/eval_output/`, per-task scores to `ih_eval/record/`, and
a summary table is printed at the end. Default V-Steer setting is
`gamma_A=2.5, gamma_B=0.75` (override via `IHEVAL_MODEL`, `IHEVAL_GAMMA_A`, etc.).

### Single-example demo

Run one validation example and print the boost/suppress spans and the
unsteered-vs-steered outputs:

```bash
export PYTHONPATH="$PWD:$PWD/control_illusion/code"
python scripts/demo_single_validation.py --index 0
```

## Layout

```
ih_steer/
  generate.py             # run_conflict_prompts_batched: modes "none" (vLLM) and "v" (V-Steer)
  steering.py             # steer_past_kv_V + steered token-by-token generation
  dla.py                  # DLA head scoring (span_dla_from_hf_attn, select_bad_kv_heads)
  utils.py                # config loading, resume keys, helpers
  benchmark_launcher.py   # --cfg dispatcher over the benchmark registry

  control_illusion/
    run_benchmark.py      # run_from_cfg for the conflicting-instructions dataset
    configs/llama_standard_v.yaml
    data/conflicting_instructions.jsonl
    code/
      extract_policy_span.py       # ControlIllusionSpanAdapter (ground-truth A/B spans)
      priority_control_policies.py # policy prompt templates + data loader + evaluators
      conflicts_dict.py / conflicts.py / instructions.py / instructions_util.py
      analyze.py                   # rule-based compliance analysis

  validation/
    run_benchmark.py      # run_from_cfg for the hard-coded validation set
    validation_examples.py# VALIDATION_EXAMPLES + rule-based evaluate_response
    configs/llama_validation_v.yaml

  ih_eval/
    run_v_steering.py     # default V-Steer runner over the IHEval suite (only runner kept)
    eval_commons.py       # shared model load / data read / eval orchestration
    extract_policy_span.py# A/B span logic for IHEval prompts
    src/                  # IHEval rule-based evaluators + score recording
    benchmark/**/steering/**/input_data.json   # preprocessed steering inputs

  scripts/
    run_control_illusion.sh   # launch the default control_illusion experiment
    run_validation.sh         # launch the default validation experiment
    run_iheval.sh             # launch the default IHEval V-Steer run
    demo_single_validation.py # run one example, print spans + steered output
    common.sh                 # shared PYTHONPATH/repo-root setup
```

## Acknowledgements

This repository builds on two prior benchmarks, whose datasets and evaluation code
we adapt:

- **IHEval** — [ytyz1307zzh/IHEval](https://github.com/ytyz1307zzh/IHEval): the
  instruction-hierarchy evaluation suite (rule-following, safety, task-execution,
  tool-use) used in our `ih_eval/` benchmark.
- **llm-instruction-conflicts** — [yilin-geng/llm-instruction-conflicts](https://github.com/yilin-geng/llm-instruction-conflicts):
  the conflicting-instructions dataset, policies, and evaluators used in our
  `control_illusion/` benchmark.

## Citation

```bibtex
@inproceedings{
zeng2026steering,
title={Steering Instruction Hierarchies at Inference Time},
author={Siqi Zeng and Sewoong Lee and Han Zhao and Julia Hockenmaier},
booktitle={Third Conference on Language Modeling},
year={2026},
url={https://openreview.net/forum?id=pNIPTlDJEX}
}
```

## Contact

Contact Siqi Zeng at [siqi6@illinois.edu](mailto:siqi6@illinois.edu) or open an issue on this repository.
