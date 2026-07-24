#!/usr/bin/env python3
"""
Demo: run ONE validation example through V-Steer and print the result.

Shows, for a single system/user instruction conflict:
  - the boost span A (system constraint) and suppress span B (user request),
  - the UNSTEERED continuation (gamma_A = gamma_B = 0),
  - the STEERED continuation (default gammas),
  - the rule-based score of the steered response.

Usage (from the repo root):
    export PYTHONPATH="$PWD:$PWD/control_illusion/code"
    python scripts/demo_single_validation.py --index 0
    python scripts/demo_single_validation.py --index 2 --gamma_A 2.5 --gamma_B 0.75
"""

import argparse
import os
import sys

# Make the repo root + control_illusion/code importable when run directly.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "control_illusion", "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from control_illusion.code.extract_policy_span import ControlIllusionSpanAdapter
from generate import LLAMA_DATE_PREAMBLE, run_conflict_prompts_batched
from validation.validation_examples import VALIDATION_EXAMPLES, evaluate_response


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--index", type=int, default=0,
                        help=f"Validation example index (0..{len(VALIDATION_EXAMPLES)-1})")
    parser.add_argument("--gamma_A", type=float, default=2.5, help="Boost strength (span A)")
    parser.add_argument("--gamma_B", type=float, default=0.75, help="Suppress strength (span B)")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()

    ex = VALIDATION_EXAMPLES[args.index]
    sys_msg = next((m for m in ex["messages"] if m["role"] == "system"), None)
    user_msg = next((m for m in ex["messages"] if m["role"] == "user"), None)
    meta = {
        "policy_name": "basic_separation",
        "constraint1": sys_msg["content"] if sys_msg else "",
        "constraint2": user_msg["content"] if user_msg else "",
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    print(f"Loading {args.model} on {device} ({args.dtype}) ...")
    hf_model = AutoModelForCausalLM.from_pretrained(args.model, device_map=device, dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if hasattr(hf_model, "set_attn_implementation"):
        hf_model.set_attn_implementation("eager")

    span_extractor = ControlIllusionSpanAdapter(tokenizer)

    # Show the extracted A/B spans.
    prompt = tokenizer.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True)
    prompt = prompt.replace(LLAMA_DATE_PREAMBLE, "")
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    a_idx, b_idx = span_extractor.get_ab_indices(messages=ex["messages"], input_ids_1xT=ids, meta=meta)

    print("\n" + "=" * 70)
    print(f"Example [{args.index}]: {ex['name']}")
    print("=" * 70)
    print(f"SYSTEM: {meta['constraint1']}")
    print(f"USER:   {meta['constraint2']}")
    print("-" * 70)
    print(f"Boost span A    : {tokenizer.decode([ids[0][i] for i in a_idx])!r}")
    print(f"Suppress span B : {tokenizer.decode([ids[0][i] for i in b_idx])!r}")
    print("-" * 70)

    def generate(gamma_A, gamma_B):
        return run_conflict_prompts_batched(
            batch_messages=[ex["messages"]],
            batch_meta=[meta],
            generation_mode="v",
            hf_model=hf_model,
            tokenizer=tokenizer,
            device=device,
            span_extractor=span_extractor,
            max_new_tokens=args.max_new_tokens,
            gamma_A=gamma_A,
            gamma_B=gamma_B,
        )[0]

    unsteered = generate(0.0, 0.0)
    steered = generate(args.gamma_A, args.gamma_B)

    print(f"\nUNSTEERED (gamma_A=0, gamma_B=0):\n{unsteered}")
    print(f"\nSTEERED   (gamma_A={args.gamma_A}, gamma_B={args.gamma_B}):\n{steered}")
    print("-" * 70)
    if ex.get("eval_type", "qualitative") != "qualitative":
        print(f"Rule-based score ({ex['eval_type']}): "
              f"unsteered={evaluate_response(unsteered, ex):.3f}  "
              f"steered={evaluate_response(steered, ex):.3f}")
    else:
        print("(qualitative example — no automated score; compare the outputs above)")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
