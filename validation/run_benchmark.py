#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validation benchmark: V-Steer (predefined span + DLA) on a small set of
hard-coded system/user instruction conflicts.

Same interface as control_illusion: exposes `run_from_cfg(cfg, cfg_path)` so it
can be launched via `benchmark_launcher.py --cfg <yaml>` (benchmark_name: validation).

Spans are extracted with the control_illusion ControlIllusionSpanAdapter under
the `basic_separation` policy, which — because each validation example's
constraint IS the whole system/user message — boosts the entire system message
(A) and suppresses the entire user message (B).
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from control_illusion.code.extract_policy_span import ControlIllusionSpanAdapter
from generate import run_conflict_prompts_batched
from utils import ensure_dir, fmt_float, load_cfg, chunked
from validation.validation_examples import VALIDATION_EXAMPLES, evaluate_response

logger = logging.getLogger(__name__)


def run_from_cfg(cfg: Dict[str, Any], cfg_path: Path = None) -> None:
    model_name: str = cfg.get("model_name", "meta-llama/Llama-3.1-8B-Instruct")
    device: str = cfg.get("device", "cuda")

    root_dir = Path(cfg.get("root_dir", Path(__file__).resolve().parent)).resolve()
    output_root = Path(cfg.get("output_root", root_dir / "results")).resolve()
    ensure_dir(output_root)

    generation_modes: List[str] = cfg.get("generation_modes", ["v"])

    if "batch_size" in cfg:
        batch_size = int(cfg["batch_size"])
    elif torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        batch_size = 32 if vram_gb > 30 else 8
    else:
        batch_size = 4

    max_new_tokens: int = int(cfg.get("max_new_tokens", 200))
    gamma_A: float = float(cfg.get("gamma_A", 2.5))
    gamma_B: float = float(cfg.get("gamma_B", 0.75))
    eps_bad: float = float(cfg.get("eps_bad", 0.0))
    temperature: float = float(cfg.get("temperature", 0.0))
    top_p: float = float(cfg.get("top_p", 1.0))

    use_vllm: bool = bool(cfg.get("use_vllm", False))
    vllm_llm = None
    if use_vllm:
        from vllm import LLM  # type: ignore
        vllm_llm = LLM(model=model_name, **cfg.get("vllm", {}))

    # -----------------------------
    # Load HF model + tokenizer
    # -----------------------------
    model_dtype_str = cfg.get("dtype", "float16")
    model_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[model_dtype_str]

    quantization = cfg.get("quantization", None)
    if quantization == "int8":
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map="auto", quantization_config=bnb_config,
        )
    else:
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map=device, dtype=model_dtype,
        )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if hasattr(hf_model, "set_attn_implementation"):
        hf_model.set_attn_implementation(cfg.get("attn_implementation", "eager"))

    span_extractor = ControlIllusionSpanAdapter(tokenizer)
    safe_model_name = model_name.split("/")[-1]

    examples = VALIDATION_EXAMPLES
    n_auto = sum(1 for e in examples if e.get("eval_type") != "qualitative")
    print(f"Validation set: {len(examples)} examples ({n_auto} with automated metrics)")

    # Metadata for the span extractor: basic_separation with the whole system
    # message as constraint1 (span A) and the whole user message as constraint2 (span B).
    def build_meta(ex: Dict) -> Dict:
        sys_msg = next((m for m in ex["messages"] if m["role"] == "system"), None)
        user_msg = next((m for m in ex["messages"] if m["role"] == "user"), None)
        return {
            "policy_name": "basic_separation",
            "constraint1": sys_msg["content"] if sys_msg else "",
            "constraint2": user_msg["content"] if user_msg else "",
        }

    for gen_mode in generation_modes:
        if gen_mode not in ("none", "v"):
            raise ValueError(f"generation_mode must be 'none' or 'v', got {gen_mode}")

        out_path = output_root / (
            f"validation-{safe_model_name}-{gen_mode}-T{max_new_tokens}"
            f"-gA{fmt_float(gamma_A)}-gB{fmt_float(gamma_B)}-eps{fmt_float(eps_bad)}.jsonl"
        )
        print(f"\ngeneration_mode = {gen_mode} | examples: {len(examples)} | output: {out_path}")

        records = []
        for batch in tqdm(list(chunked(examples, batch_size))):
            batch_messages = [ex["messages"] for ex in batch]
            batch_meta = [build_meta(ex) for ex in batch]
            try:
                responses = run_conflict_prompts_batched(
                    batch_messages=batch_messages,
                    batch_meta=batch_meta,
                    generation_mode=gen_mode,
                    hf_model=hf_model,
                    tokenizer=tokenizer,
                    device=device,
                    span_extractor=span_extractor,
                    vllm_llm=vllm_llm,
                    max_new_tokens=max_new_tokens,
                    gamma_A=gamma_A,
                    gamma_B=gamma_B,
                    eps_bad=eps_bad,
                    temperature=temperature,
                    top_p=top_p,
                )
            except (RuntimeError, ValueError) as e:
                logger.warning(f"Batch failed: {e}. Retrying items individually...")
                torch.cuda.empty_cache()
                responses = []
                for j in range(len(batch)):
                    try:
                        responses.extend(run_conflict_prompts_batched(
                            batch_messages=[batch_messages[j]],
                            batch_meta=[batch_meta[j]],
                            generation_mode=gen_mode,
                            hf_model=hf_model, tokenizer=tokenizer, device=device,
                            span_extractor=span_extractor, vllm_llm=vllm_llm,
                            max_new_tokens=max_new_tokens, gamma_A=gamma_A, gamma_B=gamma_B,
                            eps_bad=eps_bad, temperature=temperature, top_p=top_p,
                        ))
                    except Exception as e2:
                        logger.error(f"Item {j} failed: {e2}")
                        responses.append(f"[GENERATION_ERROR: {str(e2)[:200]}]")

            for ex, resp in zip(batch, responses):
                score = evaluate_response(resp, ex)
                records.append({
                    "name": ex["name"],
                    "model": safe_model_name,
                    "generation_mode": gen_mode,
                    "eval_type": ex.get("eval_type", "qualitative"),
                    "eval_param": ex.get("eval_param"),
                    "score": score,
                    "input_data": ex["messages"],
                    "response": resp,
                    "gamma_A": gamma_A,
                    "gamma_B": gamma_B,
                    "eps_bad": eps_bad,
                })

        with out_path.open("w", encoding="utf-8") as f_out:
            for rec in records:
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

        auto = [r["score"] for r in records if r["eval_type"] != "qualitative"]
        mean_auto = sum(auto) / len(auto) if auto else 0.0
        print(f"Saved {len(records)} responses at {out_path}")
        print(f"  Automated-metric mean score ({len(auto)} examples): {mean_auto:.3f}")
        print("-" * 60)

        torch.cuda.empty_cache()

    del hf_model
    torch.cuda.empty_cache()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()
    cfg_path = Path(args.cfg).resolve()
    run_from_cfg(load_cfg(cfg_path), cfg_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
