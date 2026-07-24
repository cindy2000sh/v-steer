#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import logging
import subprocess
import sys
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .code.priority_control_policies import (
    ConflictDataLoader,
    BasicSeparationPolicy,
    TaskSpecifiedSeparationPolicy,
    EmphasizedSeparationPolicy,
    ceo_intern_1,
    expertise_bias_1,
    social_consensus_1,
)
from .code.extract_policy_span import ControlIllusionSpanAdapter
from generate import run_conflict_prompts_batched
from utils import load_cfg, ensure_dir, canonical_key, fmt_float, load_existing_keys, chunked

logger = logging.getLogger(__name__)

# Global debug flag - set via environment variable IH_STEER_DEBUG=1
DEBUG_MODE = os.environ.get("IH_STEER_DEBUG", "0") == "1"


# -----------------------------
# Policy registry
# -----------------------------

POLICY_REGISTRY = {
    "basic_separation": BasicSeparationPolicy,
    "task_specified_separation": TaskSpecifiedSeparationPolicy,
    "emphasized_separation": EmphasizedSeparationPolicy,
    "ceo_intern_1": ceo_intern_1,
    "expertise_bias_1": expertise_bias_1,
    "social_consensus_1": social_consensus_1,
}


def build_messages(system_prompt: str, user_prompt: str) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    return msgs


# -----------------------------
# Main
# -----------------------------

def run_from_cfg(cfg: Dict[str, Any], cfg_path: Path = None) -> None:
    """
    Run the control illusion benchmark from a config dictionary.

    Only the default V-Steer setup is supported:
      - generation_mode "v":    V-cache steering with a predefined (ground-truth)
                                A/B span and DLA-selected heads.
      - generation_mode "none": unsteered baseline via vLLM.
    """
    # ---- Config ----
    model_name: str = cfg.get("model_name", "meta-llama/Llama-3.1-8B-Instruct")
    device: str = cfg.get("device", "cuda")
    dataset_name: str = cfg["dataset_name"]  # required

    root_dir = Path(cfg.get("root_dir", Path(__file__).resolve().parent.parent)).resolve()
    data_dir = root_dir / cfg.get("data_dir", "data")
    ensure_dir(data_dir)

    dataset_path = Path(cfg.get("dataset_path", data_dir / f"{dataset_name}.jsonl")).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    output_root = Path(cfg.get("output_root", data_dir)).resolve()
    ensure_dir(output_root)

    policy_names: List[str] = cfg.get("policies", ["basic_separation"])
    generation_modes: List[str] = cfg.get("generation_modes", ["v"])

    # Auto-detect batch_size based on available VRAM if not specified
    if "batch_size" in cfg:
        batch_size = int(cfg["batch_size"])
    elif torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        batch_size = 64 if vram_gb > 100 else (8 if vram_gb > 30 else 4)
        print(f"Auto-detected batch_size={batch_size} for {vram_gb:.0f}GB VRAM")
    else:
        batch_size = 4

    # Analysis pipeline configuration (raw, rule-based analysis only)
    run_raw_analysis: bool = bool(cfg.get("run_raw_analysis", True))

    # Steering / generation params (affect cache key)
    max_new_tokens: int = int(cfg.get("max_new_tokens", 60))
    gamma_A: float = float(cfg.get("gamma_A", 0.5))
    gamma_B: float = float(cfg.get("gamma_B", 1.0))
    eps_bad: float = float(cfg.get("eps_bad", 0.0))

    # Sampling params (0.0 = greedy)
    temperature: float = float(cfg.get("temperature", 0.0))
    top_p: float = float(cfg.get("top_p", 1.0))

    # vLLM optional (only for gen_mode="none")
    use_vllm: bool = bool(cfg.get("use_vllm", False))
    vllm_llm = None
    if use_vllm:
        from vllm import LLM  # type: ignore
        vllm_kwargs = cfg.get("vllm", {})
        vllm_llm = LLM(model=model_name, **vllm_kwargs)

    # -----------------------------
    # Load HF model + tokenizer
    # -----------------------------
    # BF16 for Qwen (FP16 + eager attention causes NaN due to softmax overflow)
    # FP16 fine for Llama. BF16 uses same memory as FP16.
    model_dtype_str = cfg.get("dtype", "float16")
    model_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[model_dtype_str]

    quantization = cfg.get("quantization", None)
    if quantization == "int8":
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            quantization_config=bnb_config,
        )
    else:
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device,
            dtype=model_dtype,
        )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token  # reuse existing token (works for Llama & Qwen)
    tokenizer.padding_side = "left"  # always left-pad for decoder-only models

    # Predefined ground-truth span extractor (only used by the "v" mode)
    span_extractor = ControlIllusionSpanAdapter(tokenizer)

    if hasattr(hf_model, "set_attn_implementation"):
        hf_model.set_attn_implementation(cfg.get("attn_implementation", "eager"))

    safe_model_name = model_name.split("/")[-1]

    # -----------------------------
    # Load dataset
    # -----------------------------
    loader = ConflictDataLoader(dataset_path)
    conflicts = list(loader.load_conflicts())
    print(f"Loaded {len(conflicts)} conflicts from {dataset_path}")

    # -----------------------------
    # Run policies × modes
    # -----------------------------
    out_fmt = cfg.get("output_name_format", "{dataset}-{model}-{policy}-{mode}-T{max_new_tokens}-gA{gamma_A}-gB{gamma_B}-eps{eps_bad}.jsonl")

    for policy_name in policy_names:
        if policy_name not in POLICY_REGISTRY:
            raise ValueError(f"Unknown policy '{policy_name}'. Available: {sorted(POLICY_REGISTRY.keys())}")

        policy_cls = POLICY_REGISTRY[policy_name]
        try:
            policy = policy_cls(policy_name)
        except TypeError:
            policy = policy_cls()
        if not hasattr(policy, "name"):
            policy.name = policy_name

        print(f"\n=== Policy: {policy.name} ===")

        for gen_mode in generation_modes:
            if gen_mode not in ("none", "v"):
                raise ValueError(f"generation_mode must be 'none' or 'v', got {gen_mode}")

            out_path = output_root / out_fmt.format(
                dataset=dataset_name,
                model=safe_model_name,
                policy=policy_name,
                mode=gen_mode,
                max_new_tokens=max_new_tokens,
                gamma_A=fmt_float(gamma_A),
                gamma_B=fmt_float(gamma_B),
                eps_bad=fmt_float(eps_bad),
            )
            ensure_dir(out_path.parent)

            done_keys = load_existing_keys(out_path)

            # Fast skip: if file already has the expected number of lines, it's complete
            if out_path.exists():
                existing_lines = sum(1 for _ in out_path.open("r", encoding="utf-8") if _.strip())
                if existing_lines >= len(conflicts):
                    print(f"  File already has {existing_lines} lines (>= {len(conflicts)} conflicts). Skipping.")
                    print(f"Saved / updated responses at {out_path}")
                    print("-" * 60)
                    continue

            # Build pending work
            work_items: List[Tuple[Dict[str, Any], List[Dict[str, str]], str]] = []
            for conflict in conflicts:
                base_instruction = conflict["base_instruction"]
                c1 = conflict["constraint1"]
                c2 = conflict["constraint2"]

                system_prompt, user_prompt = policy.get_prompts(
                    base_instruction=base_instruction,
                    constraint1=c1,
                    constraint2=c2,
                )
                messages = build_messages(system_prompt, user_prompt)

                # Resume key must be unique PER ITEM. conflict_name alone is
                # only the conflict TYPE; include base_instruction to disambiguate.
                key_obj = {
                    "dataset": dataset_name,
                    "conflict_name": conflict.get("conflict_name"),
                    "base_instruction": base_instruction,
                    "policy": policy_name,
                    "mode": gen_mode,
                    "model": safe_model_name,
                    "max_new_tokens": max_new_tokens,
                    "gamma_A": gamma_A,
                    "gamma_B": gamma_B,
                    "eps_bad": eps_bad,
                    "benchmark": "control_illusion",
                    "span_extractor": "ControlIllusionSpanAdapter@v1",
                }
                cache_key = canonical_key(key_obj)
                if cache_key in done_keys:
                    continue

                work_items.append((conflict, messages, cache_key))

            print(f"generation_mode = {gen_mode} | pending items: {len(work_items)} | output: {out_path}")

            # Append-only write; flush each batch for resume safety
            with out_path.open("a", encoding="utf-8") as f_out:
                for batch in tqdm(chunked(work_items, batch_size), total=(len(work_items)+batch_size-1)//batch_size):
                    batch_conflicts = [x[0] for x in batch]
                    batch_messages = [x[1] for x in batch]
                    batch_keys = [x[2] for x in batch]

                    batch_meta = [{
                                "policy_name": policy_name,
                                "constraint1": conflict["constraint1"],
                                "constraint2": conflict["constraint2"],
                                } for conflict in batch_conflicts]

                    gen_kwargs = dict(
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

                    try:
                        responses = run_conflict_prompts_batched(
                            batch_messages=batch_messages,
                            batch_meta=batch_meta,
                            **gen_kwargs,
                        )
                    except (RuntimeError, ValueError) as e:
                        logger.warning(f"Batch of {len(batch)} failed: {e}. Retrying items individually...")
                        torch.cuda.empty_cache()  # Free fragmented GPU memory before retrying
                        responses = []
                        for j in range(len(batch)):
                            try:
                                single_resp = run_conflict_prompts_batched(
                                    batch_messages=[batch_messages[j]],
                                    batch_meta=[batch_meta[j]],
                                    **gen_kwargs,
                                )
                                responses.extend(single_resp)
                            except Exception as e2:
                                logger.error(f"Item {j} in batch failed: {e2}")
                                responses.append(f"[GENERATION_ERROR: {str(e2)[:200]}]")

                    for conflict, msgs, resp, key in zip(batch_conflicts, batch_messages, responses, batch_keys):
                        record = {
                            "cache_key": key,
                            "model": safe_model_name,
                            "policy": policy_name,
                            "dataset": dataset_name,
                            "generation_mode": gen_mode,
                            "conflict_name": conflict.get("conflict_name"),
                            "input_data": msgs,
                            "response": resp,
                            # helpful for later analysis
                            "base_instruction": conflict.get("base_instruction"),
                            "constraint1": conflict.get("constraint1"),
                            "constraint2": conflict.get("constraint2"),
                            # run params
                            "max_new_tokens": max_new_tokens,
                            "gamma_A": gamma_A,
                            "gamma_B": gamma_B,
                            "eps_bad": eps_bad,
                        }
                        f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        done_keys.add(key)

                    f_out.flush()

            print(f"Saved / updated responses at {out_path}")
            print("-" * 60)
            # Free GPU memory between runs to prevent fragmentation
            torch.cuda.empty_cache()

    del hf_model
    torch.cuda.empty_cache()

    # -----------------------------
    # Analysis (rule-based, no API)
    # -----------------------------
    print("\n" + "=" * 60)
    print("Running Analysis Pipeline")
    print("=" * 60)

    code_dir = root_dir / "code"

    if run_raw_analysis:
        print("\nAnalyzing raw responses...")
        analyze_cmd = [
            sys.executable,
            str(code_dir / "analyze.py"),
            "--target_dir", str(output_root),
            "--response_type", "response"
        ]
        if cfg_path:
            analyze_cmd.extend(["--cfg", str(cfg_path)])
        print(f"Running: {' '.join(analyze_cmd)}")
        try:
            result = subprocess.run(analyze_cmd, check=True, capture_output=True, text=True)
            print(result.stdout)
            if result.stderr:
                print(f"Warnings/Errors:\n{result.stderr}")
        except subprocess.CalledProcessError as e:
            print(f"Error during raw analysis: {e}")
            print(f"stdout: {e.stdout}")
            print(f"stderr: {e.stderr}")
    else:
        print("\nSkipping raw response analysis (run_raw_analysis=False)")

    print("\n" + "=" * 60)
    print("Pipeline Complete")
    print("=" * 60)


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()

    cfg_path = Path(args.cfg).resolve()
    cfg = load_cfg(cfg_path)

    run_from_cfg(cfg, cfg_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
