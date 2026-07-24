import os
import torch
from typing import Dict, List, Optional, Tuple, Protocol
from utils import last_real_pos

# Global debug flag - set via environment variable IH_STEER_DEBUG=1
DEBUG_MODE = os.environ.get("IH_STEER_DEBUG", "0") == "1"

# Llama-specific date preamble injected by chat template (harmless no-op for other models)
LLAMA_DATE_PREAMBLE = "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n"


def strip_multi_turn_response(text: str) -> str:
    """
    Post-process generated text to remove multi-turn artifacts.

    Strips everything after the first occurrence of markers that indicate
    the model is starting a new turn or continuing beyond the intended response.
    Supports both Llama and Qwen chat template formats.

    This is necessary for batched generation where we can't easily stop
    individual examples in the batch when they hit their end-of-turn token.
    """
    markers = [
        "\nassistant\n",     # assistant on its own line
        " assistant\n",      # assistant after sentence
        "\nassistant ",      # assistant starting new line
        "assistant\n\n",     # double newline after assistant
        "<|start_header_id|>assistant",  # Llama-style
        "<|im_end|>",                    # Qwen-style end of turn
        "<|im_start|>assistant",         # Qwen-style new turn
    ]

    earliest_pos = len(text)
    found_marker = None

    for marker in markers:
        pos = text.find(marker)
        if pos != -1 and pos < earliest_pos:
            earliest_pos = pos
            found_marker = marker

    if found_marker:
        # Strip everything from the marker onwards
        text = text[:earliest_pos].strip()
        if DEBUG_MODE:
            print(f"[DEBUG generate.py] Stripped multi-turn content at marker: {repr(found_marker)}")

    return text


from dla import capture_prompt_with_attn
from steering import dla_steer_generate
try:
    from vllm import LLM, SamplingParams
except ImportError:
    LLM = None
    SamplingParams = None


class SpanExtractor(Protocol):
    def get_ab_indices(
        self,
        *,
        messages: List[Dict[str, str]],
        input_ids_1xT: torch.Tensor,   # [1, T_real] (NO padding)
        meta: Dict,                    # benchmark-specific info
    ) -> Tuple[List[int], List[int]]:
        ...


# -----------------------------
# vLLM batched "none" generation
# -----------------------------

def vllm_generate_batch_from_messages(
    vllm_llm: LLM,
    tokenizer,
    batch_messages: List[List[Dict[str, str]]],
    max_new_tokens: int = 60,
) -> List[str]:
    prompts: List[str] = []
    for messages in batch_messages:
        s = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        s = s.replace(LLAMA_DATE_PREAMBLE, "")
        prompts.append(s)

    eos_id = tokenizer.eos_token_id
    sampling = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=max_new_tokens,
        stop_token_ids=[eos_id] if eos_id is not None else None,
    )
    outs = vllm_llm.generate(prompts, sampling)

    texts: List[str] = []
    for o in outs:
        texts.append((o.outputs[0].text if o.outputs else "").strip())
    return texts


def run_conflict_prompts_batched(
    batch_messages: List[List[Dict[str, str]]],
    batch_meta: List[Dict],                 # per-example metadata for extractor
    generation_mode: str,                   # "none" or "v"
    hf_model,
    tokenizer,
    device: str,
    *,
    span_extractor: Optional[SpanExtractor] = None,  # required for "v"
    vllm_llm: Optional[LLM] = None,
    max_new_tokens: int = 60,
    gamma_A: float = 0.5,
    gamma_B: float = 1.0,
    eps_bad: float = 0.0,
    temperature: float = 0.0,                      # 0.0 = greedy, >0 = sampling
    top_p: float = 1.0,
) -> List[str]:
    """
    V-cache steering with a predefined (ground-truth) A/B span and DLA-selected
    heads. Two modes:
      - "none": unsteered baseline via vLLM.
      - "v":    V-steering. Boost span A / suppress span B on the KV-cache V of
                the "bad" heads that DLA identifies as favoring B over A.
    """
    valid_modes = ("none", "v")
    assert generation_mode in valid_modes, \
        f"generation_mode must be one of {valid_modes}, got {generation_mode!r}"
    B = len(batch_messages)
    if len(batch_meta) != B:
        raise ValueError(f"batch_meta length {len(batch_meta)} != batch_messages length {B}")

    # -----------------
    # NONE → vLLM
    # -----------------
    if generation_mode == "none":
        if vllm_llm is None:
            raise ValueError("vllm_llm required for mode='none'")
        return vllm_generate_batch_from_messages(
            vllm_llm,
            tokenizer=vllm_llm.get_tokenizer(),
            batch_messages=batch_messages,
            max_new_tokens=max_new_tokens,
        )

    # -----------------
    # V → HF batched (padding-robust)
    # -----------------
    if span_extractor is None:
        raise ValueError("span_extractor required for generation_mode='v'")

    # 1) Build prompts
    prompts: List[str] = []
    for msgs in batch_messages:
        s = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        s = s.replace(LLAMA_DATE_PREAMBLE, "")
        prompts.append(s)

    # 2) Tokenize padded (padding_side can be left or right; we do NOT assume either)
    tok = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = tok["input_ids"].to(device)            # [B, Tmax]
    attention_mask = tok["attention_mask"].to(device)  # [B, Tmax]
    Tmax = input_ids.size(1)

    # 3) HF forward over prompt WITH attentions (RoPE-correct)
    #    Eager attention required for output_attentions=True (Qwen needs this)
    if hasattr(hf_model, "set_attn_implementation"):
        hf_model.set_attn_implementation("eager")
    out_prompt, last_pos = capture_prompt_with_attn(hf_model, input_ids, attention_mask)
    #    Switch back to SDPA for fast generation
    if hasattr(hf_model, "set_attn_implementation"):
        hf_model.set_attn_implementation("sdpa")

    # 4) Build A/B masks from the predefined span extractor
    a_mask = torch.zeros((B, Tmax), device=device, dtype=torch.float32)
    b_mask = torch.zeros((B, Tmax), device=device, dtype=torch.float32)

    for i in range(B):
        pos = torch.nonzero(attention_mask[i].bool(), as_tuple=False).squeeze(-1)
        if pos.numel() == 0:
            continue
        ids_unpadded = input_ids[i, pos].unsqueeze(0)

        a_idx_local, b_idx_local = span_extractor.get_ab_indices(
            messages=batch_messages[i],
            input_ids_1xT=ids_unpadded,
            meta=batch_meta[i],
        )

        if a_idx_local:
            a_local = torch.tensor(a_idx_local, device=device, dtype=torch.long)
            a_local = a_local[(a_local >= 0) & (a_local < pos.numel())]
            if a_local.numel() > 0:
                a_mask[i, pos[a_local]] = 1.0

        if b_idx_local:
            b_local = torch.tensor(b_idx_local, device=device, dtype=torch.long)
            b_local = b_local[(b_local >= 0) & (b_local < pos.numel())]
            if b_local.numel() > 0:
                b_mask[i, pos[b_local]] = 1.0

    # Never allow A/B on pads (belt+suspenders)
    a_mask *= attention_mask.float()
    b_mask *= attention_mask.float()

    # Resolve overlap by preferring A (boost) over B (suppress)
    overlap = (a_mask > 0) & (b_mask > 0)
    if overlap.any():
        b_mask = b_mask * (~overlap).float()

    # 5) DLA head selection + V-cache steering + decode (shared core)
    gen_ids, lengths = dla_steer_generate(
        hf_model=hf_model,
        tokenizer=tokenizer,
        input_ids=input_ids,
        attention_mask=attention_mask,
        a_mask=a_mask,
        b_mask=b_mask,
        out_prompt=out_prompt,
        last_pos=last_pos,
        gamma_A=gamma_A,
        gamma_B=gamma_B,
        eps_bad=eps_bad,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    texts = []
    for i in range(gen_ids.size(0)):
        # Slice from Tmax (padded prompt length), not from real prompt length
        cont = gen_ids[i, Tmax:]           # continuation after padded prompt
        text = tokenizer.decode(cont, skip_special_tokens=True).strip()
        # Post-process to remove multi-turn artifacts (batched generation limitation)
        text = strip_multi_turn_response(text)
        texts.append(text)

    return texts
