from typing import Dict, Tuple, Optional
import os
import torch
from utils import last_real_pos
from dla import extract_v_from_cache, span_dla_from_hf_attn, select_bad_kv_heads

# Global debug flag - set via environment variable IH_STEER_DEBUG=1
DEBUG_MODE = os.environ.get("IH_STEER_DEBUG", "0") == "1"

def get_stop_token_ids(tokenizer) -> list:
    """
    Get all stop token IDs for chat templates (Llama and Qwen).
    Includes end-of-turn and start-of-next-turn markers for both families.
    """
    stop_ids = []

    # Check all known stop tokens across model families
    stop_token_strs = [
        "<|eot_id|>",           # Llama: end of turn
        "<|start_header_id|>",  # Llama: start of next turn
        "<|im_end|>",           # Qwen: end of turn
        "<|im_start|>",         # Qwen: start of next turn
    ]
    for token_str in stop_token_strs:
        try:
            tid = tokenizer.convert_tokens_to_ids(token_str)
            if tid is not None and tid != tokenizer.unk_token_id:
                stop_ids.append(int(tid))
        except Exception:
            pass

    # Always include eos as fallback
    if tokenizer.eos_token_id is not None:
        stop_ids.append(tokenizer.eos_token_id)

    return list(set(stop_ids))  # deduplicate


def _sample_token(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Sample next token from logits. Greedy if temperature=0, else nucleus sampling."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    from transformers import TopPLogitsWarper
    logits = logits.float() / temperature  # float32 for numerical stability
    # Guard against NaN/Inf from steered KV cache on pad positions
    logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=-1e9)
    if top_p < 1.0:
        warper = TopPLogitsWarper(top_p=top_p)
        logits = warper(None, logits)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def steer_past_kv_V(
    kv_cache,
    a_mask: torch.Tensor,  # [B,Tmax] (global padded coordinates)
    b_mask: torch.Tensor,  # [B,Tmax]
    attention_mask: torch.Tensor,  # [B,Tmax] (1 real, 0 pad)
    kv_bad_mask_by_layer: Dict[int, torch.Tensor],  # L → [B,H_kv] (bool)
    gamma_A: float,
    gamma_B: float,
):
    """
    Padding-robust in-place V steering on the PROMPT cache only.

    - a_mask/b_mask are assumed to be aligned to the SAME padded prompt length Tmax.
    - attention_mask zeroes out any accidental pad positions (belt+suspenders).
    - kv_bad_mask_by_layer is per-example, per-layer KV-head mask.

    This edits V in-place and returns a cache of the same type.
    """
    # ---- normalize cache to legacy list[(k,v), ...] ----
    if hasattr(kv_cache, "to_legacy_cache"):
        legacy = kv_cache.to_legacy_cache()
        cache_cls = type(kv_cache)
        is_cache_obj = True
    else:
        legacy = kv_cache
        cache_cls = None
        is_cache_obj = False

    # ---- sanitize masks (no pads, no overlap preference to A) ----
    att = attention_mask.to(dtype=torch.float32, device=a_mask.device)
    a = (a_mask.to(dtype=torch.float32) * att)
    b = (b_mask.to(dtype=torch.float32) * att)

    # Optional: prefer A if overlap
    overlap = (a > 0) & (b > 0)
    if overlap.any():
        b = b * (~overlap).to(b.dtype)

    new_legacy = []

    steered_layers = 0
    total_layers = len(legacy)
    
    for L, (k, v) in enumerate(legacy):
        # v: [B, H_kv, T_cache, D]
        bad = kv_bad_mask_by_layer.get(L, None)
        if bad is not None and bad.any():
            B, H, T_cache, D = v.shape

            # Slice masks to cache length (some implementations may store exactly prompt length)
            a_f = a[:, :T_cache].unsqueeze(1).unsqueeze(-1)  # [B,1,T,1]
            b_f = b[:, :T_cache].unsqueeze(1).unsqueeze(-1)  # [B,1,T,1]

            # bad: [B,H] -> [B,H,1,1]
            bad_f = bad.to(device=v.device, dtype=torch.float32).unsqueeze(-1).unsqueeze(-1)

            mult = torch.ones((B, H, T_cache, 1), device=v.device, dtype=torch.float32)
            if gamma_A != 0.0:
                mult = mult * (1.0 + gamma_A * bad_f * a_f)
            if gamma_B != 0.0:
                mult = mult * (1.0 - gamma_B * bad_f * b_f)

            if DEBUG_MODE and L < 3:  # Debug first 3 layers
                print(f"[DEBUG steering.py] Layer {L}: Applying steering with gamma_A={gamma_A}, gamma_B={gamma_B}")
                print(f"[DEBUG steering.py]   bad heads: {bad.sum().item()}/{bad.numel()}, a_mask positions: {a_f.sum().item()}, b_mask positions: {b_f.sum().item()}")
                print(f"[DEBUG steering.py]   mult range: [{mult.min().item():.4f}, {mult.max().item():.4f}]")
                v_orig_norm = v.norm().item()
            
            v.mul_(mult.to(dtype=v.dtype))
            
            if DEBUG_MODE and L < 3:
                v_new_norm = v.norm().item()
                print(f"[DEBUG steering.py]   V norm before: {v_orig_norm:.4f}, after: {v_new_norm:.4f}, ratio: {v_new_norm/v_orig_norm:.4f}")
            
            steered_layers += 1

        new_legacy.append((k, v))
    
    if DEBUG_MODE:
        print(f"[DEBUG steering.py] Steered {steered_layers}/{total_layers} layers")

    # ---- wrap back to original cache type ----
    if is_cache_obj:
        if hasattr(cache_cls, "from_legacy_cache"):
            return cache_cls.from_legacy_cache(new_legacy)
        # fallback for older transformers cache classes
        from transformers.cache_utils import DynamicCache
        return DynamicCache.from_legacy_cache(new_legacy)

    return tuple(new_legacy)


def generate_hf_with_v_steering(
    hf_model,
    input_ids: torch.Tensor,          # [B,Tmax] padded
    attention_mask: torch.Tensor,     # [B,Tmax]
    kv_cache_steered,                # steered cache for the prompt
    last_pos: torch.Tensor,          # [B] last real position in prompt
    tokenizer,
    max_new_tokens: int = 200,
    temperature: float = 0.0,        # 0.0 = greedy, >0 = sampling
    top_p: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates exactly ONE assistant message (one turn), stopping at <|eot_id|> if present,
    otherwise stopping at eos_token_id or after max_new_tokens.
    
    The first token is generated using the steered cache by doing one forward pass
    with the last prompt token.

    Returns:
      gen_ids: [B, Tmax + <=max_new_tokens]
      lengths: [B] real prompt lengths (for reference, not used in current decoding)
    """
    device = input_ids.device
    B, Tmax = input_ids.shape

    lengths = attention_mask.sum(dim=1).long()  # keep if you want to return it

    # Get all stop tokens for end-of-turn detection
    stop_ids = get_stop_token_ids(tokenizer)

    # 1) Generate first token with steered cache
    # Truncate cache: remove last position so re-feeding last_token
    # re-computes it at position T-1 with steered V from 0..T-2.
    if hasattr(kv_cache_steered, 'crop'):
        kv_cache_steered.crop(Tmax - 1)
    else:
        kv_cache_steered = tuple(
            (k[:, :, :-1, :], v[:, :, :-1, :]) for k, v in kv_cache_steered
        )

    if DEBUG_MODE:
        print(f"[DEBUG steering.py generate] Computing first token with steered cache (truncated to T-1)")

    with torch.no_grad():
        # Get the last real token for each example
        last_token_ids = input_ids[torch.arange(B, device=device), last_pos].unsqueeze(1)  # [B, 1]
        
        # Forward with steered cache
        out = hf_model(
            last_token_ids,
            use_cache=True,
            past_key_values=kv_cache_steered,
            attention_mask=attention_mask,
            return_dict=True,
        )
        
        logits = out.logits[:, -1, :]      # [B, V]
        next_id = _sample_token(logits, temperature, top_p)
        cur_kv = out.past_key_values

    if DEBUG_MODE:
        print(f"[DEBUG steering.py generate] First token IDs with steering: {next_id.tolist()}")

    generated = torch.cat([input_ids, next_id.unsqueeze(-1)], dim=-1)          # [B,Tmax+1]
    cur_attn = torch.cat([attention_mask, torch.ones((B, 1), device=device, dtype=attention_mask.dtype)], dim=1)

    # Track which examples in batch have finished (hit a stop token)
    stop_tensor = torch.tensor(stop_ids, device=device, dtype=next_id.dtype)   # [S]
    finished = (next_id[:, None] == stop_tensor[None, :]).any(dim=1)           # [B] bool

    # 2) Continue decoding token-by-token until ALL examples finish or max_new_tokens
    cur_input = next_id.unsqueeze(-1)  # [B,1]

    hf_model.eval()
    with torch.no_grad():
        for step_idx in range(max_new_tokens - 1):  # already generated 1 token
            # If all examples finished, stop
            if finished.all():
                if DEBUG_MODE:
                    print(f"[DEBUG steering.py generate] All examples finished at step {step_idx + 1}")
                break

            out = hf_model(
                cur_input,
                use_cache=True,
                past_key_values=cur_kv,
                attention_mask=cur_attn,
                return_dict=True,
            )
            cur_kv = out.past_key_values
            logits = out.logits[:, -1, :]      # [B,V]
            next_id = _sample_token(logits, temperature, top_p)

            # Update finished status: check if any example hit a stop token
            hit_stop = (next_id[:, None] == stop_tensor[None, :]).any(dim=1)  # [B]
            finished = finished | hit_stop

            # Replace finished examples' tokens with eos so they don't produce
            # garbage text (the loop must continue for unfinished examples)
            eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
            next_id = torch.where(finished, torch.full_like(next_id, eos_id), next_id)

            generated = torch.cat([generated, next_id.unsqueeze(-1)], dim=-1)

            cur_input = next_id.unsqueeze(-1)
            cur_attn = torch.cat(
                [cur_attn, torch.ones((B, 1), device=device, dtype=cur_attn.dtype)],
                dim=1,
            )

    return generated, lengths


def dla_steer_generate(
    *,
    hf_model,
    tokenizer,
    input_ids: torch.Tensor,        # [B, T]
    attention_mask: torch.Tensor,   # [B, T]
    a_mask: torch.Tensor,           # [B, T] boost span
    b_mask: torch.Tensor,           # [B, T] suppress span
    out_prompt,                     # output of dla.capture_prompt_with_attn (.logits/.attentions/.past_key_values)
    last_pos: torch.Tensor,         # [B]
    gamma_A: float,
    gamma_B: float,
    eps_bad: float = 0.0,
    max_new_tokens: int = 200,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Shared V-Steer core. Given a prompt forward pass (with attentions) and the
    A/B token masks, run DLA head selection, steer the KV-cache V of the bad
    heads, and decode the continuation.

    Callers own prompt construction, span extraction, and any decode
    post-processing; this owns only the DLA -> steer -> generate middle that is
    identical across benchmarks. Returns (gen_ids [B, T+<=max_new_tokens], lengths).
    """
    device = input_ids.device
    B, T = input_ids.shape
    n_kv = getattr(hf_model.config, "num_key_value_heads", hf_model.config.num_attention_heads)
    n_layers = hf_model.config.num_hidden_layers

    if gamma_A == 0.0 and gamma_B == 0.0:
        # No-op steering: skip DLA entirely (fast unsteered baseline).
        kv_bad_mask_by_layer = {
            L: torch.zeros((B, n_kv), device=device, dtype=torch.bool)
            for L in range(n_layers)
        }
    else:
        last_logits = out_prompt.logits[torch.arange(B, device=device), last_pos]  # [B,V]
        pred_ids = last_logits.argmax(dim=-1)
        r_dirs = hf_model.lm_head.weight[pred_ids]                                 # [B,d_model]
        all_v = extract_v_from_cache(out_prompt, hf_model.config, seq_len=T)
        _, per_kv_head = span_dla_from_hf_attn(
            all_v=all_v,
            attentions=out_prompt.attentions,
            last_pos=last_pos,
            r_dir=r_dirs,
            a_mask=a_mask,
            b_mask=b_mask,
            attention_mask=attention_mask,
            hf_lm=hf_model,
            config=hf_model.config,
        )
        kv_bad_mask_by_layer = select_bad_kv_heads(per_kv_head, config=hf_model.config, eps=eps_bad)
        del all_v

        if DEBUG_MODE:
            print(f"[DEBUG steering.py] dla_steer_generate: gamma_A={gamma_A}, gamma_B={gamma_B}, eps_bad={eps_bad}")
            print(f"[DEBUG steering.py]   a_mask sum={a_mask.sum().item()}, b_mask sum={b_mask.sum().item()}")

    kv_cache_steered = steer_past_kv_V(
        kv_cache=out_prompt.past_key_values,
        a_mask=a_mask,
        b_mask=b_mask,
        attention_mask=attention_mask,
        kv_bad_mask_by_layer=kv_bad_mask_by_layer,
        gamma_A=gamma_A,
        gamma_B=gamma_B,
    )
    torch.cuda.empty_cache()

    return generate_hf_with_v_steering(
        hf_model=hf_model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        kv_cache_steered=kv_cache_steered,
        max_new_tokens=max_new_tokens,
        tokenizer=tokenizer,
        last_pos=last_pos,
        temperature=temperature,
        top_p=top_p,
    )