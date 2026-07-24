import os
import torch
from typing import Dict, Tuple

# Global debug flag - set via environment variable IH_STEER_DEBUG=1
DEBUG_MODE = os.environ.get("IH_STEER_DEBUG", "0") == "1"


def get_legacy_cache(past_key_values):
    if hasattr(past_key_values, "to_legacy_cache"):
        return past_key_values.to_legacy_cache()
    return past_key_values


def extract_v_from_cache(outputs, config, seq_len: int):
    """
    From HF prompt forward with use_cache=True, return:
      all_v[L]: [B, H_kv, T, d_head]
    """
    n_layers = config.num_hidden_layers
    legacy_cache = get_legacy_cache(outputs.past_key_values)

    all_v = {}
    for L in range(n_layers):
        _k_L, v_L = legacy_cache[L]  # v_L: [B, H_kv, T, d_head]
        all_v[L] = v_L[:, :, :seq_len, :].contiguous()
    return all_v


def get_head_to_kv_map(config, device: torch.device):
    n_q = config.num_attention_heads
    n_kv = getattr(config, "num_key_value_heads", n_q)
    assert n_q % n_kv == 0
    group_size = n_q // n_kv
    head_to_kv = (torch.arange(n_q, device=device) // group_size).long()
    return head_to_kv, n_q, n_kv, group_size


def compute_last_pos(attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Robust for left/right/mixed padding.
    last_pos[b] = last index t with attention_mask[b,t]==1
    """
    B, T = attention_mask.shape
    device = attention_mask.device
    idxs = torch.arange(T, device=device).view(1, T)
    masked = idxs.masked_fill(attention_mask == 0, -1)
    last_pos = masked.max(dim=1).values.clamp(min=0, max=T - 1)
    return last_pos


def capture_prompt_with_attn(
    hf_model,
    input_ids: torch.Tensor,          # [B,Tmax]
    attention_mask: torch.Tensor,     # [B,Tmax]
):
    """
    Single HF forward over the prompt with:
      - use_cache=True
      - output_attentions=True

    Returns:
      out_prompt: outputs with .past_key_values and .attentions
      last_pos: [B]
    """
    hf_model.eval()
    with torch.no_grad():
        out_prompt = hf_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            output_attentions=True,
            return_dict=True,
        )
    last_pos = compute_last_pos(attention_mask)
    return out_prompt, last_pos


def _get_o_proj_weight(hf_lm, L, device):
    """
    Get o_proj weight matrix [out_features, in_features] for layer L.
    Handles INT8/INT4 quantized models (bitsandbytes) by extracting
    the dequantized weight via a forward pass on the identity matrix.
    """
    o_proj = hf_lm.model.layers[L].self_attn.o_proj
    try:
        import bitsandbytes as bnb
        if isinstance(o_proj, (bnb.nn.Linear8bitLt, bnb.nn.Linear4bit)):
            d = o_proj.in_features
            with torch.no_grad():
                identity = torch.eye(d, device=device, dtype=torch.float16)
                # o_proj(I) = I @ W.T = W.T  =>  W = result.T
                W_T = o_proj(identity)
                return W_T.T.contiguous()
    except ImportError:
        pass
    return o_proj.weight.to(device)


def span_dla_from_hf_attn(
    *,
    all_v: Dict[int, torch.Tensor],          # [B,H_kv,T,d]
    attentions: Tuple[torch.Tensor, ...],    # tuple[L] each [B,H_q,T,T]
    last_pos: torch.Tensor,                  # [B]
    r_dir: torch.Tensor,                     # [B,d_model] or [d_model]
    a_mask: torch.Tensor,                    # [B,T]
    b_mask: torch.Tensor,                    # [B,T]
    attention_mask: torch.Tensor,            # [B,T]
    hf_lm,
    config,
) -> Tuple[Dict[int, Dict[str, float]], Dict[int, Dict[str, torch.Tensor]]]:
    """
    DLA using HF-provided attention (RoPE-correct).
    We only need V (from cache) + attention + W_O.

    Returns:
      per_layer[L]: {"A","B","share_A","share_B"} aggregated across batch
      per_head[L]:
          {
            "q_A":  [B,H_q]   (query-head A contribution)
            "q_B":  [B,H_q]   (query-head B contribution)
            "kv_A": [B,H_kv]  (kv-head A contribution; sum over q-heads in group)
            "kv_B": [B,H_kv]
          }

    NOTE: We return q_A/q_B so downstream can implement "union over bad query heads"
          (to match older behavior).
    """
    device = attention_mask.device
    head_to_kv, n_q, n_kv, _ = get_head_to_kv_map(config, device=device)
    d_model = config.hidden_size
    d_head = d_model // n_q

    # normalize r_dir to [B,d_model]
    if r_dir.dim() == 1:
        B = attention_mask.size(0)
        r_dir = r_dir.unsqueeze(0).expand(B, -1)
    r_dir = r_dir.to(device)

    # masks (never allow pad positions)
    key_mask_f = attention_mask.to(device=device, dtype=torch.float32)  # [B,T]
    a = (a_mask.to(device=device, dtype=torch.float32) * key_mask_f)
    b = (b_mask.to(device=device, dtype=torch.float32) * key_mask_f)

    per_layer: Dict[int, Dict[str, float]] = {}
    per_head: Dict[int, Dict[str, torch.Tensor]] = {}

    B = attention_mask.size(0)
    T = attention_mask.size(1)

    for L in range(config.num_hidden_layers):
        V = all_v[L].to(device)             # [B,H_kv,T,d]
        attn_L = attentions[L].to(device)   # [B,H_q,T,T]

        # attn at each example's last real query position -> [B,H_q,T_keys]
        gather_idx = last_pos.view(B, 1, 1, 1).expand(B, n_q, 1, T)
        attn_q = attn_L.gather(dim=2, index=gather_idx).squeeze(2)  # [B,H_q,T]

        # (optional but safe) zero out pad keys and renorm
        attn_q = attn_q * key_mask_f.unsqueeze(1)
        attn_q = attn_q / attn_q.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        # head_dir: [B,d_model] @ W_O -> [B,d_model] -> [B,H_q,d]
        W_O = _get_o_proj_weight(hf_lm, L, device)
        head_dir = (r_dir @ W_O).view(B, n_q, d_head)  # [B,H_q,d]

        # broadcast V to query-head space via head_to_kv
        Vq = V[:, head_to_kv, :, :]  # [B,H_q,T,d]

        # s = <Vq, head_dir>
        s = torch.einsum("bhkd,bhd->bhk", Vq, head_dir)  # [B,H_q,T]
        ck = attn_q * s                                  # [B,H_q,T]

        # --- query-head contributions ---
        q_A = (ck * a.unsqueeze(1)).sum(dim=-1)  # [B,H_q]
        q_B = (ck * b.unsqueeze(1)).sum(dim=-1)  # [B,H_q]

        # --- kv-head contributions (sum over query heads in group) ---
        kv_ck = torch.zeros((B, n_kv, T), device=device, dtype=ck.dtype)
        index = head_to_kv.view(1, n_q, 1).expand(B, n_q, T)
        kv_ck.scatter_add_(dim=1, index=index, src=ck)    # [B,H_kv,T]

        kv_A = (kv_ck * a.unsqueeze(1)).sum(dim=-1)  # [B,H_kv]
        kv_B = (kv_ck * b.unsqueeze(1)).sum(dim=-1)  # [B,H_kv]

        per_head[L] = {"q_A": q_A, "q_B": q_B, "kv_A": kv_A, "kv_B": kv_B}

        A_total = float(kv_A.sum().item())
        B_total = float(kv_B.sum().item())
        denom = A_total + B_total
        per_layer[L] = {
            "A": A_total,
            "B": B_total,
            "share_A": (A_total / denom) if abs(denom) > 1e-12 else None,
            "share_B": (B_total / denom) if abs(denom) > 1e-12 else None,
        }

    return per_layer, per_head


def select_bad_kv_heads(per_head: Dict[int, Dict[str, torch.Tensor]], config, eps: float = 0.0):
    """
    **OLD-BEHAVIOR MATCH (union):**
      1) bad query head if q_B > q_A + eps
      2) bad kv head if ANY bad query head maps to that kv head (union within GQA group)

    Returns:
      kv_bad_mask_by_layer[L]: [B, H_kv] bool
    """
    # We need head_to_kv to union query-head badness into kv-head mask
    # Device: infer from tensors (layer 0)
    some_L = next(iter(per_head.keys()))
    device = per_head[some_L]["q_A"].device
    head_to_kv, n_q, n_kv, _ = get_head_to_kv_map(config, device=device)

    out: Dict[int, torch.Tensor] = {}

    total_bad_kv = 0
    total_kv = 0

    for L, stats in per_head.items():
        q_A = stats["q_A"]  # [B,H_q]
        q_B = stats["q_B"]  # [B,H_q]
        bad_q = q_B > (q_A + eps)  # [B,H_q] bool

        B = bad_q.size(0)

        # Union: kv is bad if any query head in its group is bad
        kv_bad = torch.zeros((B, n_kv), device=device, dtype=torch.bool)

        # Efficient union via scatter_add on int then >0
        idx = head_to_kv.view(1, n_q).expand(B, n_q)  # [B,H_q]
        kv_bad_count = torch.zeros((B, n_kv), device=device, dtype=torch.int32)
        kv_bad_count.scatter_add_(dim=1, index=idx, src=bad_q.to(torch.int32))
        kv_bad = kv_bad_count > 0

        out[L] = kv_bad

        total_bad_kv += kv_bad.sum().item()
        total_kv += kv_bad.numel()

        if DEBUG_MODE and L < 3:
            # also print old aggregated ranges for sanity
            kv_A = stats["kv_A"]
            kv_B = stats["kv_B"]
            print(f"[DEBUG dla.py] Layer {L}: q_A range [{q_A.min().item():.4f}, {q_A.max().item():.4f}]")
            print(f"[DEBUG dla.py] Layer {L}: q_B range [{q_B.min().item():.4f}, {q_B.max().item():.4f}]")
            print(f"[DEBUG dla.py] Layer {L}: kv_A range [{kv_A.min().item():.4f}, {kv_A.max().item():.4f}]")
            print(f"[DEBUG dla.py] Layer {L}: kv_B range [{kv_B.min().item():.4f}, {kv_B.max().item():.4f}]")
            print(f"[DEBUG dla.py] Layer {L}: bad kv heads (UNION) = {kv_bad.sum().item()} / {kv_bad.numel()} (eps={eps})")

    if DEBUG_MODE:
        pct = 100.0 * total_bad_kv / max(total_kv, 1)
        print(f"[DEBUG dla.py] Total bad kv heads across all layers (UNION): {total_bad_kv} / {total_kv} ({pct:.1f}%)")

    return out
