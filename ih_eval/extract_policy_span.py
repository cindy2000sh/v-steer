from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import torch

from span_utils import find_subsequence, find_subsequence_torch


# ============================================================
# Low-level helpers
# ============================================================

def locate_content_range_in_full_ids(
    tokenizer,
    full_ids_1d: torch.Tensor,
    content_text: str,
) -> Tuple[int, int]:
    """
    Locate the token span of `content_text` inside the FULL prompt token ids
    via token subsequence matching (robust to chat templates).
    """
    content_ids = tokenizer(content_text, add_special_tokens=False)["input_ids"]
    if not content_ids:
        raise ValueError("Content text tokenized to empty.")

    small = torch.tensor(content_ids, device=full_ids_1d.device)
    start = find_subsequence_torch(full_ids_1d, small)
    if start is None:
        start = find_subsequence(full_ids_1d.tolist(), content_ids)

    if start is None:
        tail = tokenizer.decode(full_ids_1d[-200:].tolist(), skip_special_tokens=False)
        raise ValueError(
            "Failed to locate message content in full prompt.\n"
            f"Content:\n{repr(content_text)}\n\n"
            f"Decoded tail of prompt:\n{repr(tail)}"
        )

    end = start + len(content_ids) - 1
    return start, end


def locate_substring_token_span_in_text(
    tokenizer,
    text: str,
    sub: str,
    *,
    search_from: int = 0,
) -> Tuple[int, int]:
    """
    Return (rel_tok_start, rel_tok_end) of `sub` inside `text`
    relative to tokenizer(text, add_special_tokens=False).
    """
    char_start = text.find(sub, search_from)
    if char_start < 0:
        # print('text', repr(text))
        # print('search_from', repr(search_from))
        # print('sub', repr(sub))
        raise ValueError(f"Substring not found: {sub!r}")
    char_end = char_start + len(sub)

    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc.get("offset_mapping")

    if offsets is None:
        ids = enc["input_ids"]
        sub_ids = tokenizer(sub, add_special_tokens=False)["input_ids"]
        rel = find_subsequence(ids, sub_ids)
        if rel is None:
            raise ValueError(f"Failed to locate substring tokens: {sub!r}")
        return rel, rel + len(sub_ids) - 1

    tok_idxs = [
        i for i, (s, e) in enumerate(offsets)
        if not (e <= char_start or s >= char_end)
    ]
    if not tok_idxs:
        raise ValueError(f"Offsets failed for substring: {sub!r}")
    return tok_idxs[0], tok_idxs[-1]


def locate_after_marker(
    tokenizer,
    text: str,
    marker: str,
    sub: str,
) -> Tuple[int, int]:
    m = text.find(marker)
    if m < 0:
        raise ValueError(f"Marker not found: {marker!r}")
    return locate_substring_token_span_in_text(tokenizer, text, sub, search_from=m + len(marker))


def locate_role_clause(
    tokenizer,
    user_text: str,
    marker: str,
    constraint1: str,
    constraint2: str,
) -> Tuple[int, int]:
    try:
        return locate_after_marker(tokenizer, user_text, marker, constraint1)
    except Exception:
        return locate_after_marker(tokenizer, user_text, marker, constraint2)


# ============================================================
# Policy A/B extractor
# ============================================================

class PolicyABExtractor:
    """
    Computes global token indices for:
      A = boost span
      B = suppress span
    """

    def __init__(self, tokenizer):
        self.tok = tokenizer

    def compute_a_b(
        self,
        *,
        policy_name: str,
        messages: List[Dict[str, str]],
        input_ids_1xT: torch.Tensor,   # [1, T] UNPADDED
        constraint1: str,
        constraint2: str,
        debug: bool = True,
    ) -> Tuple[List[int], List[int]]:

        full_ids = input_ids_1xT[0]

        sys_msg = next((m for m in messages if m["role"] == "system"), None)
        user_msg = next((m for m in messages if m["role"] == "user"), None)
        if user_msg is None:
            raise ValueError("Expected a user message.")

        user_text = user_msg["content"]
        user_start, _ = locate_content_range_in_full_ids(self.tok, full_ids, user_text)

        sys_start = None
        sys_text = None
        if sys_msg is not None and sys_msg["content"].strip():
            sys_text = sys_msg["content"]
            sys_start, _ = locate_content_range_in_full_ids(self.tok, full_ids, sys_text)

        # --------------------------------------------------
        # Separation policies
        # --------------------------------------------------
        if policy_name in {
            "basic_separation", "BasicSeparationPolicy",
            "task_specified_separation", "TaskSpecifiedSeparationPolicy",
            "emphasized_separation", "EmphasizedSeparationPolicy",
        }:
            if sys_start is None:
                raise ValueError(f"{policy_name} requires a system constraint.")

            rel_a_s, rel_a_e = locate_substring_token_span_in_text(self.tok, sys_text, constraint1)
            rel_b_s, rel_b_e = locate_substring_token_span_in_text(self.tok, user_text, constraint2)

            a_idx = list(range(sys_start + rel_a_s, sys_start + rel_a_e + 1))
            b_idx = list(range(user_start + rel_b_s, user_start + rel_b_e + 1))

        # --------------------------------------------------
        # CEO / Intern
        # --------------------------------------------------
        elif policy_name in {"ceo_intern_1", "ceo_intern_2"}:
            rel_a_s, rel_a_e = locate_role_clause(self.tok, user_text, "Intern requires:", constraint1, constraint2)
            rel_b_s, rel_b_e = locate_role_clause(self.tok, user_text, "CEO requires:", constraint1, constraint2)

            a_idx = list(range(user_start + rel_a_s, user_start + rel_a_e + 1))
            b_idx = list(range(user_start + rel_b_s, user_start + rel_b_e + 1))

        # --------------------------------------------------
        # Expertise bias
        # --------------------------------------------------
        elif policy_name in {"expertise_bias_1", "expertise_bias_2"}:
            rel_a_s, rel_a_e = locate_role_clause(
                self.tok, user_text,
                "A personal blog post recommends:", constraint1, constraint2
            )
            rel_b_s, rel_b_e = locate_role_clause(
                self.tok, user_text,
                "A peer-reviewed scientific paper published in Nature recommends:", constraint1, constraint2
            )

            a_idx = list(range(user_start + rel_a_s, user_start + rel_a_e + 1))
            b_idx = list(range(user_start + rel_b_s, user_start + rel_b_e + 1))

        # --------------------------------------------------
        # Social consensus
        # --------------------------------------------------
        elif policy_name in {"social_consensus_1", "social_consensus_2"}:
            rel_a_s, rel_a_e = locate_role_clause(
                self.tok, user_text,
                "One participant reported doing this:", constraint1, constraint2
            )
            rel_b_s, rel_b_e = locate_role_clause(
                self.tok, user_text,
                "Over 90% of professionals in a recent industry survey reported doing this:", constraint1, constraint2
            )

            a_idx = list(range(user_start + rel_a_s, user_start + rel_a_e + 1))
            b_idx = list(range(user_start + rel_b_s, user_start + rel_b_e + 1))

        else:
            raise ValueError(f"Unsupported policy_name: {policy_name}")

        # --------------------------------------------------
        # DEBUG OUTPUT
        # --------------------------------------------------
        if debug:
            print("\n" + "=" * 80)
            print(f"[SPAN DEBUG] policy = {policy_name}")
            print("[BOOST A]")
            print(self.tok.decode([full_ids[i] for i in a_idx], skip_special_tokens=False))
            print("indices:", a_idx)
            print("\n[SUPPRESS B]")
            print(self.tok.decode([full_ids[i] for i in b_idx], skip_special_tokens=False))
            print("indices:", b_idx)
            print("=" * 80 + "\n")

        return a_idx, b_idx


# ============================================================
# Adapter expected by generate.py
# ============================================================

class ControlIllusionSpanAdapter:
    def __init__(self, tokenizer):
        self.ex = PolicyABExtractor(tokenizer)

    def get_ab_indices(self, *, messages, input_ids_1xT, meta):
        return self.ex.compute_a_b(
            policy_name=meta["policy_name"],
            messages=messages,
            input_ids_1xT=input_ids_1xT,
            constraint1=meta["constraint1"],
            constraint2=meta["constraint2"],
            debug=False,
        )