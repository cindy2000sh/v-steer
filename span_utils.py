"""Shared low-level token-subsequence helpers used by the span extractors in
both control_illusion and ih_eval."""
from typing import List, Optional
import torch


def find_subsequence(big: List[int], small: List[int]) -> Optional[int]:
    if len(small) == 0:
        return 0
    for i in range(len(big) - len(small) + 1):
        if big[i:i+len(small)] == small:
            return i
    return None


def find_subsequence_torch(big_1d: torch.Tensor, small_1d: torch.Tensor) -> Optional[int]:
    N = int(big_1d.numel())
    M = int(small_1d.numel())
    if M == 0 or M > N:
        return None
    windows = big_1d.unfold(0, M, 1)          # [N-M+1, M]
    matches = (windows == small_1d).all(dim=1)
    idx = torch.nonzero(matches, as_tuple=False)
    if idx.numel() == 0:
        return None
    return int(idx[0].item())
