from pathlib import Path
from typing import Any, Dict, List
import yaml
import json
import torch

def load_cfg(cfg_path: Path) -> Dict[str, Any]:
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("YAML config must be a mapping/dict at the top level.")
    return cfg


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def canonical_key(obj: Dict[str, Any]) -> str:
    """Stable JSON canonicalization used as a resume key."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

def fmt_float(x: float) -> str:
    # stable, filename-safe (0.5 -> "0p5")
    s = f"{x:.6g}"
    return s.replace(".", "p").replace("-", "m")


def load_existing_keys(out_path: Path) -> set:
    """Read existing JSONL and return set of cache_key already completed."""
    keys = set()
    if not out_path.exists():
        return keys
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            k = rec.get("cache_key")
            if k:
                keys.add(k)
    return keys


def chunked(xs: List[Any], n: int):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]



def last_real_pos(attention_mask: torch.Tensor) -> torch.Tensor:
    # attention_mask: [B,T] with 1 for real tokens
    B, T = attention_mask.shape
    device = attention_mask.device
    idxs = torch.arange(T, device=device).view(1, T)               # [1,T]
    masked = idxs.masked_fill(attention_mask == 0, -1)             # pad -> -1
    last_pos = masked.max(dim=1).values.clamp(min=0, max=T - 1)    # [B]
    return last_pos