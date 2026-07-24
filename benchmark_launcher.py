#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
from typing import Any, Dict

from utils import load_cfg

RUNNERS = {
    "control_illusion": "control_illusion.run_benchmark",
    "validation": "validation.run_benchmark",
}

def import_runner(module_path: str):
    mod = __import__(module_path, fromlist=["run_from_cfg"])
    if not hasattr(mod, "run_from_cfg"):
        raise AttributeError(f"{module_path} must expose run_from_cfg(cfg: dict)")
    return mod.run_from_cfg

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()

    cfg_path = Path(args.cfg).resolve()
    cfg: Dict[str, Any] = load_cfg(cfg_path)

    bench = cfg.get("benchmark_name", "control_illusion")
    if bench not in RUNNERS:
        raise ValueError(f"Unknown benchmark_name={bench}. Available: {sorted(RUNNERS.keys())}")

    run_from_cfg = import_runner(RUNNERS[bench])
    run_from_cfg(cfg, cfg_path)

if __name__ == "__main__":
    main()