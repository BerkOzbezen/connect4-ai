"""Train the AlphaZero-lite net via self-play MCTS (no solver knowledge).

Usage:
    python scripts/train_az.py --config configs/az_default.yaml --run-name az_run1
    python scripts/train_az.py --config configs/az_default.yaml --run-name az_run1 --resume
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c4.agents.az.train import train  # noqa: E402


def _latest_checkpoint(run_dir: Path) -> Path:
    ckpts = list(run_dir.glob("ckpt_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints found in {run_dir} to resume from")

    def games(p: Path) -> int:
        m = re.match(r"ckpt_(\d+)\.pt", p.name)
        return int(m.group(1)) if m else -1

    return max(ckpts, key=games)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the AlphaZero-lite self-play network")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in the run dir")
    parser.add_argument("--out", type=str, default="runs")
    args = parser.parse_args()

    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    run_dir = Path(args.out) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, run_dir / "config.yaml")

    resume_path = _latest_checkpoint(run_dir) if args.resume else None

    train(config, run_dir, resume_path=resume_path)


if __name__ == "__main__":
    main()
