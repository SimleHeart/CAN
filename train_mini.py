"""Train the released miniImageNet configuration."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, choices=(1, 5), required=True)
    parser.add_argument("--root", type=Path, default=Path("datasets/mini"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    checkpoint = args.checkpoint or Path("runs") / f"mini-{args.shots}shot" / "best.pt"
    if checkpoint.exists():
        parser.error(f"checkpoint already exists: {checkpoint}")
    subprocess.run(
        [
            sys.executable, "-u", str(Path(__file__).with_name("can.py")), "train",
            "--dataset", "mini", "--root", str(args.root), "--shots", str(args.shots),
            "--device", args.device, "--checkpoint", str(checkpoint),
            "--logit-scale", "10", "--cosine-lr", "--ema-decay", "0.99",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
