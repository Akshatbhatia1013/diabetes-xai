"""
main.py
-------
Entry point for the Diabetes Prediction + Explainable AI pipeline.

Usage:
    python main.py              # full pipeline with GAN
    python main.py --no-gan     # skip GAN (faster, for testing)
    python main.py --gan-epochs 500  # more GAN training
"""

import argparse
from src.pipeline import run_pipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Diabetes Prediction using Explainable AI")
    parser.add_argument(
        "--no-gan", action="store_true",
        help="Skip GAN augmentation (faster run for testing)"
    )
    parser.add_argument(
        "--gan-epochs", type=int, default=300,
        help="Number of GAN training epochs (default: 300)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        use_gan=not args.no_gan,
        gan_epochs=args.gan_epochs,
    )
