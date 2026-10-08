"""
Cattle Weight Estimation — Entry Point
=======================================
Estimates actual cattle weight (kg) from images using the Kaggle dataset:
  sadhliroomyprime/cattle-weight-detection-model-dataset-12k

The dataset is organised into subfolders named by weight class (e.g. 60kg,
100kg, …, 450kg). Those folder names are used as ground-truth labels so
no manual annotation is required.

Two modelling approaches:
  1. Feature-based Regression (Ridge / GBR / RF)
  2. CNN (MobileNetV2 transfer learning)

Usage
-----
  # Download dataset then train + compare both models (default):
  python main.py

  # Point at an already-downloaded dataset:
  python main.py --data_dir /path/to/cattle-weight-detection-model-dataset-12k

  # Train only one model:
  python main.py --mode train --model regression
  python main.py --mode train --model cnn

  # Evaluate saved models:
  python main.py --mode evaluate

  # Predict from a single image:
  python main.py --mode predict --image cow.jpg
"""

import os
import sys
import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Cattle Weight Estimation (kg)"
    )
    parser.add_argument("--mode",   choices=["train", "evaluate", "predict", "compare"],
                        default="compare")
    parser.add_argument("--model",  choices=["regression", "cnn", "both"],
                        default="both")
    parser.add_argument("--data_dir",   default=None,
                        help="Path to dataset root. If omitted the dataset is "
                             "downloaded via kagglehub automatically.")
    parser.add_argument("--output_dir", default="outputs/")
    parser.add_argument("--image",      default=None,
                        help="Image path for predict mode")
    parser.add_argument("--max_images",    type=int, default=None,
                        help="Limit total images loaded (e.g. 500 for a quick pilot run). "
                             "Sampled proportionally across weight classes.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Auto-download dataset if not supplied ──────────────────────
    if args.data_dir is None:
        try:
            import kagglehub
            print("Downloading dataset via kagglehub…")
            args.data_dir = kagglehub.dataset_download(
                "sadhliroomyprime/cattle-weight-detection-model-dataset-12k"
            )
            print(f"Dataset path: {args.data_dir}")
        except ImportError:
            print(
                "kagglehub not installed. Install with:\n"
                "  pip install kagglehub\n"
                "Or pass --data_dir to point at a local copy."
            )
            sys.exit(1)

    print("=" * 60)
    print("  Cattle Weight Estimation System")
    print("  Output: estimated live weight (kg)")
    print("=" * 60)

    if args.mode == "train":
        from src.trainer import Trainer
        t = Trainer(data_dir=args.data_dir, output_dir=args.output_dir,
                    max_total=args.max_images)
        if args.model in ("regression", "both"):
            print("\n── Regression Model ──────────────────────────")
            t.train_regression()
        if args.model in ("cnn", "both"):
            print("\n── CNN Model ─────────────────────────────────")
            t.train_cnn()

    elif args.mode == "evaluate":
        from src.evaluator import Evaluator
        Evaluator(data_dir=args.data_dir,
                  output_dir=args.output_dir,
                  max_total=args.max_images).evaluate(model=args.model)

    elif args.mode == "predict":
        if not args.image:
            print("Error: --image is required for predict mode.")
            sys.exit(1)
        from src.predictor import Predictor
        Predictor(output_dir=args.output_dir).predict(
            image_path=args.image, model=args.model
        )

    elif args.mode == "compare":
        from src.trainer   import Trainer
        from src.evaluator import Evaluator

        t = Trainer(data_dir=args.data_dir, output_dir=args.output_dir,
                    max_total=args.max_images)

        print("\n── Step 1: Regression Model ──────────────────")
        t.train_regression()

        print("\n── Step 2: CNN Model ─────────────────────────")
        t.train_cnn()

        print("\n── Step 3: Compare both models ───────────────")
        Evaluator(data_dir=args.data_dir,
                  output_dir=args.output_dir,
                  max_total=args.max_images).evaluate(model="both")

        print(f"\nAll results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()