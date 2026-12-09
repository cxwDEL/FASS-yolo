import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train FASS-yolo or ablation variants.")
    parser.add_argument(
        "--model",
        type=str,
        default="ultralytics/cfg/models/11/FASS-yolo.yaml",
        help="Path to model architecture YAML file.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="ultralytics/cfg/datasets/VisDrone.yaml",
        help="Path to dataset YAML file (e.g., VisDrone.yaml or UAVVaste.yaml).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolo11m.pt",
        help="Pretrained weights path to initialize backbone/neck (pass '' to train from scratch).",
    )
    parser.add_argument("--epochs", type=int, default=300, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device ID or 'cpu'.")
    parser.add_argument("--patience", type=int, default=40, help="Early stopping patience.")
    parser.add_argument("--workers", type=int, default=8, help="Number of dataloader workers.")
    parser.add_argument("--amp", action="store_true", help="Enable Automatic Mixed Precision (disabled by default).")
    parser.add_argument("--project", type=str, default="runs/detect", help="Project output directory.")
    parser.add_argument("--name", type=str, default="FASS-yolo", help="Experiment run name.")
    parser.add_argument("--exist-ok", action="store_true", help="Allow overwriting existing run directory.")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.model)
    if args.weights:
        model.load(args.weights)

    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        amp=args.amp,
        imgsz=args.imgsz,
        device=args.device,
        patience=args.patience,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        verbose=True,
    )
    print(f"Training completed. Results saved to {args.project}/{args.name}")


if __name__ == "__main__":
    main()
