import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Validate a trained FASS-yolo model.")
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/detect/FASS-yolo/weights/best.pt",
        help="Path to trained model weights (.pt).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="ultralytics/cfg/datasets/VisDrone.yaml",
        help="Path to dataset YAML file.",
    )
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Dataset split.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device ID or 'cpu'.")
    parser.add_argument("--save-json", action="store_true", help="Save COCO-format predictions JSON.")
    parser.add_argument("--project", type=str, default="runs/val", help="Project output directory.")
    parser.add_argument("--name", type=str, default="FASS-yolo", help="Validation run name.")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        save_json=args.save_json,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
