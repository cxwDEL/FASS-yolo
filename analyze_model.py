import argparse
from pathlib import Path
import torch
from thop import profile
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate mAP, Params (M), and FLOPs (GFLOPs) for FASS-yolo.")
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
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size.")
    parser.add_argument("--device", type=str, default="cuda", help="Evaluation device ('cuda', '0', or 'cpu').")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_name = Path(args.data).stem

    print(f"Loading weights from {args.weights}...")
    model = YOLO(args.weights)

    print(f"\nEvaluating FASS-yolo on {dataset_name} ({args.split} split)...")
    results = model.val(
        data=args.data,
        imgsz=args.imgsz,
        device=args.device,
        split=args.split,
        batch=args.batch,
        save=False,
        plots=False,
    )

    mean_vals = results.box.mean_results()  # [P, R, mAP50, mAP50-95]
    ap50 = mean_vals[2]
    ap = mean_vals[3]

    print("\nCalculating FLOPs and Params...")
    profile_device = "cuda" if ("cuda" in args.device or args.device.isdigit()) and torch.cuda.is_available() else "cpu"
    pytorch_model = model.model.eval().to(profile_device)
    dummy_input = torch.randn(1, 3, args.imgsz, args.imgsz, device=profile_device)

    flops, params = profile(pytorch_model, inputs=(dummy_input,), verbose=False)
    flops_g = flops / 1e9
    params_m = params / 1e6

    print("\n" + "=" * 44)
    print(f"FASS-yolo Results on {dataset_name} ({args.split}, imgsz={args.imgsz})")
    print("=" * 44)
    print(f"mAP@0.5:0.95 : {ap:.4f}")
    print(f"mAP@0.5      : {ap50:.4f}")
    print(f"Params       : {params_m:.2f} M")
    print(f"FLOPs        : {flops_g:.2f} GFLOPs")
    print("=" * 44)


if __name__ == "__main__":
    main()
