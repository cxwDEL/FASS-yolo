import os
import torch
from ultralytics import YOLO

MODELS = {
    "YOLOv11-M": "runs/detect/baseline_yolo11m/weights/best.pt",
    "FASS-yolo": "runs/detect/FASS-yolo/weights/best.pt",
}

data_yaml = "ultralytics/cfg/datasets/VisDrone.yaml"
img_size = 640
split = "test"  # "val" or "test"
batch_size = 16

all_results = {}
class_names = {}

for model_name, weight_path in MODELS.items():
    if not os.path.exists(weight_path):
        print(f"\n[Skip] Weights not found ({model_name}): {weight_path}")
        continue

    print(f"\n{'=' * 50}")
    print(f"Evaluating: {model_name}")
    print(f"Weights: {weight_path}")
    print(f"{'=' * 50}")

    model = YOLO(weight_path)
    results = model.val(
        data=data_yaml,
        imgsz=img_size,
        device="cuda",
        split=split,
        batch=batch_size,
        save=False,
        plots=False,
    )

    class_names = results.names
    per_class_ap50 = {
        int(cls_idx): float(val) * 100.0
        for cls_idx, val in zip(results.box.ap_class_index, results.box.ap50)
    }
    mean_vals = results.box.mean_results()  # [P, R, mAP50, mAP50-95]

    all_results[model_name] = {
        "per_class_ap50": per_class_ap50,
        "mAP50": float(mean_vals[2]) * 100.0,
        "mAP50_95": float(mean_vals[3]) * 100.0,
    }

    # Print per-class AP50 for current model
    print(f"\n--- {model_name} Per-Class AP50 ({split}, imgsz={img_size}) ---")
    for cls_idx in sorted(per_class_ap50.keys()):
        print(f"{cls_idx:2d} | {class_names[cls_idx]:18s} | AP50: {per_class_ap50[cls_idx]:6.2f}%")
    print(f"All | {'mAP@0.5':18s} | {all_results[model_name]['mAP50']:6.2f}%")
    print(f"All | {'mAP@0.5:0.95':18s} | {all_results[model_name]['mAP50_95']:6.2f}%")

    del model
    torch.cuda.empty_cache()

if "YOLOv11-M" in all_results and "FASS-yolo" in all_results:
    base = all_results["YOLOv11-M"]
    ours = all_results["FASS-yolo"]

    print("\n" + "=" * 68)
    print(f"VisDrone ({split}, imgsz={img_size}) 10-Class AP50 Comparison (%)")
    print("=" * 68)
    print(f"{'ID':>2s} | {'Class':18s} | {'YOLOv11-M':>10s} | {'FASS-yolo':>10s} | {'Delta':>8s}")
    print("-" * 68)
    for cls_idx in sorted(class_names.keys()):
        b_val = base["per_class_ap50"].get(cls_idx, 0.0)
        o_val = ours["per_class_ap50"].get(cls_idx, 0.0)
        diff = o_val - b_val
        print(f"{cls_idx:2d} | {class_names[cls_idx]:18s} | {b_val:9.2f}% | {o_val:9.2f}% | {diff:+7.2f}%")
    print("-" * 68)
    print(
        f"{'--':>2s} | {'mAP@0.5':18s} | {base['mAP50']:9.2f}% | {ours['mAP50']:9.2f}% | "
        f"{ours['mAP50'] - base['mAP50']:+7.2f}%"
    )
    print(
        f"{'--':>2s} | {'mAP@0.5:0.95':18s} | {base['mAP50_95']:9.2f}% | {ours['mAP50_95']:9.2f}% | "
        f"{ours['mAP50_95'] - base['mAP50_95']:+7.2f}%"
    )
    print("=" * 68)
