import json
import shutil
from collections import defaultdict
from pathlib import Path

# Path configuration
SRC_DIR = Path("./datasets/UAVVaste")
OUT_DIR = Path("./datasets/UAVVaste_YOLO")

# Conversion mode: "detect" (bounding boxes) or "segment" (polygons)
TASK = "detect"

# Output split directory names
SPLIT_DIR_NAMES = {
    "train": "UAVVaste-train",
    "val": "UAVVaste-val",
    "test": "UAVVaste-test",
}

def clamp(val: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, val))

def convert_uavvaste_to_yolo() -> None:
    images_dir = SRC_DIR / "images"
    ann_path = SRC_DIR / "annotations" / "annotations.json"
    dist_path = SRC_DIR / "annotations" / "train_val_test_distribution_file.json"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not ann_path.is_file() or not dist_path.is_file():
        raise FileNotFoundError("Missing annotations.json or train_val_test_distribution_file.json under annotations/")

    with ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)
    with dist_path.open("r", encoding="utf-8") as f:
        split_dist = json.load(f)

    categories = sorted(coco["categories"], key=lambda c: c["id"])
    cat_id_to_idx = {c["id"]: idx for idx, c in enumerate(categories)}

    img_info_by_name = {
        Path(img["file_name"]).name.lower(): img for img in coco["images"]
    }

    anns_by_img_id = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_img_id[ann["image_id"]].append(ann)

    local_images = {
        p.name.lower(): p
        for p in images_dir.iterdir()
        if p.is_file() and p.name != ".gitkeep"
    }
    print(f"Found {len(local_images)} image files.")

    missing_images = []
    missing_meta = []
    total_copied = 0
    total_boxes = 0

    for split in ("train", "val", "test"):
        split_folder = SPLIT_DIR_NAMES[split]
        out_img_dir = OUT_DIR / split_folder / "images"
        out_lbl_dir = OUT_DIR / split_folder / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        split_files = split_dist.get(split, [])
        split_img_count = 0
        split_ann_count = 0

        for raw_name in split_files:
            key = Path(raw_name).name.lower()
            src_img = local_images.get(key)
            img_info = img_info_by_name.get(key)

            if src_img is None:
                missing_images.append(f"{split}/{raw_name}")
                continue
            if img_info is None:
                missing_meta.append(f"{split}/{raw_name}")
                continue

            img_w = float(img_info["width"])
            img_h = float(img_info["height"])
            if img_w <= 0 or img_h <= 0:
                continue

            # Copy image
            shutil.copy2(src_img, out_img_dir / src_img.name)

            # Write YOLO label file
            lines = []
            for ann in anns_by_img_id.get(img_info["id"], []):
                cls_idx = cat_id_to_idx[ann["category_id"]]

                if TASK == "detect":
                    x, y, bw, bh = ann["bbox"]
                    x1 = clamp(x, 0.0, img_w)
                    y1 = clamp(y, 0.0, img_h)
                    x2 = clamp(x + bw, 0.0, img_w)
                    y2 = clamp(y + bh, 0.0, img_h)
                    nbw = x2 - x1
                    nbh = y2 - y1
                    if nbw <= 0 or nbh <= 0:
                        continue
                    cx = clamp((x1 + nbw / 2.0) / img_w)
                    cy = clamp((y1 + nbh / 2.0) / img_h)
                    w_norm = clamp(nbw / img_w)
                    h_norm = clamp(nbh / img_h)
                    lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {w_norm:.6f} {h_norm:.6f}")
                    split_ann_count += 1

                elif TASK == "segment":
                    for poly in ann.get("segmentation", []):
                        if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                            continue
                        norm_pts = []
                        for i in range(0, len(poly), 2):
                            px = clamp(poly[i] / img_w)
                            py = clamp(poly[i + 1] / img_h)
                            norm_pts.extend((f"{px:.6f}", f"{py:.6f}"))
                        lines.append(f"{cls_idx} " + " ".join(norm_pts))
                        split_ann_count += 1
                else:
                    raise ValueError(f"Unsupported TASK: {TASK}. Expected 'detect' or 'segment'.")

            lbl_path = out_lbl_dir / f"{src_img.stem}.txt"
            lbl_path.write_text("\n".join(lines), encoding="utf-8")
            split_img_count += 1

        total_copied += split_img_count
        total_boxes += split_ann_count
        print(f"[{split_folder}] images: {split_img_count} | annotations: {split_ann_count}")

    print("\n================ Conversion Complete ================")
    print(f"Output dir: {OUT_DIR}")
    print(f"Class mapping: { {idx: c['name'] for idx, c in enumerate(categories)} }")
    print(f"Total images: {total_copied} | Total annotations: {total_boxes}")
    if missing_images:
        print(f"Warning - missing images ({len(missing_images)}): {missing_images[:5]}")
    if missing_meta:
        print(f"Warning - missing JSON metadata ({len(missing_meta)}): {missing_meta[:5]}")

if __name__ == "__main__":
    convert_uavvaste_to_yolo()
