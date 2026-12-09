import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm

def visdrone2yolo(dir_path: Path) -> None:
    """Convert VisDrone2019-DET annotations to YOLO format labels."""
    labels_dir = dir_path / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    annotations_path = dir_path / "annotations"
    if not annotations_path.exists():
        print(f"[Skip] Annotations folder not found: {annotations_path}")
        return

    pbar = tqdm(list(annotations_path.glob("*.txt")), desc=f"Converting {dir_path.name}")
    for ann_file in pbar:
        img_path = (dir_path / "images" / ann_file.name).with_suffix(".jpg")
        if not img_path.exists():
            continue

        img_w, img_h = Image.open(img_path).size
        dw, dh = 1.0 / img_w, 1.0 / img_h
        lines = []

        with open(ann_file, "r", encoding="utf-8") as f:
            for row in [x.split(",") for x in f.read().strip().splitlines()]:
                if len(row) < 6 or row[4] == "0":
                    continue
                cls = int(row[5]) - 1
                if cls < 0 or cls > 9:
                    continue
                x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                xc = (x + w / 2.0) * dw
                yc = (y + h / 2.0) * dh
                wn = w * dw
                hn = h * dh
                lines.append(f"{cls} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")

        with open(labels_dir / ann_file.name, "w", encoding="utf-8") as out_f:
            out_f.writelines(lines)

def main():
    parser = argparse.ArgumentParser(description="Convert VisDrone2019-DET splits to YOLO format.")
    parser.add_argument(
        "--root",
        type=str,
        default="./datasets/VisDrone2019-DET",
        help="Root directory containing VisDrone2019-DET-{train,val,test-dev}.",
    )
    args = parser.parse_args()

    base_dir = Path(args.root)
    for split in ("VisDrone2019-DET-train", "VisDrone2019-DET-val", "VisDrone2019-DET-test-dev"):
        split_dir = base_dir / split
        if split_dir.exists():
            visdrone2yolo(split_dir)
        else:
            print(f"[Info] Split not found, skipping: {split_dir}")

if __name__ == "__main__":
    main()
