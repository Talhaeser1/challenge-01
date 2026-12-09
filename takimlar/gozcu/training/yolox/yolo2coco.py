import argparse
import json
from pathlib import Path

from PIL import Image


def labels_for(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for i, part in enumerate(parts):
        if part.lower() == "images":
            parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def convert(list_file: Path, output_file: Path, names: list[str]) -> tuple[int, int]:
    if not names or any(not name.strip() for name in names):
        raise ValueError("--adlar boş sınıf adı içeremez")
    root = list_file.parent
    images = []
    annotations = []
    categories = [{"id": i, "name": name.strip(), "supercategory": ""} for i, name in enumerate(names)]
    ann_id = 1

    for image_id, raw in enumerate(list_file.read_text(encoding="utf-8-sig").splitlines(), start=1):
        raw = raw.strip()
        if not raw:
            continue
        image_path = Path(raw)
        if not image_path.is_absolute():
            image_path = root / image_path
        image_path = image_path.resolve()
        with Image.open(image_path) as im:
            width, height = im.size
        images.append({"id": image_id, "file_name": str(image_path), "width": width, "height": height})

        label_path = labels_for(image_path)
        if not label_path.exists():
            continue
        for line_no, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"{label_path}:{line_no}: 5 alan bekleniyor")
            cls = int(fields[0])
            if not 0 <= cls < len(names):
                raise ValueError(f"{label_path}:{line_no}: sınıf {cls} aralık dışında")
            xc, yc, bw, bh = map(float, fields[1:])
            x, y = (xc - bw / 2) * width, (yc - bh / 2) * height
            box_w, box_h = bw * width, bh * height
            annotations.append({"id": ann_id, "image_id": image_id, "category_id": cls,
                                "bbox": [x, y, box_w, box_h], "area": box_w * box_h, "iscrowd": 0})
            ann_id += 1

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps({"images": images, "annotations": annotations,
                                       "categories": categories}, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(images), len(annotations)


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO görüntü listesi ve etiketlerini COCO JSON'a çevir")
    parser.add_argument("--liste", required=True, type=Path)
    parser.add_argument("--cikti", required=True, type=Path)
    parser.add_argument("--adlar", required=True, help="Virgülle ayrılmış sınıf adları; ör. tasit,insan")
    args = parser.parse_args()
    n_images, n_boxes = convert(args.liste, args.cikti, args.adlar.split(","))
    print(f"Görüntü: {n_images}; kutu: {n_boxes}")


if __name__ == "__main__":
    main()
