"""Đánh giá baseline zero-shot (YOLO-World) công bằng để so sánh ở Mục 6 (Bonus).

Quy trình công bằng đúng luật:
1. Đặt text prompt cho 6 lớp menu Circle K.
2. Quét ngưỡng confidence trên đúng tập `val` để chốt `conf_zs`.
3. Đo đúng 1 lượt trên cùng tập `test` và lưu log vào `docs/zeroshot-baseline.txt`.

Cách chạy:
    python src/eval_zeroshot_baseline.py --data dataset/data.yaml
"""
from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))

import yaml
from PIL import Image
from ultralytics import YOLOWorld

from pos_logic import Detection, build_checkout, load_catalog, match_predictions
from tune_val import load_yolo_gt


IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def eval_world_split(
    model: YOLOWorld,
    images_dir: Path,
    labels_dir: Path,
    names: dict[int, str],
    catalog: dict,
    thresholds: list[float],
    imgsz: int = 640,
) -> tuple[list[dict], float]:
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    cached = []
    latencies = []
    for img_path in image_paths:
        with Image.open(img_path) as im:
            w, h = im.size
        gt = load_yolo_gt(labels_dir / f"{img_path.stem}.txt", w, h)
        t0 = time.perf_counter()
        res = model.predict(str(img_path), conf=0.05, imgsz=imgsz, verbose=False)[0]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                cf = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                preds.append((cls_id, cf, (x1, y1, x2, y2)))
        cached.append((img_path, (w, h), gt, preds))

    results = []
    for conf_t in thresholds:
        tp = fp = fn = exact = 0
        price_err = 0.0
        for _p, img_size, gt, preds in cached:
            kept = [pr for pr in preds if pr[1] >= conf_t]
            m = match_predictions(gt, kept, iou_thresh=0.5)
            tp += m["tp"]
            fp += m["fp"]
            fn += m["fn"]
            if Counter(names[c] for c, _ in gt) == Counter(names[c] for c, _, _ in kept):
                exact += 1
            gt_bill = build_checkout(
                [Detection(c, names[c], 1.0, xy) for c, xy in gt], catalog, conf_main=0.5, img_size=img_size
            )
            pr_bill = build_checkout(
                [Detection(c, names[c], cf, xy) for c, cf, xy in kept], catalog, conf_main=conf_t, img_size=img_size
            )
            price_err += abs(gt_bill.total - pr_bill.total)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        n = len(cached)
        results.append(
            {
                "conf": round(conf_t, 2),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "exact_bill_acc": round(exact / n, 4),
                "price_mae_vnd": round(price_err / n, 0),
            }
        )
    return results, sum(latencies) / len(latencies)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair zero-shot baseline comparison using YOLO-World")
    parser.add_argument("--data", type=str, default="dataset/data.yaml")
    parser.add_argument("--catalog", type=str, default="configs/ck_catalog.json")
    parser.add_argument("--weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", type=str, default="docs/zeroshot-baseline.txt")
    args = parser.parse_args()

    data_yaml = (ROOT / args.data).resolve()
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base_dir = data_yaml.parent
    val_images = (base_dir / cfg["val"]).resolve()
    val_labels = Path(str(val_images).replace("images", "labels"))
    test_images = (base_dir / cfg["test"]).resolve()
    test_labels = Path(str(test_images).replace("images", "labels"))
    names = {int(k): str(v) for k, v in cfg["names"].items()}

    catalog = load_catalog(ROOT / args.catalog)
    prompts = [catalog["products"][names[i]]["source_class"] for i in sorted(names.keys())]

    model = YOLOWorld(args.weights)
    model.set_classes(prompts)

    # Step 1: tune conf on VAL
    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]
    val_rows, _ = eval_world_split(model, val_images, val_labels, names, catalog, thresholds, imgsz=args.imgsz)
    best_val = max(val_rows, key=lambda r: (r["f1"], r["precision"]))
    chosen_conf = float(best_val["conf"])

    # Step 2: evaluate ONCE on TEST at chosen_conf
    test_rows, test_lat = eval_world_split(
        model, test_images, test_labels, names, catalog, [chosen_conf], imgsz=args.imgsz
    )
    t_res = test_rows[0]

    lines = [
        "=== BASELINE ZERO-SHOT (YOLO-WORLD) — SO SÁNH CÔNG BẰNG ===",
        f"Model zero-shot: {args.weights}",
        f"Text prompts: {prompts}",
        f"Ngưỡng conf chốt trên val: {chosen_conf:.2f} (val Precision={best_val['precision']:.4f}, val Recall={best_val['recall']:.4f}, val F1={best_val['f1']:.4f})",
        "",
        "Kết quả trên cùng tập test:",
        f"  TP={t_res['TP']}, FP={t_res['FP']}, FN={t_res['FN']}",
        f"  Precision           = {t_res['precision']:.4f}",
        f"  Recall              = {t_res['recall']:.4f}",
        f"  F1                  = {t_res['f1']:.4f}",
        f"  Exact Bill Accuracy = {t_res['exact_bill_acc']:.4f}",
        f"  Bill Price MAE      = {t_res['price_mae_vnd']:,.0f} VND/ảnh",
        f"  Latency trung bình  = {test_lat:.1f} ms/ảnh",
    ]
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
