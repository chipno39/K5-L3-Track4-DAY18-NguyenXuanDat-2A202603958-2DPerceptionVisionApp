"""Quét ngưỡng confidence trên tập Validation để chốt ngưỡng cho App POS Circle K.

TUYỆT ĐỐI chỉ dùng tập val để chọn ngưỡng (không chạm vào tập test).
Ưu tiên Precision cao vì tính thừa tiền gây khó chịu cho khách hàng.

Cách chạy:
    python src/tune_val.py --model models/final.pt --data dataset/data.yaml
"""
from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from PIL import Image
from ultralytics import YOLO

from pos_logic import Detection, build_checkout, load_catalog, match_predictions


IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_yolo_gt(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    boxes: list[tuple[int, tuple[float, float, float, float]]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])
        x1 = (cx - w / 2.0) * img_w
        y1 = (cy - h / 2.0) * img_h
        x2 = (cx + w / 2.0) * img_w
        y2 = (cy + h / 2.0) * img_h
        boxes.append((cls_id, (x1, y1, x2, y2)))
    return boxes


def evaluate_split_at_thresholds(
    model: YOLO,
    images_dir: Path,
    labels_dir: Path,
    names: dict[int, str],
    catalog: dict,
    thresholds: list[float],
    imgsz: int = 640,
    iou_thresh: float = 0.5,
) -> pd.DataFrame:
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not image_paths:
        raise RuntimeError(f"Không tìm thấy ảnh trong {images_dir}")

    # Predict once with low conf (0.05) then filter per threshold for speed & consistency
    cached = []
    for img_path in image_paths:
        with Image.open(img_path) as im:
            w, h = im.size
        gt = load_yolo_gt(labels_dir / f"{img_path.stem}.txt", w, h)
        res = model.predict(str(img_path), conf=0.05, imgsz=imgsz, verbose=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                preds.append((cls_id, conf, (x1, y1, x2, y2)))
        cached.append((img_path, (w, h), gt, preds))

    rows = []
    for conf_t in thresholds:
        total_tp = total_fp = total_fn = 0
        exact_bills = 0
        abs_count_err = 0.0
        abs_price_err = 0.0

        for _img_path, img_size, gt, preds in cached:
            kept = [p for p in preds if p[1] >= conf_t]
            m = match_predictions(gt, kept, iou_thresh=iou_thresh)
            total_tp += m["tp"]
            total_fp += m["fp"]
            total_fn += m["fn"]

            gt_dets = [
                Detection(cls_id=c, cls_name=names[c], conf=1.0, xyxy=xy)
                for c, xy in gt
            ]
            pr_dets = [
                Detection(cls_id=c, cls_name=names[c], conf=cf, xyxy=xy)
                for c, cf, xy in kept
            ]
            gt_bill = build_checkout(gt_dets, catalog, conf_main=0.5, img_size=img_size)
            pr_bill = build_checkout(pr_dets, catalog, conf_main=conf_t, img_size=img_size)

            gt_counts = Counter(names[c] for c, _ in gt)
            pr_counts = Counter(names[c] for c, _, _ in kept)
            if gt_counts == pr_counts:
                exact_bills += 1
            abs_count_err += abs(len(gt) - len(kept))
            abs_price_err += abs(gt_bill.total - pr_bill.total)

        prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        n_imgs = len(cached)
        rows.append(
            {
                "conf": round(conf_t, 2),
                "TP": total_tp,
                "FP": total_fp,
                "FN": total_fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "exact_bill_acc": round(exact_bills / n_imgs, 4),
                "count_mae": round(abs_count_err / n_imgs, 4),
                "price_mae_vnd": round(abs_price_err / n_imgs, 0),
            }
        )
    return pd.DataFrame(rows)


def plot_sweep(df: pd.DataFrame, chosen_conf: float, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)

    ax = axes[0]
    ax.plot(df["conf"], df["precision"], "o-", label="Precision", linewidth=2)
    ax.plot(df["conf"], df["recall"], "s-", label="Recall", linewidth=2)
    ax.plot(df["conf"], df["f1"], "^--", label="F1", linewidth=2)
    ax.axvline(chosen_conf, color="#EE2E24", linestyle=":", linewidth=2, label=f"Chọn conf={chosen_conf:.2f}")
    ax.set_title("Precision / Recall / F1 theo ngưỡng conf (Validation)")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(df["conf"], df["exact_bill_acc"], "o-", color="#2E7D32", label="Exact Bill Accuracy", linewidth=2)
    ax.axvline(chosen_conf, color="#EE2E24", linestyle=":", linewidth=2, label=f"Chọn conf={chosen_conf:.2f}")
    ax.set_title("Độ chính xác Hóa đơn (Exact Bill Acc) trên Validation")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Exact Bill Accuracy")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune confidence threshold on validation split")
    parser.add_argument("--model", type=str, default="models/final.pt")
    parser.add_argument("--data", type=str, default="dataset/data.yaml")
    parser.add_argument("--catalog", type=str, default="configs/ck_catalog.json")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--min-precision", type=float, default=0.85)
    args = parser.parse_args()

    data_yaml = ROOT / args.data
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base_dir = data_yaml.parent
    val_images = (base_dir / cfg["val"]).resolve()
    val_labels = Path(str(val_images).replace("images", "labels"))
    names = {int(k): str(v) for k, v in cfg["names"].items()}

    catalog = load_catalog(ROOT / args.catalog)
    model = YOLO(str(ROOT / args.model))

    thresholds = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    df = evaluate_split_at_thresholds(
        model=model,
        images_dir=val_images,
        labels_dir=val_labels,
        names=names,
        catalog=catalog,
        thresholds=thresholds,
        imgsz=args.imgsz,
    )

    # Prefer thresholds meeting precision floor (checkout should avoid overcharging),
    # breaking ties by highest F1, then highest Exact Bill Accuracy.
    eligible = df[df["precision"] >= args.min_precision]
    if not eligible.empty:
        best_row = eligible.sort_values(
            by=["f1", "exact_bill_acc", "precision"], ascending=[False, False, False]
        ).iloc[0]
    else:
        best_row = df.sort_values(
            by=["f1", "precision", "exact_bill_acc"], ascending=[False, False, False]
        ).iloc[0]

    chosen_conf = float(best_row["conf"])
    conf_review = max(0.15, round(chosen_conf - 0.15, 2))

    out_csv = ROOT / "docs" / "val-threshold-sweep.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    conf_file = ROOT / "models" / "conf.txt"
    conf_file.parent.mkdir(parents=True, exist_ok=True)
    conf_file.write_text(f"{chosen_conf:.2f}\n", encoding="utf-8")

    review_file = ROOT / "models" / "conf_review.txt"
    review_file.write_text(f"{conf_review:.2f}\n", encoding="utf-8")

    plot_sweep(df, chosen_conf, ROOT / "docs" / "val-threshold-curve.png")

    print("\n=== BẢNG QUÉT NGƯỠNG TRÊN VALIDATION ===")
    print(df.to_string(index=False))
    print(
        f"\n[CHOSEN ON VAL] conf = {chosen_conf:.2f} (review band >= {conf_review:.2f}) | "
        f"Precision={best_row['precision']:.3f}, Recall={best_row['recall']:.3f}, "
        f"F1={best_row['f1']:.3f}, ExactBillAcc={best_row['exact_bill_acc']:.3f}"
    )
    print(f"[SAVED] {conf_file}, {review_file}, {out_csv}")


if __name__ == "__main__":
    main()
