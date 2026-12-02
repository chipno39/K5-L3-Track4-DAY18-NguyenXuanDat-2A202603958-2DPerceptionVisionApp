"""Đo trung thực một lượt duy nhất trên tập Test sau khi chốt model và ngưỡng trên Val.

Xuất ra:
- docs/test-metrics.txt: log đầy đủ mAP50, mAP50-95, Precision, Recall, F1, Exact Bill Accuracy,
  Count MAE, Price MAE (VNĐ), latency và bảng theo từng class.
- docs/errors/error_01.png ... : ảnh trực quan so sánh Ground Truth (trái) vs Dự đoán (phải)
  cho các ca lỗi thật trên tập test để phân tích ở mục 4 của REPORT.md.

Cách chạy:
    python src/eval_test.py --model models/final.pt --data dataset/data.yaml
"""
from __future__ import annotations

import argparse
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import yaml
from PIL import Image
from ultralytics import YOLO

from pos_logic import (
    Detection,
    box_iou_xyxy,
    build_checkout,
    format_vnd,
    load_catalog,
    load_threshold,
    match_predictions,
)
from tune_val import load_yolo_gt


IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def classify_error_types(
    gt: list[tuple[int, tuple[float, float, float, float]]],
    preds: list[tuple[int, float, tuple[float, float, float, float]]],
    match_res: dict,
    names: dict[int, str],
) -> list[str]:
    reasons: list[str] = []
    unmatched_gt = match_res["unmatched_gt"]
    unmatched_pred = match_res["unmatched_pred"]

    # Check class confusion (overlap >= 0.35 but different class)
    confused_gt = set()
    confused_pr = set()
    for gi in unmatched_gt:
        g_cls, g_xy = gt[gi]
        for pi in unmatched_pred:
            p_cls, p_cf, p_xy = preds[pi]
            if g_cls != p_cls and box_iou_xyxy(g_xy, p_xy) >= 0.35:
                reasons.append(f"Nhầm lớp: thật là '{names[g_cls]}' nhưng đoán '{names[p_cls]}' ({p_cf:.2f})")
                confused_gt.add(gi)
                confused_pr.add(pi)

    for gi in unmatched_gt:
        if gi not in confused_gt:
            reasons.append(f"Bỏ sót (FN): thiếu '{names[gt[gi][0]]}'")
    for pi in unmatched_pred:
        if pi not in confused_pr:
            p_cls, p_cf, _ = preds[pi]
            reasons.append(f"Báo nhầm (FP): dư '{names[p_cls]}' ({p_cf:.2f})")
    return reasons


def save_error_comparison(
    img_path: Path,
    gt: list[tuple[int, tuple[float, float, float, float]]],
    preds: list[tuple[int, float, tuple[float, float, float, float]]],
    names: dict[int, str],
    gt_total: int,
    pred_total: int,
    reasons: list[str],
    out_path: Path,
) -> None:
    im = Image.open(img_path).convert("RGB")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=130)

    # Left: Ground Truth
    axes[0].imshow(im)
    axes[0].set_title(f"Ground Truth ({len(gt)} món · {format_vnd(gt_total)})", fontsize=11, fontweight="bold")
    axes[0].axis("off")
    for c, (x1, y1, x2, y2) in gt:
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.2, edgecolor="#2E7D32", facecolor="none")
        axes[0].add_patch(rect)
        axes[0].text(
            x1,
            max(12, y1 - 4),
            names[c],
            color="white",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(facecolor="#2E7D32", alpha=0.85, pad=1.5, edgecolor="none"),
        )

    # Right: Predictions
    axes[1].imshow(im)
    axes[1].set_title(f"Dự đoán ({len(preds)} món · {format_vnd(pred_total)})", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    for c, cf, (x1, y1, x2, y2) in preds:
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.2, edgecolor="#EE2E24", facecolor="none")
        axes[1].add_patch(rect)
        axes[1].text(
            x1,
            max(12, y1 - 4),
            f"{names[c]} {cf:.2f}",
            color="white",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(facecolor="#EE2E24", alpha=0.85, pad=1.5, edgecolor="none"),
        )

    summary = " | ".join(reasons[:3])
    fig.suptitle(f"{img_path.name} — {summary}", fontsize=10, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Honest held-out test evaluation for CK Quick Checkout")
    parser.add_argument("--model", type=str, default="models/final.pt")
    parser.add_argument("--conf-file", type=str, default="models/conf.txt")
    parser.add_argument("--data", type=str, default="dataset/data.yaml")
    parser.add_argument("--catalog", type=str, default="configs/ck_catalog.json")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out-log", type=str, default="docs/test-metrics.txt")
    parser.add_argument("--errors-dir", type=str, default="docs/errors")
    parser.add_argument("--max-error-images", type=int, default=6)
    args = parser.parse_args()

    data_yaml = (ROOT / args.data).resolve()
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base_dir = data_yaml.parent
    test_images = (base_dir / cfg["test"]).resolve()
    test_labels = Path(str(test_images).replace("images", "labels"))
    names = {int(k): str(v) for k, v in cfg["names"].items()}

    conf_thresh = load_threshold(ROOT / args.conf_file, default=0.45)
    catalog = load_catalog(ROOT / args.catalog)
    model = YOLO(str(ROOT / args.model))

    # 1. Standard Ultralytics detection metrics on held-out test split
    val_metrics = model.val(data=str(data_yaml), split="test", imgsz=args.imgsz, workers=0, verbose=False)
    map50 = float(val_metrics.box.map50)
    map50_95 = float(val_metrics.box.map)

    # 2. App-level evaluation at the frozen conf threshold chosen on val
    image_paths = sorted(p for p in test_images.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not image_paths:
        raise RuntimeError(f"Không có ảnh trong tập test: {test_images}")

    total_tp = total_fp = total_fn = 0
    per_cls_tp: Counter[int] = Counter()
    per_cls_fp: Counter[int] = Counter()
    per_cls_fn: Counter[int] = Counter()
    exact_bills = 0
    abs_count_err = 0.0
    abs_price_err = 0.0
    latencies_ms: list[float] = []
    error_cases: list[dict] = []

    for img_path in image_paths:
        with Image.open(img_path) as im:
            w, h = im.size
        gt = load_yolo_gt(test_labels / f"{img_path.stem}.txt", w, h)

        t0 = time.perf_counter()
        res = model.predict(str(img_path), conf=conf_thresh, imgsz=args.imgsz, verbose=False)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                cf = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                preds.append((cls_id, cf, (x1, y1, x2, y2)))

        m = match_predictions(gt, preds, iou_thresh=0.5)
        total_tp += m["tp"]
        total_fp += m["fp"]
        total_fn += m["fn"]

        for gi, _pi, _iou in m["matched_pairs"]:
            per_cls_tp[gt[gi][0]] += 1
        for pi in m["unmatched_pred"]:
            per_cls_fp[preds[pi][0]] += 1
        for gi in m["unmatched_gt"]:
            per_cls_fn[gt[gi][0]] += 1

        gt_dets = [Detection(cls_id=c, cls_name=names[c], conf=1.0, xyxy=xy) for c, xy in gt]
        pr_dets = [Detection(cls_id=c, cls_name=names[c], conf=cf, xyxy=xy) for c, cf, xy in preds]
        gt_bill = build_checkout(gt_dets, catalog, conf_main=0.5, img_size=(w, h))
        pr_bill = build_checkout(pr_dets, catalog, conf_main=conf_thresh, img_size=(w, h))

        gt_counts = Counter(names[c] for c, _ in gt)
        pr_counts = Counter(names[c] for c, _, _ in preds)
        is_exact = gt_counts == pr_counts
        if is_exact:
            exact_bills += 1

        abs_count_err += abs(len(gt) - len(preds))
        price_diff = abs(gt_bill.total - pr_bill.total)
        abs_price_err += price_diff

        if m["fp"] > 0 or m["fn"] > 0:
            reasons = classify_error_types(gt, preds, m, names)
            error_cases.append(
                {
                    "img_path": img_path,
                    "gt": gt,
                    "preds": preds,
                    "gt_total": gt_bill.total,
                    "pred_total": pr_bill.total,
                    "price_diff": price_diff,
                    "n_errors": m["fp"] + m["fn"],
                    "reasons": reasons,
                }
            )

    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    n_imgs = len(image_paths)
    exact_bill_acc = exact_bills / n_imgs
    count_mae = abs_count_err / n_imgs
    price_mae = abs_price_err / n_imgs
    avg_lat = sum(latencies_ms) / len(latencies_ms)

    # Save top error images for REPORT.md section 4
    errors_dir = ROOT / args.errors_dir
    if errors_dir.exists():
        for old in errors_dir.glob("error_*.png"):
            old.unlink()
    errors_dir.mkdir(parents=True, exist_ok=True)

    # Sort errors so we show impactful & diverse cases first
    error_cases.sort(key=lambda e: (e["price_diff"], e["n_errors"]), reverse=True)
    saved_errors: list[tuple[str, dict]] = []
    for idx, case in enumerate(error_cases[: args.max_error_images], start=1):
        out_img = errors_dir / f"error_{idx:02d}.png"
        save_error_comparison(
            img_path=case["img_path"],
            gt=case["gt"],
            preds=case["preds"],
            names=names,
            gt_total=case["gt_total"],
            pred_total=case["pred_total"],
            reasons=case["reasons"],
            out_path=out_img,
        )
        saved_errors.append((f"{args.errors_dir}/error_{idx:02d}.png", case))

    # Write reproducible test metrics log
    lines = [
        "=== KẾT QUẢ ĐO TRUNG THỰC TRÊN TẬP TEST (HELD-OUT) ===",
        f"Model: {args.model}",
        f"Ngưỡng confidence (chốt từ val): {conf_thresh:.2f}",
        f"Kích thước ảnh suy luận (imgsz): {args.imgsz}",
        f"Số ảnh test: {n_imgs}",
        f"Tổng vật thật (GT): {total_tp + total_fn}",
        "",
        f"Kết quả test: mAP50 = {map50:.4f}, mAP50-95 = {map50_95:.4f}",
        f"Kết quả app tại conf={conf_thresh:.2f} (IoU>=0.50):",
        f"  TP = {total_tp}, FP = {total_fp}, FN = {total_fn}",
        f"  Precision = {prec:.4f}",
        f"  Recall    = {rec:.4f}",
        f"  F1        = {f1:.4f}",
        f"  Exact Bill Accuracy = {exact_bill_acc:.4f} ({exact_bills}/{n_imgs} hóa đơn đúng 100%)",
        f"  Count MAE           = {count_mae:.4f} món/ảnh",
        f"  Bill Price MAE      = {price_mae:,.0f} VND/ảnh",
        f"  Latency trung bình  = {avg_lat:.1f} ms/ảnh",
        "",
        "=== CHI TIẾT THEO TỪNG LỚP (conf đã chốt) ===",
        f"{'Class':<18} {'TP':>4} {'FP':>4} {'FN':>4} {'Prec':>7} {'Rec':>7}",
    ]
    for cid, cname in sorted(names.items()):
        tp, fp, fn = per_cls_tp[cid], per_cls_fp[cid], per_cls_fn[cid]
        cp = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        cr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        lines.append(f"{cname:<18} {tp:>4} {fp:>4} {fn:>4} {cp:>7.3f} {cr:>7.3f}")

    lines.append("")
    lines.append(f"=== DANH SÁCH CA LỖI THẬT TRÊN TEST ({len(error_cases)} ảnh có lỗi) ===")
    for rel_img, case in saved_errors:
        lines.append(
            f"- {rel_img} | ảnh: {case['img_path'].name} | "
            f"Hóa đơn GT={format_vnd(case['gt_total'])} vs Pred={format_vnd(case['pred_total'])} | "
            f"{'; '.join(case['reasons'])}"
        )

    out_log = ROOT / args.out_log
    out_log.parent.mkdir(parents=True, exist_ok=True)
    report_text = "\n".join(lines) + "\n"
    out_log.write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"[SAVED] Log test: {out_log} | Đã xuất {len(saved_errors)} ảnh lỗi vào {errors_dir}")


if __name__ == "__main__":
    main()
