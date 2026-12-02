"""Train / fine-tune mô hình YOLO cho bài toán nhận diện món hàng Circle K.

Cách chạy (từ gốc repo):
    python src/train.py --data dataset/data.yaml --weights yolo11n.pt --epochs 40 --imgsz 640
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from ultralytics import YOLO


def plot_training_curves(csv_path: Path, out_png: Path) -> None:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"] if "epoch" in df.columns else range(1, len(df) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)

    # Loss subplot
    ax = axes[0]
    for col, label in [
        ("train/box_loss", "train box_loss"),
        ("val/box_loss", "val box_loss"),
        ("train/cls_loss", "train cls_loss"),
        ("val/cls_loss", "val cls_loss"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], label=label, linewidth=1.8)
    ax.set_title("Đường cong Loss (Train vs Val)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Metrics subplot
    ax = axes[1]
    for col, label in [
        ("metrics/mAP50(B)", "val mAP50"),
        ("metrics/mAP50-95(B)", "val mAP50-95"),
        ("metrics/precision(B)", "val Precision"),
        ("metrics/recall(B)", "val Recall"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], label=label, linewidth=1.8)
    ax.set_title("Chỉ số trên tập Validation theo Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO for CK Quick Checkout")
    parser.add_argument("--data", type=str, default="dataset/data.yaml")
    parser.add_argument("--weights", type=str, default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", type=str, default="ck-pos")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-model", type=str, default="models/final.pt")
    parser.add_argument("--out-log", type=str, default="docs/train-log.csv")
    args = parser.parse_args()

    data_path = (ROOT / args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Không thấy file data.yaml: {data_path}")

    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"

    print(f"[INFO] Device: {device} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    t0 = time.time()
    model = YOLO(args.weights)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=0,
        seed=args.seed,
        project=str((ROOT / "runs" / "detect").resolve()),
        name=args.name,
        exist_ok=True,
        patience=15,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=10.0,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.8,
        verbose=True,
    )
    elapsed = time.time() - t0
    save_dir = Path(model.trainer.save_dir)
    print(f"[DONE] Train hoàn tất sau {elapsed:.1f}s. Thư mục log: {save_dir}")

    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"

    out_model = ROOT / args.out_model
    out_model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_model)
    print(f"[SAVED] Trọng số tốt nhất (theo val): {out_model} ({out_model.stat().st_size / 1e6:.2f} MB)")

    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        out_log = ROOT / args.out_log
        out_log.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(results_csv, out_log)
        print(f"[SAVED] Log huấn luyện: {out_log}")
        plot_training_curves(out_log, ROOT / "docs" / "train-curves.png")
        print(f"[SAVED] Biểu đồ train: {ROOT / 'docs' / 'train-curves.png'}")


if __name__ == "__main__":
    main()
