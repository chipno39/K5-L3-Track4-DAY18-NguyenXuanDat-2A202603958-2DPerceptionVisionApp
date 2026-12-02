"""Tạo demo trực quan (docs/demo.gif và các ảnh chú thích trong docs/demo/)
minh họa 4 tình huống thật của App POS Circle K:
1. Ca đúng (đơn giản)
2. Ca đúng nhiều món + tự động áp ưu đãi Combo (-5.000đ)
3. Ca khó (có sản phẩm độ tin cậy sát ngưỡng -> bật cảnh báo thu ngân kiểm tra)
4. Ca sai thật trên tập test (giải thích minh bạch theo guide)

Cách chạy:
    python src/make_demo.py
"""
from __future__ import annotations

import os
import textwrap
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
    CheckoutResult,
    Detection,
    build_checkout,
    format_vnd,
    load_catalog,
    load_threshold,
    match_predictions,
)
from tune_val import load_yolo_gt


IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def render_pos_card(
    img_path: Path,
    checkout: CheckoutResult,
    gt_total: int,
    title: str,
    subtitle: str,
    catalog: dict,
    out_png: Path,
) -> Path:
    im = Image.open(img_path).convert("RGB")
    products = catalog["products"]

    fig = plt.figure(figsize=(11.2, 5.4), dpi=115, facecolor="#FAFAFA")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.08)

    # Banner header
    fig.text(
        0.02,
        0.955,
        f"CIRCLE K · QUICK CHECKOUT POS  |  {title}",
        fontsize=12.5,
        fontweight="bold",
        color="white",
        bbox=dict(facecolor="#EE2E24", edgecolor="none", pad=6),
    )
    fig.text(0.02, 0.895, subtitle, fontsize=9.5, color="#333333")

    # Left: Annotated checkout image
    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.imshow(im)
    ax_img.axis("off")

    for det in checkout.confirmed:
        x1, y1, x2, y2 = det.xyxy
        p_vnd = format_vnd(int(products.get(det.cls_name, {}).get("price_vnd", 0)))
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.2, edgecolor="#2E7D32", facecolor="none")
        ax_img.add_patch(rect)
        ax_img.text(
            x1,
            max(12, y1 - 4),
            f"{det.cls_name} {det.conf:.2f} · {p_vnd}",
            color="white",
            fontsize=8,
            fontweight="bold",
            bbox=dict(facecolor="#2E7D32", alpha=0.88, pad=1.5, edgecolor="none"),
        )

    for det in checkout.review_needed:
        x1, y1, x2, y2 = det.xyxy
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=2.2, linestyle="--", edgecolor="#F57C00", facecolor="none"
        )
        ax_img.add_patch(rect)
        ax_img.text(
            x1,
            max(12, y1 - 4),
            f"[CHECK] {det.cls_name} {det.conf:.2f}",
            color="white",
            fontsize=8,
            fontweight="bold",
            bbox=dict(facecolor="#F57C00", alpha=0.9, pad=1.5, edgecolor="none"),
        )

    # Right: Receipt card
    ax_rec = fig.add_subplot(gs[0, 1])
    ax_rec.set_facecolor("white")
    ax_rec.set_xticks([])
    ax_rec.set_yticks([])
    for spine in ax_rec.spines.values():
        spine.set_edgecolor("#DDDDDD")
        spine.set_linewidth(1.5)

    y = 0.93
    ax_rec.text(0.06, y, "HÓA ĐƠN CIRCLE K", fontsize=12, fontweight="bold", color="#EE2E24", transform=ax_rec.transAxes)
    y -= 0.07
    status_color = "#E65100" if checkout.needs_cashier_check else "#2E7D32"
    wrapped_status = "\n".join(textwrap.wrap(checkout.status_message, width=38))
    ax_rec.text(
        0.06,
        y,
        wrapped_status,
        fontsize=8.8,
        fontweight="bold",
        color=status_color,
        va="top",
        transform=ax_rec.transAxes,
    )
    y -= 0.13

    ax_rec.plot([0.05, 0.95], [y, y], color="#EEEEEE", lw=1.5, transform=ax_rec.transAxes)
    y -= 0.05

    if checkout.items:
        ax_rec.text(0.06, y, "Sản phẩm", fontsize=8.5, fontweight="bold", color="#555", transform=ax_rec.transAxes)
        ax_rec.text(0.60, y, "SL", fontsize=8.5, fontweight="bold", color="#555", transform=ax_rec.transAxes)
        ax_rec.text(0.94, y, "Thành tiền", fontsize=8.5, fontweight="bold", color="#555", ha="right", transform=ax_rec.transAxes)
        y -= 0.06
        for it in checkout.items[:6]:
            ax_rec.text(0.06, y, it.display_name[:24], fontsize=8.5, color="#222", transform=ax_rec.transAxes)
            ax_rec.text(0.62, y, str(it.qty), fontsize=8.5, color="#222", transform=ax_rec.transAxes)
            ax_rec.text(0.94, y, format_vnd(it.line_total), fontsize=8.5, color="#222", ha="right", transform=ax_rec.transAxes)
            y -= 0.065
    else:
        ax_rec.text(0.06, y, "(Không phát hiện sản phẩm)", fontsize=9, color="#777", transform=ax_rec.transAxes)
        y -= 0.07

    y = min(y, 0.34)
    ax_rec.plot([0.05, 0.95], [y, y], color="#DDDDDD", lw=1.2, transform=ax_rec.transAxes)
    y -= 0.065
    ax_rec.text(0.06, y, "Tạm tính:", fontsize=9, color="#333", transform=ax_rec.transAxes)
    ax_rec.text(0.94, y, format_vnd(checkout.subtotal), fontsize=9, ha="right", color="#333", transform=ax_rec.transAxes)
    y -= 0.065
    if checkout.combo_count > 0:
        ax_rec.text(0.06, y, f"Combo ({checkout.combo_count}x Ăn+Uống):", fontsize=9, color="#2E7D32", fontweight="bold", transform=ax_rec.transAxes)
        ax_rec.text(0.94, y, f"-{format_vnd(checkout.combo_discount)}", fontsize=9, ha="right", color="#2E7D32", fontweight="bold", transform=ax_rec.transAxes)
        y -= 0.07
    ax_rec.text(0.06, y, "TỔNG THANH TOÁN:", fontsize=10.5, fontweight="bold", color="#EE2E24", transform=ax_rec.transAxes)
    ax_rec.text(0.94, y, format_vnd(checkout.total), fontsize=12.5, fontweight="bold", color="#EE2E24", ha="right", transform=ax_rec.transAxes)
    y -= 0.075
    ax_rec.text(
        0.06,
        max(0.03, y),
        f"Đối chiếu thực tế (GT): {format_vnd(gt_total)} · Ảnh: {img_path.name}",
        fontsize=7.8,
        color="#666666",
        transform=ax_rec.transAxes,
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.04)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def main() -> None:
    cfg = yaml.safe_load((ROOT / "dataset" / "data.yaml").read_text(encoding="utf-8"))
    names = {int(k): str(v) for k, v in cfg["names"].items()}
    catalog = load_catalog(ROOT / "configs" / "ck_catalog.json")
    conf_main = load_threshold(ROOT / "models" / "conf.txt", default=0.45)
    conf_review = load_threshold(ROOT / "models" / "conf_review.txt", default=max(0.15, round(conf_main - 0.15, 2)))
    model = YOLO(str(ROOT / "models" / "final.pt"))

    test_img_dir = ROOT / "dataset" / "images" / "test"
    test_lbl_dir = ROOT / "dataset" / "labels" / "test"
    imgs = sorted(p for p in test_img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)

    analyzed = []
    for p in imgs:
        with Image.open(p) as im:
            w, h = im.size
        gt = load_yolo_gt(test_lbl_dir / f"{p.stem}.txt", w, h)
        res = model.predict(str(p), conf=conf_review, imgsz=512, verbose=False)[0]
        dets = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b in res.boxes:
                cid = int(b.cls[0].item())
                cf = float(b.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                dets.append(Detection(cid, names[cid], cf, (x1, y1, x2, y2)))
        co = build_checkout(dets, catalog, conf_main=conf_main, conf_review=conf_review, img_size=(w, h))
        gt_bill = build_checkout(
            [Detection(c, names[c], 1.0, xy) for c, xy in gt], catalog, conf_main=0.5, img_size=(w, h)
        )
        m = match_predictions(gt, [(d.cls_id, d.conf, d.xyxy) for d in co.confirmed], iou_thresh=0.5)
        is_exact = m["fp"] == 0 and m["fn"] == 0 and len(gt) > 0
        analyzed.append({"path": p, "co": co, "gt_total": gt_bill.total, "gt_n": len(gt), "m": m, "exact": is_exact})

    # Pick 4 representative demo slides:
    # 1) Correct multi-item with Combo discount
    case_combo = next((x for x in analyzed if x["exact"] and x["co"].combo_count > 0), None)
    # 2) Correct single/real photo
    case_simple = next((x for x in analyzed if x["exact"] and x["path"].name.startswith("pub_")), None)
    if case_simple is None:
        case_simple = next((x for x in analyzed if x["exact"] and x is not case_combo), analyzed[0])
    # 3) Hard case with cashier review alert
    case_hard = next((x for x in analyzed if x["co"].needs_cashier_check and x not in (case_combo, case_simple)), None)
    # 4) Real failure case on test
    case_err = next((x for x in analyzed if not x["exact"] and x["gt_n"] > 0 and x not in (case_combo, case_simple, case_hard)), None)

    slides_spec = []
    if case_simple:
        slides_spec.append((case_simple, "1/4 · Ca đúng (Ảnh thật)", "Nhận diện nhanh món khách mang ra quầy và xuất hóa đơn tự động."))
    if case_combo:
        slides_spec.append((case_combo, "2/4 · Ca nhiều món + Ưu đãi Combo", "Đếm nhiều món trên khay Circle K và tự động trừ 5.000đ cho mỗi Combo Ăn + Uống."))
    if case_hard:
        slides_spec.append((case_hard, "3/4 · Ca khó (Cảnh báo thu ngân)", "Vật nằm trong vùng confidence sát ngưỡng được gắn nhãn cam để thu ngân xác nhận tay."))
    if case_err:
        slides_spec.append((case_err, "4/4 · Ca sai thật trên tập Test", "Minh họa trung thực giới hạn model khi gặp góc chụp/ánh sáng lạ, phân tích chi tiết ở mục 4."))

    demo_dir = ROOT / "docs" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: list[Path] = []
    for idx, (case, title, sub) in enumerate(slides_spec, start=1):
        out_p = demo_dir / f"demo_0{idx}.png"
        render_pos_card(case["path"], case["co"], case["gt_total"], title, sub, catalog, out_p)
        frame_paths.append(out_p)
        print(f"[SAVED] {out_p}")

    # Combine into compact animated docs/demo.gif (2.8s per slide)
    if frame_paths:
        pil_frames = [Image.open(p).convert("P", palette=Image.Palette.ADAPTIVE) for p in frame_paths]
        gif_path = ROOT / "docs" / "demo.gif"
        pil_frames[0].save(
            gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=2800,
            loop=0,
            optimize=True,
        )
        print(f"[SAVED] {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
