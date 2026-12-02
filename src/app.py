"""Web App POS Tính Tiền Nhanh Circle K (Streamlit).

Chạy từ gốc repo:
    streamlit run src/app.py
"""
from __future__ import annotations

import os
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "ck-pos-ultralytics"))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from pos_logic import (
    CheckoutResult,
    Detection,
    TemporalStabilizer,
    build_checkout,
    format_vnd,
    load_catalog,
    load_threshold,
)


MODEL_PATH = ROOT / "models" / "final.pt"
CONF_PATH = ROOT / "models" / "conf.txt"
CONF_REVIEW_PATH = ROOT / "models" / "conf_review.txt"
CATALOG_PATH = ROOT / "configs" / "ck_catalog.json"
SAMPLE_DIR = ROOT / "samples" if (ROOT / "samples").exists() else (ROOT / "dataset" / "images" / "test")


st.set_page_config(
    page_title="Circle K · Quick Checkout POS",
    page_icon="🛒",
    layout="wide",
)

# Custom Circle K POS styling
st.markdown(
    """
    <style>
    .ck-header {
        background: linear-gradient(90deg, #EE2E24 0%, #F58220 100%);
        padding: 16px 24px;
        border-radius: 12px;
        color: white;
        margin-bottom: 18px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .ck-header h1 { margin: 0; font-size: 1.75rem; color: white; }
    .ck-header p { margin: 4px 0 0 0; opacity: 0.92; font-size: 0.95rem; }
    .ck-badge {
        background: rgba(255,255,255,0.2);
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .receipt-box {
        background: #ffffff;
        border: 2px solid #f0f0f0;
        border-top: 6px solid #EE2E24;
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.06);
    }
    .receipt-total {
        font-size: 1.8rem;
        font-weight: 800;
        color: #EE2E24;
        text-align: right;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_yolo_model(path: str) -> YOLO:
    return YOLO(path)


def draw_pos_overlay(
    image: Image.Image,
    checkout: CheckoutResult,
    catalog: dict,
    roi_norm: tuple[float, float, float, float] | None = None,
) -> Image.Image:
    im = image.convert("RGB").copy()
    draw = ImageDraw.Draw(im)
    w, h = im.size
    products = catalog.get("products", {})

    # Optional tray ROI rectangle
    if roi_norm is not None:
        rx1, ry1, rx2, ry2 = roi_norm
        draw.rectangle(
            [rx1 * w, ry1 * h, rx2 * w, ry2 * h],
            outline="#1976D2",
            width=max(2, int(min(w, h) * 0.005)),
        )
        draw.text((rx1 * w + 8, ry1 * h + 6), "VUNG KHAY THANH TOAN (ROI)", fill="#1976D2")

    line_w = max(2, int(min(w, h) * 0.006))

    # Confirmed detections (green)
    for det in checkout.confirmed:
        x1, y1, x2, y2 = det.xyxy
        info = products.get(det.cls_name, {})
        price_str = format_vnd(int(info.get("price_vnd", 0)))
        label = f"{det.cls_name} ({det.conf:.2f}) · {price_str}"
        draw.rectangle([x1, y1, x2, y2], outline="#2E7D32", width=line_w)
        tb = draw.textbbox((x1, max(0, y1 - 20)), label)
        draw.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 4, tb[3] + 2], fill="#2E7D32")
        draw.text((tb[0] + 1, tb[1]), label, fill="white")

    # Uncertain detections needing cashier check (amber)
    for det in checkout.review_needed:
        x1, y1, x2, y2 = det.xyxy
        label = f"[KIEM TRA] {det.cls_name} ({det.conf:.2f})"
        draw.rectangle([x1, y1, x2, y2], outline="#F57C00", width=line_w)
        tb = draw.textbbox((x1, max(0, y1 - 20)), label)
        draw.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 4, tb[3] + 2], fill="#F57C00")
        draw.text((tb[0] + 1, tb[1]), label, fill="white")

    # Ignored outside ROI (gray)
    for det in checkout.ignored_outside_roi:
        x1, y1, x2, y2 = det.xyxy
        draw.rectangle([x1, y1, x2, y2], outline="#9E9E9E", width=2)

    return im


def run_inference(model: YOLO, image: Image.Image, min_conf: float, imgsz: int = 512) -> tuple[list[Detection], float]:
    t0 = time.perf_counter()
    res = model.predict(image, conf=min_conf, imgsz=imgsz, verbose=False)[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    names = model.names
    dets: list[Detection] = []
    if res.boxes is not None and len(res.boxes) > 0:
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            dets.append(
                Detection(
                    cls_id=cls_id,
                    cls_name=str(names[cls_id]),
                    conf=conf,
                    xyxy=(x1, y1, x2, y2),
                )
            )
    return dets, latency_ms


def render_receipt(checkout: CheckoutResult, latency_ms: float) -> None:
    st.markdown('<div class="receipt-box">', unsafe_allow_html=True)
    st.markdown("### 🧾 HÓA ĐƠN CIRCLE K")
    st.caption(f"Tốc độ nhận diện: `{latency_ms:.1f} ms` · Tự động áp dụng ưu đãi Combo")

    if checkout.needs_cashier_check:
        st.warning(f"⚠️ {checkout.status_message}")
    elif checkout.items:
        st.success(f"✅ {checkout.status_message}")
    else:
        st.info("ℹ️ Đặt món ăn/nước uống lên quầy để tự động tính tiền.")

    if checkout.items:
        df = pd.DataFrame(
            [
                {
                    "Sản phẩm": it.display_name,
                    "SL": it.qty,
                    "Đơn giá": format_vnd(it.unit_price),
                    "Thành tiền": format_vnd(it.line_total),
                }
                for it in checkout.items
            ]
        )
        st.dataframe(df, width="stretch", hide_index=True)

        st.divider()
        c1, c2 = st.columns(2)
        c1.write("**Tạm tính:**")
        c2.markdown(f"<div style='text-align:right'>{format_vnd(checkout.subtotal)}</div>", unsafe_allow_html=True)

        if checkout.combo_count > 0:
            c1.write(f"**🎁 Ưu đãi Combo ({checkout.combo_count}x Ăn + Uống):**")
            c2.markdown(
                f"<div style='text-align:right;color:#2E7D32;font-weight:700'>-{format_vnd(checkout.combo_discount)}</div>",
                unsafe_allow_html=True,
            )

        st.markdown(f"<div class='receipt-total'>TỔNG: {format_vnd(checkout.total)}</div>", unsafe_allow_html=True)

        if st.button("💳 Xác nhận thanh toán & In hóa đơn", type="primary", width="stretch"):
            st.session_state.setdefault("orders", []).append(
                {
                    "Thời gian": time.strftime("%H:%M:%S"),
                    "Số món": sum(i.qty for i in checkout.items),
                    "Combo": checkout.combo_count,
                    "Tổng tiền": format_vnd(checkout.total),
                    "Trạng thái": "Cần kiểm tra" if checkout.needs_cashier_check else "Đã thanh toán",
                }
            )
            st.toast(f"Đã ghi nhận hóa đơn {format_vnd(checkout.total)}!", icon="✅")

    if checkout.review_needed:
        with st.expander("Chi tiết vật cần thu ngân kiểm tra thủ công", expanded=True):
            for det in checkout.review_needed:
                st.write(f"- `{det.cls_name}` · confidence = `{det.conf:.2f}`")

    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    st.markdown(
        """
        <div class="ck-header">
            <div>
                <h1>🛒 CIRCLE K · QUICK CHECKOUT POS</h1>
                <p>Hệ thống nhận diện đồ ăn &amp; thức uống tự động tính tiền tại quầy (2D Perception Vision App)</p>
            </div>
            <div class="ck-badge">AI Vision POS</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.error(f"Chưa tìm thấy trọng số model tại `{MODEL_PATH}`. Hãy chạy `python src/train.py` trước.")
        st.stop()
    if not CATALOG_PATH.exists():
        st.error(f"Chưa tìm thấy bảng giá tại `{CATALOG_PATH}`.")
        st.stop()

    catalog = load_catalog(CATALOG_PATH)
    default_conf = load_threshold(CONF_PATH, default=0.45)
    default_review = load_threshold(CONF_REVIEW_PATH, default=max(0.15, round(default_conf - 0.15, 2)))
    model = load_yolo_model(str(MODEL_PATH))

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Cấu hình Quầy POS")
        st.caption(f"Model: `{MODEL_PATH.name}` · Ngưỡng chốt từ val: `{default_conf:.2f}`")
        conf_main = st.slider("Ngưỡng xác nhận tính tiền (conf)", 0.15, 0.90, float(default_conf), 0.05)
        conf_review = st.slider(
            "Ngưỡng cảnh báo thu ngân kiểm tra",
            0.10,
            max(0.10, round(conf_main - 0.05, 2)),
            min(float(default_review), max(0.10, round(conf_main - 0.05, 2))),
            0.05,
        )
        use_roi = st.checkbox("Bật vùng khay thanh toán (ROI trung tâm)", value=False)
        roi_norm = (0.08, 0.08, 0.92, 0.92) if use_roi else None

        st.divider()
        st.subheader("📋 Bảng giá Circle K")
        price_rows = [
            {
                "Món": info["display_name"],
                "Nhóm": "Đồ uống" if info["category"] == "drink" else "Đồ ăn",
                "Giá": format_vnd(int(info["price_vnd"])),
            }
            for _k, info in catalog.get("products", {}).items()
        ]
        st.dataframe(pd.DataFrame(price_rows), width="stretch", hide_index=True)
        st.caption(f"🎁 Combo: 1 Đồ ăn + 1 Đồ uống giảm {format_vnd(int(catalog['combo']['discount_vnd']))}.")

    tab_img, tab_cam, tab_vid = st.tabs(
        ["📷 Quét Ảnh Quầy", "🎥 Chụp Webcam Quầy", "🎞️ Video Quầy (Chống nhấp nháy)"]
    )

    with tab_img:
        col_src1, col_src2 = st.columns([2, 1])
        uploaded = col_src1.file_uploader("Tải ảnh khay đồ tại quầy", type=["jpg", "jpeg", "png", "webp"])
        sample_imgs = sorted(SAMPLE_DIR.glob("*.*")) if SAMPLE_DIR.exists() else []
        sample_choice = col_src2.selectbox(
            "Hoặc chọn nhanh ảnh test mẫu:",
            ["-- Chọn ảnh mẫu --"] + [p.name for p in sample_imgs[:25]],
        )

        img: Image.Image | None = None
        if uploaded is not None:
            img = Image.open(uploaded).convert("RGB")
        elif sample_choice != "-- Chọn ảnh mẫu --":
            img = Image.open(SAMPLE_DIR / sample_choice).convert("RGB")

        if img is not None:
            dets, lat_ms = run_inference(model, img, min_conf=conf_review)
            checkout = build_checkout(
                dets,
                catalog=catalog,
                conf_main=conf_main,
                conf_review=conf_review,
                img_size=img.size,
                roi_norm=roi_norm,
            )
            annotated = draw_pos_overlay(img, checkout, catalog, roi_norm=roi_norm)

            c_left, c_right = st.columns([1.35, 1])
            with c_left:
                st.image(annotated, caption="Khay thanh toán đã nhận diện", width="stretch")
            with c_right:
                render_receipt(checkout, lat_ms)

    with tab_cam:
        cam_photo = st.camera_input("Đưa món ăn/nước uống trước camera quầy Circle K rồi bấm chụp")
        if cam_photo is not None:
            img = Image.open(cam_photo).convert("RGB")
            dets, lat_ms = run_inference(model, img, min_conf=conf_review)
            checkout = build_checkout(
                dets,
                catalog=catalog,
                conf_main=conf_main,
                conf_review=conf_review,
                img_size=img.size,
                roi_norm=roi_norm,
            )
            annotated = draw_pos_overlay(img, checkout, catalog, roi_norm=roi_norm)
            c_left, c_right = st.columns([1.35, 1])
            with c_left:
                st.image(annotated, caption="Ảnh chụp từ Webcam quầy", width="stretch")
            with c_right:
                render_receipt(checkout, lat_ms)

    with tab_vid:
        st.caption(
            "Chế độ chống nhấp nháy theo thời gian: tính trung vị số lượng món qua cửa sổ frame "
            "và chỉ khóa hóa đơn khi ổn định N frame liên tiếp."
        )
        c_n1, c_n2 = st.columns(2)
        window_size = c_n1.slider("Cửa sổ trung vị (frames)", 3, 15, 7, 2)
        stable_n = c_n2.slider("Số frame ổn định để chốt đơn (N)", 2, 10, 4, 1)
        vid_file = st.file_uploader("Tải video ngắn quầy thu ngân (.mp4, .mov)", type=["mp4", "mov", "avi"])
        if vid_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(vid_file.read())
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            stabilizer = TemporalStabilizer(window=window_size, stable_frames=stable_n)
            frame_placeholder = st.empty()
            status_placeholder = st.empty()
            frame_idx = 0
            last_checkout = CheckoutResult()
            last_lat = 0.0

            while cap.isOpened() and frame_idx < 120:
                ret, frame_bgr = cap.read()
                if not ret:
                    break
                frame_idx += 1
                if frame_idx % 3 != 0:
                    continue
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_im = Image.fromarray(frame_rgb)
                dets, last_lat = run_inference(model, pil_im, min_conf=conf_review)
                last_checkout = build_checkout(
                    dets, catalog, conf_main=conf_main, conf_review=conf_review, img_size=pil_im.size, roi_norm=roi_norm
                )
                counts = Counter(d.cls_name for d in last_checkout.confirmed)
                smoothed, locked, streak = stabilizer.update(counts)
                annotated = draw_pos_overlay(pil_im, last_checkout, catalog, roi_norm=roi_norm)
                frame_placeholder.image(annotated, width="stretch")
                if locked:
                    status_placeholder.success(
                        f"🔒 Đã chốt hóa đơn ổn định ({streak}/{stable_n} frame): {dict(smoothed)}"
                    )
                    break
                else:
                    status_placeholder.info(
                        f"⏳ Đang ổn định giỏ hàng ({streak}/{stable_n} frame): {dict(smoothed)}"
                    )
            cap.release()
            render_receipt(last_checkout, last_lat)

    # Order history footer
    if st.session_state.get("orders"):
        st.divider()
        st.subheader("🗂️ Lịch sử giao dịch trong ca")
        st.dataframe(pd.DataFrame(st.session_state["orders"]), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
