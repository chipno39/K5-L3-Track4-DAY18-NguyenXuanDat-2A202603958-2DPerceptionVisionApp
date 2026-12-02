"""Logic nghiệp vụ POS tính tiền nhanh cho cửa hàng tiện lợi Circle K.

Bao gồm:
- Đọc bảng giá sản phẩm & luật combo từ configs/ck_catalog.json
- Lọc dự đoán theo vùng quầy (ROI) và chia 2 ngưỡng: xác nhận tự động vs cần thu ngân kiểm tra
- Đếm món, tính tiền, áp dụng ưu đãi combo (1 đồ ăn + 1 đồ uống giảm 5.000đ)
- Chống nhấp nháy theo thời gian (TemporalStabilizer) cho chế độ webcam/video
- Tính chỉ số đánh giá (Precision, Recall, F1, Exact Bill Accuracy, Count MAE, Price MAE)
"""
from __future__ import annotations

import json
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    xyxy: tuple[float, float, float, float]  # pixel coords (x1, y1, x2, y2)


@dataclass
class BillItem:
    cls_name: str
    display_name: str
    category: str
    qty: int
    unit_price: int
    line_total: int


@dataclass
class CheckoutResult:
    confirmed: list[Detection] = field(default_factory=list)
    review_needed: list[Detection] = field(default_factory=list)
    ignored_outside_roi: list[Detection] = field(default_factory=list)
    items: list[BillItem] = field(default_factory=list)
    subtotal: int = 0
    combo_count: int = 0
    combo_discount: int = 0
    total: int = 0
    needs_cashier_check: bool = False
    status_message: str = "Chưa phát hiện sản phẩm trên quầy"


def load_catalog(path: str | Path = "configs/ck_catalog.json") -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_threshold(path: str | Path = "models/conf.txt", default: float = 0.45) -> float:
    p = Path(path)
    if p.exists():
        text = p.read_text(encoding="utf-8").strip()
        if text:
            return float(text.splitlines()[0].strip())
    return default


def format_vnd(amount: int) -> str:
    return f"{amount:,}đ".replace(",", ".")


def is_in_roi(
    xyxy: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    roi_norm: tuple[float, float, float, float] | None,
) -> bool:
    """Kiểm tra tâm bounding box có nằm trong vùng khay thanh toán ROI hay không."""
    if roi_norm is None or img_w <= 0 or img_h <= 0:
        return True
    x1, y1, x2, y2 = xyxy
    cx = ((x1 + x2) / 2.0) / img_w
    cy = ((y1 + y2) / 2.0) / img_h
    rx1, ry1, rx2, ry2 = roi_norm
    return rx1 <= cx <= rx2 and ry1 <= cy <= ry2


def build_checkout(
    detections: list[Detection],
    catalog: dict[str, Any],
    conf_main: float = 0.45,
    conf_review: float | None = None,
    img_size: tuple[int, int] | None = None,
    roi_norm: tuple[float, float, float, float] | None = None,
) -> CheckoutResult:
    """Biến danh sách box từ model thành hóa đơn Circle K + trạng thái kiểm tra."""
    if conf_review is None:
        conf_review = max(0.15, round(conf_main - 0.15, 2))

    products: dict[str, dict[str, Any]] = catalog.get("products", {})
    combo_cfg: dict[str, Any] = catalog.get("combo", {"enabled": True, "discount_vnd": 5000})

    confirmed: list[Detection] = []
    review_needed: list[Detection] = []
    ignored: list[Detection] = []

    img_w, img_h = img_size if img_size else (0, 0)

    for det in detections:
        if roi_norm is not None and img_size is not None:
            if not is_in_roi(det.xyxy, img_w, img_h, roi_norm):
                ignored.append(det)
                continue
        if det.conf >= conf_main:
            confirmed.append(det)
        elif det.conf >= conf_review:
            review_needed.append(det)

    counts = Counter(det.cls_name for det in confirmed)
    bill_items: list[BillItem] = []
    food_qty = 0
    drink_qty = 0
    subtotal = 0

    for cls_name, qty in sorted(counts.items()):
        info = products.get(
            cls_name,
            {"display_name": cls_name, "price_vnd": 20000, "category": "food"},
        )
        unit_price = int(info["price_vnd"])
        line_total = unit_price * qty
        category = str(info.get("category", "food"))
        bill_items.append(
            BillItem(
                cls_name=cls_name,
                display_name=str(info.get("display_name", cls_name)),
                category=category,
                qty=qty,
                unit_price=unit_price,
                line_total=line_total,
            )
        )
        subtotal += line_total
        if category == "food":
            food_qty += qty
        elif category == "drink":
            drink_qty += qty

    combo_count = 0
    combo_discount = 0
    if combo_cfg.get("enabled", True):
        combo_count = min(food_qty, drink_qty)
        combo_discount = combo_count * int(combo_cfg.get("discount_vnd", 5000))

    total = max(0, subtotal - combo_discount)
    needs_check = len(review_needed) > 0

    if not bill_items and not review_needed:
        msg = "Chưa phát hiện sản phẩm trên quầy"
    elif needs_check:
        msg = (
            f"Cần thu ngân xác nhận {len(review_needed)} vật có độ tin cậy "
            f"sát ngưỡng ({conf_review:.2f}–{conf_main:.2f})"
        )
    else:
        total_qty = sum(it.qty for it in bill_items)
        msg = f"Sẵn sàng thanh toán · {total_qty} sản phẩm · {format_vnd(total)}"

    return CheckoutResult(
        confirmed=confirmed,
        review_needed=review_needed,
        ignored_outside_roi=ignored,
        items=bill_items,
        subtotal=subtotal,
        combo_count=combo_count,
        combo_discount=combo_discount,
        total=total,
        needs_cashier_check=needs_check,
        status_message=msg,
    )


class TemporalStabilizer:
    """Chống nhấp nháy số lượng món trên luồng webcam/video.

    - Dùng trung vị (median) số lượng từng món trong cửa sổ `window` frame gần nhất.
    - Chỉ khóa trạng thái 'ổn định' khi giỏ hàng giữ nguyên `stable_frames` frame liên tiếp.
    """

    def __init__(self, window: int = 7, stable_frames: int = 4) -> None:
        self.window = max(1, window)
        self.stable_frames = max(1, stable_frames)
        self.history: deque[Counter[str]] = deque(maxlen=self.window)
        self.last_stable_cart: dict[str, int] = {}
        self.streak: int = 0
        self.is_locked: bool = False

    def reset(self) -> None:
        self.history.clear()
        self.last_stable_cart = {}
        self.streak = 0
        self.is_locked = False

    def update(self, frame_counts: Counter[str]) -> tuple[dict[str, int], bool, int]:
        self.history.append(Counter(frame_counts))
        all_classes = sorted({c for h in self.history for c in h.keys()})
        smoothed: dict[str, int] = {}
        for cls_name in all_classes:
            vals = sorted(h.get(cls_name, 0) for h in self.history)
            median_val = vals[len(vals) // 2]
            if median_val > 0:
                smoothed[cls_name] = median_val

        if smoothed == self.last_stable_cart and len(smoothed) > 0:
            self.streak += 1
        elif smoothed != self.last_stable_cart:
            self.last_stable_cart = smoothed
            self.streak = 1 if smoothed else 0

        self.is_locked = self.streak >= self.stable_frames and len(smoothed) > 0
        return smoothed, self.is_locked, self.streak


def box_iou_xyxy(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def match_predictions(
    gt_boxes: list[tuple[int, tuple[float, float, float, float]]],
    pred_boxes: list[tuple[int, float, tuple[float, float, float, float]]],
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    """Ghép dự đoán với ground truth theo cùng class & IoU >= iou_thresh (greedy theo conf).

    Returns dict with tp, fp, fn, matched_pairs, unmatched_gt, unmatched_pred.
    """
    preds_sorted = sorted(
        enumerate(pred_boxes), key=lambda item: item[1][1], reverse=True
    )
    used_gt: set[int] = set()
    matched_pairs: list[tuple[int, int, float]] = []
    unmatched_pred: list[int] = []

    for p_idx, (p_cls, _p_conf, p_xyxy) in preds_sorted:
        best_iou = 0.0
        best_g_idx = -1
        for g_idx, (g_cls, g_xyxy) in enumerate(gt_boxes):
            if g_idx in used_gt or g_cls != p_cls:
                continue
            iou = box_iou_xyxy(p_xyxy, g_xyxy)
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_g_idx = g_idx
        if best_g_idx >= 0:
            used_gt.add(best_g_idx)
            matched_pairs.append((best_g_idx, p_idx, best_iou))
        else:
            unmatched_pred.append(p_idx)

    unmatched_gt = [i for i in range(len(gt_boxes)) if i not in used_gt]
    return {
        "tp": len(matched_pairs),
        "fp": len(unmatched_pred),
        "fn": len(unmatched_gt),
        "matched_pairs": matched_pairs,
        "unmatched_gt": unmatched_gt,
        "unmatched_pred": unmatched_pred,
    }
