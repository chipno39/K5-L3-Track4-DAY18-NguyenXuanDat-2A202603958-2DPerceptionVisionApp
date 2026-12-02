"""Chuẩn bị dữ liệu cho Circle K Quick Checkout (từ nguồn công khai + tổng hợp khay CK + ảnh tự chụp).

Tính năng chính:
1. Tải dataset công khai Matthijs/snacks (CC BY 2.0) & Matthijs/snacks-detection (CC BY 4.0)
   từ Hugging Face Hub và lọc đúng 6 món trong menu Circle K (`configs/ck_catalog.json`).
2. Chia train / val / test NGHIÊM NGẶT THEO TÁC GIẢ (AuthorProfileURL trong credits.csv)
   để chống rò rỉ dữ liệu cùng nguồn/buổi chụp.
3. Tạo thêm tập ảnh tổng hợp "Khay thanh toán nhiều món Circle K" (2–4 món/khay) và
   "Ảnh khó không thuộc menu (Hard Negatives)" tách biệt hoàn toàn theo từng split
   (vật cắt từ nguồn train chỉ ghép vào train; val chỉ vào val; test chỉ vào test).
4. Tự động gộp thêm ảnh người dùng tự chụp trong `raw_self/<ten_nguon>/` (nếu có),
   đặt nguyên thư mục nguồn vào một split để tránh rò rỉ.
5. Xuất `dataset/data.yaml`, `docs/dataset-summary.json`, `docs/label-check.png`
   và 10 ảnh mẫu kiểm thử nhanh vào `samples/` cho Web App Streamlit.

Cách chạy:
    python src/prepare_data.py --seed 42
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import yaml
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parent.parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def fetch_hf_file(repo_id: str, filename: str) -> Path:
    try:
        return Path(hf_hub_download(repo_id, filename, repo_type="dataset", local_files_only=True))
    except Exception:
        return Path(hf_hub_download(repo_id, filename, repo_type="dataset"))


def short_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()[:8]


def deduplicate_same_class_boxes(
    boxes: list[tuple[int, float, float, float, float]],
    iou_thresh: float = 0.70,
) -> tuple[list[tuple[int, float, float, float, float]], int]:
    """Loại bỏ các bounding box trùng lặp cùng lớp (IoU >= 0.70) thường gặp trong Open Images."""
    # Sort descending by area so we keep the cleaner outer box
    ordered = sorted(boxes, key=lambda b: b[3] * b[4], reverse=True)
    kept: list[tuple[int, float, float, float, float]] = []
    removed = 0
    for box in ordered:
        c1, cx1, cy1, w1, h1 = box
        ax1, ay1, ax2, ay2 = cx1 - w1 / 2.0, cy1 - h1 / 2.0, cx1 + w1 / 2.0, cy1 + h1 / 2.0
        is_dup = False
        for c2, cx2, cy2, w2, h2 in kept:
            if c1 != c2:
                continue
            bx1, by1, bx2, by2 = cx2 - w2 / 2.0, cy2 - h2 / 2.0, cx2 + w2 / 2.0, cy2 + h2 / 2.0
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = w1 * h1 + w2 * h2 - inter
            if union > 0 and (inter / union) >= iou_thresh:
                is_dup = True
                break
        if is_dup:
            removed += 1
        else:
            kept.append(box)
    return kept, removed


def load_catalog_mapping(catalog_path: Path) -> tuple[dict[str, int], dict[int, str], dict[str, int]]:
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    products = data["products"]
    ck_name_to_id: dict[str, int] = {}
    id_to_ck_name: dict[int, str] = {}
    src_class_to_id: dict[str, int] = {}
    for idx, (ck_name, info) in enumerate(products.items()):
        ck_name_to_id[ck_name] = idx
        id_to_ck_name[idx] = ck_name
        src_class_to_id[info["source_class"].strip().lower()] = idx
    return ck_name_to_id, id_to_ck_name, src_class_to_id


def make_counter_background(width: int, height: int, split: str, rng: random.Random) -> Image.Image:
    """Tạo bề mặt bàn/khay quầy Circle K khác nhau theo từng split để test gặp bối cảnh mới."""
    palettes = {
        "train": [
            (236, 232, 224),  # mặt quầy sáng kem
            (198, 174, 145),  # bàn gỗ nhạt
            (215, 220, 225),  # quầy xám sáng
            (242, 218, 198),  # khay cam nhạt
        ],
        "val": [
            (175, 185, 192),  # mặt quầy xanh xám mát
            (162, 138, 114),  # bàn gỗ trung tính
        ],
        "test": [
            (126, 130, 138),  # mặt quầy đá tối (mới hoàn toàn)
            (224, 206, 182),  # khay giấy kraft (mới hoàn toàn)
        ],
    }
    base = rng.choice(palettes[split])
    arr = np.zeros((height, width, 3), dtype=np.float32)
    for c in range(3):
        grad = np.linspace(-10, 10, height)[:, None]
        noise = np.random.default_rng(rng.randint(0, 10**9)).normal(0, 4.5, (height, width))
        arr[:, :, c] = np.clip(base[c] + grad + noise, 0, 255)
    im = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    # Vẽ viền khay thanh toán nhẹ
    draw = ImageDraw.Draw(im)
    margin = rng.randint(14, 28)
    border_col = tuple(max(0, v - 35) for v in base)
    draw.rectangle([margin, margin, width - margin, height - margin], outline=border_col, width=3)
    return im


def generate_checkout_trays(
    split: str,
    crops_by_cls: dict[int, list[Image.Image]],
    n_trays: int,
    out_img_dir: Path,
    out_lbl_dir: Path,
    rng: random.Random,
) -> list[tuple[Path, list[tuple[int, float, float, float, float]]]]:
    """Tổng hợp ảnh khay thanh toán nhiều món (2-4 món/khay) từ các vật cắt thuộc CÙNG split."""
    available_classes = [c for c, lst in crops_by_cls.items() if lst]
    if not available_classes:
        return []

    created = []
    W, H = 640, 480
    for idx in range(n_trays):
        bg = make_counter_background(W, H, split, rng)
        n_items = rng.randint(2, 4)
        # Đặt vào lưới 2x2 với jitter ngẫu nhiên để không chồng lấn mạnh
        slots = [
            (30, 30, 310, 235),
            (325, 30, 610, 235),
            (30, 245, 310, 450),
            (325, 245, 610, 450),
        ]
        rng.shuffle(slots)
        chosen_slots = slots[:n_items]
        yolo_labels: list[tuple[int, float, float, float, float]] = []

        for sx1, sy1, sx2, sy2 in chosen_slots:
            cls_id = rng.choice(available_classes)
            crop = rng.choice(crops_by_cls[cls_id]).copy()
            # Scale crop to fit slot nicely
            slot_w, slot_h = sx2 - sx1, sy2 - sy1
            scale = rng.uniform(0.62, 0.90)
            max_w = int(slot_w * scale)
            max_h = int(slot_h * scale)
            cw, ch = crop.size
            ratio = min(max_w / max(1, cw), max_h / max(1, ch))
            nw = max(48, int(cw * ratio))
            nh = max(48, int(ch * ratio))
            crop = crop.resize((nw, nh), Image.Resampling.BILINEAR)

            px = rng.randint(sx1, max(sx1, sx2 - nw))
            py = rng.randint(sy1, max(sy1, sy2 - nh))

            # Tạo bóng nhẹ dưới sản phẩm để hòa vào mặt quầy tự nhiên hơn
            shadow = Image.new("RGBA", (nw + 8, nh + 8), (0, 0, 0, 0))
            sdraw = ImageDraw.Draw(shadow)
            sdraw.rounded_rectangle([4, 4, nw + 4, nh + 4], radius=10, fill=(0, 0, 0, 55))
            shadow = shadow.filter(ImageFilter.GaussianBlur(3))
            bg_rgba = bg.convert("RGBA")
            bg_rgba.alpha_composite(shadow, (max(0, px - 2), max(0, py + 2)))
            bg = bg_rgba.convert("RGB")
            bg.paste(crop, (px, py))

            cx = (px + nw / 2.0) / W
            cy = (py + nh / 2.0) / H
            bw = nw / W
            bh = nh / H
            yolo_labels.append((cls_id, cx, cy, bw, bh))

        stem = f"cktray_{split}_{idx + 1:04d}"
        img_out = out_img_dir / f"{stem}.jpg"
        lbl_out = out_lbl_dir / f"{stem}.txt"
        bg.save(img_out, quality=90)
        lbl_out.write_text(
            "\n".join(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for c, cx, cy, bw, bh in yolo_labels) + "\n",
            encoding="utf-8",
        )
        created.append((img_out, yolo_labels))
    return created


def plot_label_check_grid(
    samples: list[tuple[Path, Path]],
    id_to_name: dict[int, str],
    out_png: Path,
) -> None:
    """Vẽ nhãn Ground Truth lên 9 ảnh mẫu để kiểm tra định dạng YOLO bằng mắt."""
    chosen = samples[:9]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), dpi=120)
    for ax, (img_p, lbl_p) in zip(axes.flat, chosen):
        im = Image.open(img_p).convert("RGB")
        w, h = im.size
        ax.imshow(im)
        ax.set_title(img_p.name, fontsize=8)
        ax.axis("off")
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                c = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
                x1 = (cx - bw / 2.0) * w
                y1 = (cy - bh / 2.0) * h
                rect = patches.Rectangle((x1, y1), bw * w, bh * h, linewidth=1.8, edgecolor="#00E676", facecolor="none")
                ax.add_patch(rect)
                ax.text(
                    x1,
                    max(10, y1 - 3),
                    id_to_name[c],
                    color="black",
                    fontsize=7,
                    fontweight="bold",
                    bbox=dict(facecolor="#00E676", alpha=0.85, pad=1, edgecolor="none"),
                )
    for ax in axes.flat[len(chosen):]:
        ax.axis("off")
    fig.suptitle("Kiểm tra nhãn Ground Truth (YOLO format) trên ảnh đã chuẩn hóa", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare source-split Circle K dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-class", type=int, default=160, help="Giới hạn ảnh công khai tối đa mỗi lớp")
    parser.add_argument("--trays-train", type=int, default=180)
    parser.add_argument("--trays-val", type=int, default=40)
    parser.add_argument("--trays-test", type=int, default=40)
    parser.add_argument("--neg-train", type=int, default=24)
    parser.add_argument("--neg-val", type=int, default=8)
    parser.add_argument("--neg-test", type=int, default=8)
    parser.add_argument("--out-dir", type=str, default="dataset")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    ck_name_to_id, id_to_ck_name, src_class_to_id = load_catalog_mapping(ROOT / "configs" / "ck_catalog.json")

    print("[1/6] Tải / đọc cache Matthijs/snacks & Matthijs/snacks-detection từ Hugging Face Hub...")
    csv_paths = [
        fetch_hf_file("Matthijs/snacks-detection", fn)
        for fn in ("data/train.csv", "data/val.csv", "data/test.csv")
    ]
    credits_path = fetch_hf_file("Matthijs/snacks", "credits.csv")
    images_zip_path = fetch_hf_file("Matthijs/snacks", "images.zip")

    # Map image_id -> author source from credits.csv
    img_to_author: dict[str, str] = {}
    with open(credits_path, "r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            iid = (row.get("ImageID") or "").strip()
            author = (row.get("AuthorProfileURL") or row.get("Author") or "").strip()
            if iid:
                img_to_author[iid] = author if author else f"unknown_{iid}"

    # Collect annotations grouped by image_id
    boxes_by_img: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    non_menu_imgs: set[str] = set()
    menu_imgs_all: set[str] = set()

    for cp in csv_paths:
        with open(cp, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                iid = row["image_id"].strip()
                cname = row["class_name"].strip().lower()
                if cname in src_class_to_id:
                    cid = src_class_to_id[cname]
                    xmin = max(0.0, min(1.0, float(row["x_min"])))
                    xmax = max(0.0, min(1.0, float(row["x_max"])))
                    ymin = max(0.0, min(1.0, float(row["y_min"])))
                    ymax = max(0.0, min(1.0, float(row["y_max"])))
                    bw = xmax - xmin
                    bh = ymax - ymin
                    if bw > 0.02 and bh > 0.02:
                        cx = (xmin + xmax) / 2.0
                        cy = (ymin + ymax) / 2.0
                        boxes_by_img[iid].append((cid, cx, cy, bw, bh))
                        menu_imgs_all.add(iid)
                else:
                    non_menu_imgs.add(iid)

    # Pure non-menu images (hard negatives: e.g. carrot/apple/banana not in CK menu)
    pure_neg_ids = sorted(non_menu_imgs - menu_imgs_all)

    # Index image members inside images.zip by image_id (stem)
    print("[2/6] Lập chỉ mục ảnh trong images.zip...")
    zip_member_by_id: dict[str, str] = {}
    with zipfile.ZipFile(images_zip_path, "r") as zf:
        for name in zf.namelist():
            if "__MACOSX" in name or name.endswith("/"):
                continue
            p = Path(name)
            if p.suffix.lower() in IMG_EXTS:
                zip_member_by_id[p.stem] = name

    # Filter to images present in zip, and cap per primary class so dataset is balanced & fast
    per_cls_pool: dict[int, list[str]] = defaultdict(list)
    for iid in sorted(boxes_by_img.keys()):
        if iid not in zip_member_by_id:
            continue
        primary_cls = Counter(b[0] for b in boxes_by_img[iid]).most_common(1)[0][0]
        per_cls_pool[primary_cls].append(iid)

    selected_ids: set[str] = set()
    for cid in sorted(per_cls_pool.keys()):
        pool = per_cls_pool[cid]
        rng.shuffle(pool)
        selected_ids.update(pool[: args.max_per_class])

    # Group selected images strictly by Author (source)
    print("[3/6] Chia train / val / test NGHIÊM NGẶT THEO NGUỒN (Author)...")
    author_to_imgs: dict[str, list[str]] = defaultdict(list)
    for iid in sorted(selected_ids):
        author = img_to_author.get(iid, f"unknown_{iid}")
        author_to_imgs[author].append(iid)

    authors = list(author_to_imgs.keys())
    rng.shuffle(authors)
    # Sort descending by group size for cleaner ratio balance
    authors.sort(key=lambda a: len(author_to_imgs[a]), reverse=True)

    total_pub = sum(len(v) for v in author_to_imgs.values())
    targets = {"train": 0.72 * total_pub, "val": 0.14 * total_pub, "test": 0.14 * total_pub}
    split_counts = {"train": 0, "val": 0, "test": 0}
    split_authors: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_img_ids: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    for author in authors:
        grp = author_to_imgs[author]
        # Pick split with largest remaining deficit ratio
        best_split = max(
            ("train", "val", "test"),
            key=lambda sp: (targets[sp] - split_counts[sp]) / max(1.0, targets[sp]),
        )
        split_authors[best_split].add(author)
        split_img_ids[best_split].extend(grp)
        split_counts[best_split] += len(grp)

    # Hard assertion: ZERO author leakage across splits
    assert not (split_authors["train"] & split_authors["val"]), "Rò rỉ tác giả giữa train và val!"
    assert not (split_authors["train"] & split_authors["test"]), "Rò rỉ tác giả giữa train và test!"
    assert not (split_authors["val"] & split_authors["test"]), "Rò rỉ tác giả giữa val và test!"

    # Prepare clean output folders
    out_root = ROOT / args.out_dir
    if out_root.exists():
        shutil.rmtree(out_root)
    for sp in ("train", "val", "test"):
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    print("[4/6] Giải nén ảnh nguồn công khai, kiểm nhãn và cắt vật mẫu tách riêng từng split...")
    crops_by_split: dict[str, dict[int, list[Image.Image]]] = {
        sp: defaultdict(list) for sp in ("train", "val", "test")
    }
    label_check_pairs: list[tuple[Path, Path]] = []
    pub_counts_per_split: dict[str, int] = {}
    total_dups_removed = 0

    with zipfile.ZipFile(images_zip_path, "r") as zf:
        for sp in ("train", "val", "test"):
            saved_n = 0
            for iid in split_img_ids[sp]:
                member = zip_member_by_id[iid]
                raw_bytes = zf.read(member)
                try:
                    im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                except Exception:
                    continue
                w, h = im.size
                # Resize large images nicely (max side 640) while preserving YOLO normalized coords
                if max(w, h) > 640:
                    im.thumbnail((640, 640), Image.Resampling.BILINEAR)
                    w, h = im.size

                author_tag = short_hash(img_to_author.get(iid, iid))
                stem = f"pub_{author_tag}_{iid}"
                img_out = out_root / "images" / sp / f"{stem}.jpg"
                lbl_out = out_root / "labels" / sp / f"{stem}.txt"
                im.save(img_out, quality=90)

                boxes, n_dup = deduplicate_same_class_boxes(boxes_by_img[iid], iou_thresh=0.70)
                total_dups_removed += n_dup
                lbl_out.write_text(
                    "\n".join(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for c, cx, cy, bw, bh in boxes) + "\n",
                    encoding="utf-8",
                )
                saved_n += 1
                if sp == "test" and len(label_check_pairs) < 5:
                    label_check_pairs.append((img_out, lbl_out))

                # Collect clean crops strictly inside this split for multi-item tray synthesis
                for c, cx, cy, bw, bh in boxes:
                    if 0.15 <= bw <= 0.92 and 0.15 <= bh <= 0.92 and len(crops_by_split[sp][c]) < 60:
                        x1 = max(0, int((cx - bw / 2.0) * w))
                        y1 = max(0, int((cy - bh / 2.0) * h))
                        x2 = min(w, int((cx + bw / 2.0) * w))
                        y2 = min(h, int((cy + bh / 2.0) * h))
                        if (x2 - x1) >= 48 and (y2 - y1) >= 48:
                            crops_by_split[sp][c].append(im.crop((x1, y1, x2, y2)))
            pub_counts_per_split[sp] = saved_n

        # Add Hard Negatives (author-disjoint non-menu items + empty trays)
        used_authors = split_authors["train"] | split_authors["val"] | split_authors["test"]
        neg_candidates = [
            iid for iid in pure_neg_ids
            if iid in zip_member_by_id and img_to_author.get(iid, iid) not in used_authors
        ]
        rng.shuffle(neg_candidates)
        neg_plan = {"train": args.neg_train, "val": args.neg_val, "test": args.neg_test}
        neg_counts_per_split: dict[str, int] = {}
        cursor = 0
        for sp in ("train", "val", "test"):
            n_target = neg_plan[sp]
            n_done = 0
            # Half empty counter trays, half non-menu items (hard negatives)
            n_empty = max(2, n_target // 3)
            for ei in range(n_empty):
                bg = make_counter_background(640, 480, sp, rng)
                stem = f"neg_empty_{sp}_{ei + 1:03d}"
                bg.save(out_root / "images" / sp / f"{stem}.jpg", quality=90)
                (out_root / "labels" / sp / f"{stem}.txt").write_text("", encoding="utf-8")
                n_done += 1

            while n_done < n_target and cursor < len(neg_candidates):
                iid = neg_candidates[cursor]
                cursor += 1
                try:
                    im = Image.open(io.BytesIO(zf.read(zip_member_by_id[iid]))).convert("RGB")
                except Exception:
                    continue
                if max(im.size) > 640:
                    im.thumbnail((640, 640), Image.Resampling.BILINEAR)
                stem = f"neg_nonmenu_{sp}_{iid}"
                im.save(out_root / "images" / sp / f"{stem}.jpg", quality=90)
                (out_root / "labels" / sp / f"{stem}.txt").write_text("", encoding="utf-8")
                n_done += 1
            neg_counts_per_split[sp] = n_done

    print("[5/6] Tổng hợp ảnh khay thanh toán nhiều món Circle K (tách biệt tuyệt đối theo split)...")
    tray_plan = {"train": args.trays_train, "val": args.trays_val, "test": args.trays_test}
    tray_counts_per_split: dict[str, int] = {}
    for sp in ("train", "val", "test"):
        created = generate_checkout_trays(
            split=sp,
            crops_by_cls=crops_by_split[sp],
            n_trays=tray_plan[sp],
            out_img_dir=out_root / "images" / sp,
            out_lbl_dir=out_root / "labels" / sp,
            rng=rng,
        )
        tray_counts_per_split[sp] = len(created)
        if sp == "test":
            for img_p, _ in created[:4]:
                label_check_pairs.append((img_p, out_root / "labels" / sp / f"{img_p.stem}.txt"))

    # Optional: merge user self-captured folders in raw_self/<source_name>/
    self_counts_per_split = {"train": 0, "val": 0, "test": 0}
    raw_self = ROOT / "raw_self"
    if raw_self.exists():
        src_dirs = sorted(p for p in raw_self.iterdir() if p.is_dir())
        for idx, sdir in enumerate(src_dirs):
            # Assign entire source folder to one split (if named test_* -> test, val_* -> val, else round-robin)
            low = sdir.name.lower()
            if low.startswith("test"):
                sp = "test"
            elif low.startswith("val"):
                sp = "val"
            elif low.startswith("train"):
                sp = "train"
            else:
                sp = ["test", "val", "train"][idx % 3]
            for img_p in sorted(sdir.iterdir()):
                if img_p.suffix.lower() not in IMG_EXTS:
                    continue
                lbl_p = img_p.with_suffix(".txt")
                if not lbl_p.exists():
                    continue
                stem = f"self_{sdir.name}_{img_p.stem}"
                shutil.copy2(img_p, out_root / "images" / sp / f"{stem}{img_p.suffix.lower()}")
                shutil.copy2(lbl_p, out_root / "labels" / sp / f"{stem}.txt")
                self_counts_per_split[sp] += 1

    # Write dataset/data.yaml
    data_yaml = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": id_to_ck_name,
    }
    (out_root / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # Compute final exact class instance statistics
    print("[6/6] Thống kê dữ liệu, xuất ảnh kiểm nhãn và ảnh mẫu cho App...")
    stats = {
        "seed": args.seed,
        "public_source": "Matthijs/snacks (CC BY 2.0, Google Open Images) + Matthijs/snacks-detection (CC BY 4.0)",
        "split_method": "Group split strictly by photographer AuthorProfileURL (zero author overlap across train/val/test)",
        "author_overlap_train_val": len(split_authors["train"] & split_authors["val"]),
        "author_overlap_train_test": len(split_authors["train"] & split_authors["test"]),
        "author_overlap_val_test": len(split_authors["val"] & split_authors["test"]),
        "duplicate_gt_boxes_removed": total_dups_removed,
        "unique_authors_per_split": {sp: len(split_authors[sp]) for sp in ("train", "val", "test")},
        "splits": {},
    }
    for sp in ("train", "val", "test"):
        lbl_files = list((out_root / "labels" / sp).glob("*.txt"))
        cls_counter: Counter[str] = Counter()
        for lf in lbl_files:
            for line in lf.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_counter[id_to_ck_name[int(parts[0])]] += 1
        stats["splits"][sp] = {
            "total_images": len(list((out_root / "images" / sp).glob("*.*"))),
            "public_curated_images": pub_counts_per_split[sp],
            "custom_ck_tray_images": tray_counts_per_split[sp],
            "hard_negative_images": neg_counts_per_split[sp],
            "self_captured_images": self_counts_per_split[sp],
            "total_boxes": sum(cls_counter.values()),
            "boxes_per_class": dict(sorted(cls_counter.items())),
        }

    summary_path = ROOT / "docs" / "dataset-summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    plot_label_check_grid(label_check_pairs, id_to_ck_name, ROOT / "docs" / "label-check.png")

    # Copy 10 test samples (mix of multi-item CK trays & real single photos) into samples/ for instant Streamlit demo
    samples_dir = ROOT / "samples"
    if samples_dir.exists():
        shutil.rmtree(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)
    test_trays = sorted((out_root / "images" / "test").glob("cktray_*.jpg"))[:6]
    test_pubs = sorted((out_root / "images" / "test").glob("pub_*.jpg"))[:4]
    for p in test_trays + test_pubs:
        shutil.copy2(p, samples_dir / p.name)

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"[DONE] Dataset sẵn sàng tại {out_root}")


if __name__ == "__main__":
    main()
