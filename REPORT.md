# Circle K Quick Checkout POS — Tính Tiền Nhanh Quầy Thu Ngân

## 1. Ý tưởng

- **Bài toán & người dùng:** Tại cửa hàng tiện lợi **Circle K** vào giờ cao điểm (trưa, tan tầm), thu ngân phải quét mã vạch thủ công từng món ăn nhanh không có mã vạch in sẵn (xúc xích nướng, bánh donut, bánh ngọt, kem tươi, bánh quy) kết hợp đồ uống. **Circle K Quick Checkout POS** dùng camera đặt trên quầy thu ngân để nhận diện đồng thời các món khách mang ra quầy, đếm số lượng, tự động áp dụng ưu đãi Combo và xuất hóa đơn tạm tính tức thì.
- **Mục tiêu chất lượng trên dữ liệu chưa từng thấy:**
  - Vì **tính thừa tiền (False Positive)** làm khách hàng khó chịu hơn là sót một món cần thu ngân bấm bổ sung, app ưu tiên **Precision cao** (mục tiêu ≥ 0.75 trên dữ liệu mới) cùng **Recall ≥ 0.60** và **tốc độ suy luận < 50 ms/ảnh** để chạy mượt tại quầy.
  - Để giảm rủi ro cả hai phía (tính thừa lẫn bỏ sót), app dùng **hai ngưỡng**: tự động tính tiền khi `conf ≥ 0.50`, và gắn cờ cảnh báo vàng **"Cần thu ngân kiểm tra thủ công"** khi `0.35 ≤ conf < 0.50`.

## 2. Dữ liệu (data card)

- **Nguồn dữ liệu & phần tự làm / tải về (minh bạch nguồn và giấy phép):**
  1. **Phần công khai tuyển chọn (`960` ảnh dương tính + `26` ảnh hard negative không thuộc menu):** Khai thác từ **Matthijs/snacks** (ảnh gốc từ Google Open Images 2017_11, giấy phép **CC BY 2.0**, có `credits.csv` ghi rõ tác giả từng ảnh) và **Matthijs/snacks-detection** (nhãn bounding box, giấy phép **CC BY 4.0**). Từ 20 lớp gốc, lọc và chuẩn hóa riêng **6 món đại diện menu Circle K**: `hot_dog` (Xúc xích nướng), `doughnut` (Bánh Donut), `cookie` (Bánh quy), `cake` (Bánh ngọt), `ice_cream` (Kem tươi), `juice` (Nước ép/giải khát).
  2. **Phần tự tổng hợp & xử lý (`260` ảnh khay thanh toán nhiều món + `14` ảnh khay trống):** Do ảnh công khai đa số chỉ chụp 1 loại món cận cảnh, đã tự xây dựng pipeline (`src/prepare_data.py`) tạo **khay thanh toán nhiều món Circle K** (2–4 món/khay) trên các bề mặt quầy khác nhau, kết hợp ảnh khay trống và món ngoài menu (**Hard Negatives**) để model không tính nhầm vật không bán. Script đồng thời hỗ trợ gộp thêm ảnh tự chụp đặt trong `raw_self/<ten_nguon>/`.
- **Soát nhãn & làm sạch dữ liệu:** Khi vẽ nhãn trực tiếp lên ảnh (`docs/label-check.png`) để kiểm tra định dạng YOLO, phát hiện tập nhãn Open Images gốc có nhiều bounding box trùng lặp cùng lớp trên cùng một món (ví dụ 2 box đè nhau trên cùng 1 chiếc hot dog). Đã bổ sung bước lọc trùng cùng lớp (`IoU ≥ 0.70`), loại bỏ **261 box trùng lặp** và kiểm tra lại trực quan trên lưới ảnh kiểm nhãn:

![Kiểm tra nhãn Ground Truth trên ảnh đã chuẩn hóa](docs/label-check.png)

- **Cách chia `train / val / test` chống rò rỉ theo nguồn:**
  - Dùng cột `AuthorProfileURL` trong `credits.csv` để nhóm toàn bộ ảnh theo **nhiếp ảnh gia (nguồn chụp)** trước khi chia (`train`: 493 tác giả, `val`: 95 tác giả, `test`: 96 tác giả). Khẳng định tự động trong `src/prepare_data.py` và lưu ở `docs/dataset-summary.json`: **0 tác giả trùng chéo** giữa `train–val`, `train–test` và `val–test`.
  - Việc cắt vật mẫu để tổng hợp khay thanh toán nhiều món và chọn màu bề mặt quầy cũng thực hiện **độc lập trong từng split** (vật từ `train` chỉ ghép vào `train`, `test` dùng hoàn toàn vật và 2 bề mặt mặt quầy mới: đá xám tối & giấy kraft).
  - Augmentation chỉ bật trong bước huấn luyện trên `train`.

| Split | Tổng ảnh | Ảnh công khai tuyển chọn | Khay nhiều món tự tổng hợp | Hard negatives | Tổng số box | Số tác giả độc lập |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 894 | 690 | 180 | 24 | 1.370 | 493 |
| `val` | 183 | 135 | 40 | 8 | 273 | 95 |
| `test` | 183 | 135 | 40 | 8 | 292 | 96 |
| **Tổng** | **1.260** | **960** | **260** | **40** | **1.935** | **684** |

- **Quyền riêng tư & bản quyền:** Toàn bộ ảnh công khai có giấy phép mở CC BY 2.0 / CC BY 4.0 (ghi rõ nguồn trong `credits.csv` và `docs/dataset-summary.json`), không chứa khuôn mặt người lạ hay biển số xe cần làm mờ.

## 3. Model và train

- **Bài toán & kiến trúc:** Object Detection 6 lớp bằng **Ultralytics YOLO11n** (`yolo11n.pt`, 2,6 triệu tham số, 6.4 GFLOPs, trọng số sau train chỉ **5,48 MB** tại `models/final.pt`). Chọn bản nano vì quầy thu ngân cần tốc độ thời gian thực (< 30 ms/ảnh) và dễ triển khai trên máy tính quầy cấu hình vừa.
- **Cấu hình huấn luyện & lý do:**
  - Fine-tune từ trọng số pretrained `yolo11n.pt`, `epochs = 35`, `imgsz = 512`, `batch = 16`, `seed = 42`, `patience = 15`.
  - Augmentation trên `train`: `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4` (mô phỏng đổi ánh sáng quầy sáng/tối), `degrees=10.0`, `scale=0.35`, `fliplr=0.5`, `mosaic=0.8` (tắt mosaic ở 10 epoch cuối để ổn định định vị box).
- **Môi trường & thời gian train:** Train trên GPU **NVIDIA GeForce RTX 3050 Laptop (4 GB VRAM)** với PyTorch 2.6.0+cu124 trong **536,9 giây (~8,9 phút)**.
- **Log & chọn checkpoint trên `val`:** Trọng số tốt nhất theo `val` đạt `val mAP50 = 0.703`, `val mAP50-95 = 0.603`, lưu tại `models/final.pt`. Log chi tiết từng epoch lưu tại `docs/train-log.csv` và biểu đồ đường cong loss/metric tại `docs/train-curves.png`:

![Đường cong huấn luyện và đánh giá trên Validation](docs/train-curves.png)

- **Chốt ngưỡng trên `val` (`src/tune_val.py`):** Quét ngưỡng `conf` từ `0.15` đến `0.75` trên riêng tập `val` (log ở `docs/val-threshold-sweep.csv`). Tại `conf = 0.50`, mô hình đạt cân bằng tốt giữa Precision và F1 (`val Precision = 0.728`, `val Recall = 0.637`, `val F1 = 0.680`, `Exact Bill Accuracy = 0.519`), đồng thời đặt dải cảnh báo thu ngân ở `[0.35, 0.50)`. Ngưỡng đã chốt được đóng băng vào `models/conf.txt` (`0.50`) và `models/conf_review.txt` (`0.35`).

![Biểu đồ quét ngưỡng confidence trên Validation](docs/val-threshold-curve.png)

## 4. Đo trung thực

Sau khi đóng băng `models/final.pt` và `models/conf.txt = 0.50` trên `val`, tiến hành đo **đúng một lượt duy nhất** trên tập `test` tách biệt gồm **183 ảnh** (**292 vật thật**, 96 tác giả chưa từng xuất hiện và 40 khay thanh toán trên 2 mặt quầy mới). Log đầy đủ lưu tại `docs/test-metrics.txt`.

Kết quả test: mAP50 = 0.7369, mAP50-95 = 0.6088

- **Chỉ số vận hành App tại ngưỡng đã chốt `conf = 0.50` (`IoU ≥ 0.50`, `imgsz = 512`):**
  - `TP = 179`, `FP = 51`, `FN = 113`
  - **Precision = 0.7783** · **Recall = 0.6130** · **F1 = 0.6858**
  - **Exact Bill Accuracy = 0.5519** (`101/183` hóa đơn đúng tuyệt đối 100% số lượng từng món)
  - **Count MAE = 0.4481 món/ảnh** · **Bill Price MAE = 9.978 VNĐ/ảnh** · **Latency = 23,4 ms/ảnh**
- **Chi tiết theo từng lớp trên `test`:** `juice` (`P=0.947, R=0.837`), `hot_dog` (`P=0.921, R=0.745`), `cake` (`P=0.854, R=0.759`), `doughnut` (`P=0.686, R=0.667`), `ice_cream` (`P=0.676, R=0.521`), `cookie` (`P=0.529, R=0.281`).

### Phân tích 4 lỗi thật trên tập test

1. **Lỗi mật độ vật nhỏ & nhầm lớp `cookie` ↔ `doughnut` (`pub_2461c958_feaae30ac8022b03.jpg`):** Khay có 14 chiếc bánh quy tròn trang trí phủ socola dưới ánh đèn vàng đậm (có bàn tay che một phần). Model chỉ bắt được 1 chiếc và đoán nhầm thành `doughnut` (`0.52`), bỏ sót 13 chiếc bánh quy nhỏ, làm hóa đơn lệch từ `252.000đ` xuống `20.000đ`. Nguyên nhân là lớp `cookie` có nhiều ảnh chụp hàng chục chiếc nhỏ li ti khó tách và hình tròn phủ kem rất dễ nhầm với donut.

![Lỗi 1: Bỏ sót mật độ cao và nhầm cookie thành doughnut](docs/errors/error_01.png)

2. **Lỗi gộp nhiều món đặt chồng sát thành 1 box lớn (`pub_8c0d16d2_7987e74bb1b88177.jpg`):** 3 chiếc bánh donut phủ cốm xếp chồng sát nhau cận cảnh bị model gộp thành đúng 1 box lớn (`doughnut 0.92`), tính tiền `20.000đ` thay vì `60.000đ`. Điều này cho thấy khi triển khai thật cần quy định dàn đồ ngang trên khay hoặc bổ sung ảnh huấn luyện nhiều vật đặt sát nhau.

![Lỗi 2: Gộp 3 bánh donut sát nhau thành 1 box](docs/errors/error_05.png)

3. **Lỗi nhầm lớp `cake` → `ice_cream` do lệch phân phối (`cktray_test_0008.jpg`):** Trên nền khay đá xám mới ở tập test, 2 chiếc bánh sinh nhật nhiều tầng có dáng tháp phủ kem màu sắc bị nhận diện đúng vị trí nhưng phân loại nhầm thành `ice_cream` (`0.63`, `0.96`), kéo hóa đơn từ `60.000đ` xuống `30.000đ`. Nguyên nhân là nguồn Open Images có nhiều bánh sinh nhật cao nhiều tầng dễ trùng đặc trưng kem mịn với ly kem.

![Lỗi 3: Nhầm bánh kem nhiều tầng thành kem tươi](docs/errors/error_06.png)

4. **Lỗi bỏ sót món ít tương phản & nhầm topping trên khay nhiều món (`cktray_test_0035.jpg`):** Trên khay giấy kraft 4 món, model bắt chuẩn `juice` (`0.97`), nhưng bỏ sót `cake` (bánh hình chữ nhật trắng có chữ viết dễ giống hộp giấy) và `ice_cream` (ly kem tối màu), đồng thời đoán nhầm `hot_dog` nhiều topping thành `cookie` (`0.95`), lệch hóa đơn `87.000đ` vs `35.000đ`.

![Lỗi 4: Bỏ sót và nhầm lớp trên khay 4 món nền giấy kraft](docs/errors/error_03.png)

- **Giới hạn của phép đo:** Tập test kết hợp ảnh Open Images tuyển chọn và khay nhiều món tổng hợp (chưa có ảnh chụp trực tiếp tại cửa hàng Circle K thật với bao bì nhựa bóng phản sáng và mã vạch thực tế). Khi đưa ra cửa hàng thật, độ chính xác có thể giảm nếu không thu thêm ~50–100 ảnh chụp trực tiếp dưới ánh đèn quầy thu ngân thực tế.

## 5. App

- Demo: https://chipno39-lab-day18.streamlit.app (Web App POS công khai trên Streamlit Community Cloud — mở và thử trực tiếp trên trình duyệt)
- Demo: docs/demo.gif

![Demo Circle K Quick Checkout POS](docs/demo.gif)

Web App POS xây dựng bằng **Streamlit** (`src/app.py`) tách rõ 3 lớp **Model → Luật nghiệp vụ (`src/pos_logic.py`) → Giao diện POS Circle K**, thực hiện nhiều xử lý hơn việc vẽ box:
- **Đếm món & tra bảng giá động:** Đọc danh mục sản phẩm và giá VNĐ từ `configs/ck_catalog.json`, gom nhóm theo từng loại món và xuất bảng hóa đơn chi tiết.
- **Tự động tính ưu đãi Combo Circle K:** Tự động ghép cặp `min(số đồ ăn, số đồ uống)` để trừ **5.000đ/Combo** ngay trên hóa đơn.
- **Cảnh báo thu ngân theo dải độ tin cậy (`[0.35, 0.50)`):** Vật đạt `conf ≥ 0.50` (viền xanh) được cộng thẳng vào hóa đơn; vật nằm trong `[0.35, 0.50)` (viền cam) không tự động tính tiền mà bật banner cảnh báo để thu ngân xác nhận thủ công.
- **Lọc vùng khay thanh toán (ROI):** Tùy chọn bật khung ROI trung tâm quầy để bỏ qua đồ vật khách đang cầm ngoài rìa khung hình.
- **Chống nhấp nháy trên video (`TemporalStabilizer`):** Ở tab *Video Quầy*, app lấy **trung vị số lượng món** trong cửa sổ `window` frame gần nhất và chỉ chốt hóa đơn khi giỏ hàng giữ ổn định đủ `N` frame liên tiếp.

Các ảnh minh họa chi tiết từng tình huống (ca đúng đơn giản, ca nhiều món + Combo, ca khó bật cảnh báo thu ngân, và ca lỗi thật trên test) cũng được lưu trong thư mục `docs/demo/` (`demo_01.png` – `demo_04.png`).

## 6. Thử nghiệm thêm (tuỳ chọn)

Thực hiện **so sánh công bằng với baseline zero-shot (`yolov8s-worldv2.pt`)** bằng `src/eval_zeroshot_baseline.py` (log tại `docs/zeroshot-baseline.txt`). Cả hai mô hình đều được quét và chốt ngưỡng riêng trên `val` rồi đo đúng 1 lượt trên cùng tập `test` (183 ảnh, `imgsz = 512`):

| Phiên bản | Ngưỡng chốt trên `val` | Val F1 | Test Precision | Test Recall | Test F1 | Exact Bill Acc | Bill Price MAE | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot `yolov8s-worldv2.pt` (text prompt 6 lớp) | `0.20` | `0.3936` | `0.3441` | `0.3664` | `0.3549` | `26.8%` | `30.104đ` | `22,2 ms` |
| **Fine-tuned `yolo11n.pt` (model chọn làm final)** | `0.50` | **`0.6797`** | **`0.7783`** | **`0.6130`** | **`0.6858`** | **`55.2%`** | **`9.978đ`** | `23,4 ms` |

**Nhận xét:** Dù dùng cùng độ phân giải và tốc độ suy luận tương đương (~23 ms/ảnh), việc fine-tune YOLO11n trên bộ dữ liệu đã lọc trùng và bổ sung khay nhiều món giúp **Precision tăng +43,4 điểm %**, **F1 tăng gần gấp đôi (+33,1 điểm %)**, **Exact Bill Accuracy tăng hơn gấp đôi (`26,8% → 55,2%`)**, và **sai số hóa đơn giảm 3 lần** (`30.104đ → 9.978đ/ảnh`).

## 7. Hạn chế và bước tiếp

- **Nơi app dễ hỏng ngoài đời thực:**
  1. **Bao bì bóng, phản quang đèn trần cửa hàng tiện lợi** (chai nước, túi snack phồng) hoặc các sản phẩm có nhãn hiệu/màu sắc giống nhau (ví dụ bánh quy đóng gói khác vị).
  2. **Khách xếp đồ chồng lên nhau** khiến camera góc trên chỉ nhìn thấy món nằm trên cùng (như lỗi gộp box ở `error_05.png`).
  3. **Món mới hoặc khuyến mãi thay đổi liên tục** chưa có trong 6 lớp huấn luyện hiện tại.
- **Nếu có thêm 1 tuần, sẽ làm:**
  1. Tự thu thập **300–500 ảnh/video quay trực tiếp từ camera gắn cố định trên khay thanh toán thật** với sản phẩm thực tế tại Circle K Việt Nam (cơm nắm onigiri, bánh mì que, mì ly, nước đóng chai) và chia split theo từng buổi quay/quầy.
  2. Bổ sung **cân điện tử mini (weight sensor) hoặc kiểm tra mã vạch dự phòng** cho các ca bị gắn cờ cảnh báo vàng, đồng thời thêm nhánh phân loại mịn (fine-grained classifier) trên ảnh crop để phân biệt hương vị cùng loại bao bì.
  3. Export sang **ONNX / TensorRT** để chạy ổn định không cần GPU rời trên máy POS mini.

## 8. Cách chạy lại

Toàn bộ trọng số (`models/final.pt`, 5,48 MB), ngưỡng chốt (`models/conf.txt`, `models/conf_review.txt`), bảng giá (`configs/ck_catalog.json`), ảnh mẫu kiểm thử nhanh (`samples/`) và log đánh giá (`docs/`) đều nằm sẵn trong repo.

### 1. Tạo môi trường Python và cài thư viện

**Windows (PowerShell — khuyến nghị đường dẫn ngắn ngoài repo để tránh giới hạn độ dài đường dẫn PyTorch):**

```powershell
$LabVenv = Join-Path $env:TEMP "ai20k-day18"
python -m venv $LabVenv
$LabPython = Join-Path $LabVenv "Scripts\python.exe"

# Cài PyTorch (CUDA 12.4 cho GPU NVIDIA; nếu chỉ dùng CPU bỏ phần --index-url)
& $LabPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
& $LabPython -m pip install -r requirements.txt
```

**macOS / Linux (bash/zsh):**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Chạy ngay Web App POS Circle K (không cần tải lại dataset)

```powershell
# Windows (PowerShell)
& $LabPython -m streamlit run src/app.py
```

```bash
# macOS / Linux
streamlit run src/app.py
```

Mở trình duyệt tại `http://localhost:8501`, chọn tab **Quét Ảnh Quầy** (có sẵn 10 ảnh mẫu trong `samples/`), **Chụp Webcam Quầy** hoặc **Video Quầy (Chống nhấp nháy)**. Repo đã có sẵn `packages.txt` và `.streamlit/config.toml` để deploy trực tiếp lên **Streamlit Community Cloud** (`Main file path: src/app.py`).

### 3. Tái tạo toàn bộ dữ liệu, huấn luyện, chốt ngưỡng và đo kiểm từ đầu

```powershell
# 1) Tải Matthijs/snacks & snacks-detection, lọc 261 box trùng, chia nguồn theo tác giả và tổng hợp khay CK
& $LabPython src/prepare_data.py --seed 42

# 2) Fine-tune YOLO11n và xuất models/final.pt + docs/train-log.csv
& $LabPython src/train.py --data dataset/data.yaml --weights yolo11n.pt --epochs 35 --imgsz 512 --batch 16 --seed 42

# 3) Quét ngưỡng trên validation và lưu models/conf.txt
& $LabPython src/tune_val.py --model models/final.pt --data dataset/data.yaml --imgsz 512 --min-precision 0.72

# 4) Đo trung thực 1 lượt trên test và xuất docs/test-metrics.txt + docs/errors/
& $LabPython src/eval_test.py --model models/final.pt --data dataset/data.yaml --imgsz 512

# 5) (Tuỳ chọn) Chạy so sánh công bằng zero-shot baseline (cần cài thêm CLIP)
& $LabPython -m pip install git+https://github.com/ultralytics/CLIP.git
& $LabPython src/eval_zeroshot_baseline.py --data dataset/data.yaml --imgsz 512

# 6) Tạo lại ảnh và GIF demo + kiểm tra định dạng nộp bài & unit test
& $LabPython src/make_demo.py
& $LabPython -m unittest tests/test_pos_logic.py tests/test_verify.py -v
& $LabPython verify.py
```
