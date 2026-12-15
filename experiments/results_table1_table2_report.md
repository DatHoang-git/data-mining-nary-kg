# Báo cáo Thực nghiệm Kaggle GPU: Hoàn thiện Bảng 1 (`WD50K(100)`) & Bảng 2 (`Inductive`)

> **Môi trường thực thi xác minh (Kaggle):** 2x NVIDIA Tesla T4 (`15.64 GB` VRAM), Python `3.13.16`, PyTorch `2.11.0+cu130`, NumPy `2.1.3`. Toàn bộ mã nguồn viết thuần PyTorch (`0` phụ thuộc `dgl`/`torch_geometric`/`torch_scatter`), đã chạy kiểm toán tự động `0` lỗi nhất quán số liệu trên toàn bộ 4 job hoàn tất.
>
> **Bộ dữ liệu Kaggle:** `dathoang2006/dm-nary-kg-data` (`wd50k_100` sạch 100% qualifier từ `StarE`/`HAHE`, và `JF-Ext`, `Wiki-Ext`, `WD-Ext` từ Google Drive chính thức của `MetaNIR`).

---

## 1. Bảng 1 - Transductive HKG trên `WD50K(100)` (100% sự kiện có qualifier)

### 1.1 Đối chiếu đầy đủ 4 mô hình Transductive (S/O & All-Entity, Full-Vocab Ranking)
- Huấn luyện sạch hoàn toàn trên `train.json` (`22,735` facts <= arity 24), chọn checkpoint tốt nhất trên `valid.json` (`3,279` facts), đánh giá trên 100% `test.json` (`5,297` facts / `10,594` truy vấn S/O / `18,438` truy vấn All-Entity).

| Mô hình | Nguồn | `#Params` | Thời gian / VRAM (T4) | `strict_full` S/O (MRR / H@1 / H@10) | `strict_full` All-Ent (MRR / H@1 / H@10) | `strict_ent_pos` S/O (StarE filter) | `relaxed_ent_pos` S/O (MRR / H@1 / H@10) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HINGE** | PDF (`StarE Table 3`) | - | - | - | - | - | `0.492 / 0.417 / 0.636` *(StarE Table 3)* |
| **StarE** | PDF (`StarE Table 3`) | `5.0M` | ~5h (V100) | - | *Không hỗ trợ* | - | `0.654 / 0.588 / 0.777` *(StarE Table 3)* |
| **GRAN-hete** *(12L, d=256)* | **Kaggle (`dm-table1-gran-wd50k100`)** | `14.45M` | `499.9m` / `5.83 GB` | **`0.6402 / 0.5819 / 0.7490`** | **`0.6890 / 0.6350 / 0.7878`** | **`0.6420 / 0.5833 / 0.7517`** | **`0.6644 / 0.6096 / 0.7652`** |
| **UniHR** *(2G+2L, d=200)* | **Kaggle (`dm-table1-unihr-wd50k100`)** | `5.22M` | `261.0m` / `5.44 GB` | `0.6336 / 0.5767 / 0.7370` | `0.6780 / 0.6238 / 0.7743` | `0.6370 / 0.5794 / 0.7414` | `0.6613 / 0.6106 / 0.7535` |

*Chi tiết thêm (`strict_full`):*
- **Relation Prediction (All / Primary `r`):** `GRAN-hete` = **`0.9727`** / `0.9497`; `UniHR` = `0.9069` / `0.8856`.
- **Qualifier Value (`n-v`):** `GRAN-hete` = **`0.7550`**; `UniHR` = `0.7380`.

### 1.2 Phân rã theo bậc `Arity` trên `WD50K(100)` (`strict_full` S/O MRR)

| Mô hình | `arity = 3` (1 qual, `n=6,564`) | `arity = 4` (2 quals, `n=3,596`) | `arity >= 5` (>=3 quals, `n=434`) | Chênh lệch `3 -> >=5` |
| :--- | :---: | :---: | :---: | :---: |
| **GRAN-hete** (Local-only, 12L) | `0.5959` (`H@1 0.5363`) | `0.7045` (`H@1 0.6468`) | **`0.7782`** (`H@1 0.7350`) | `+0.1823` |
| **UniHR** (Global+Local, 2G+2L) | `0.5858` (`H@1 0.5259`) | `0.7041` (`H@1 0.6504`) | **`0.7730`** (`H@1 0.7350`) | `+0.1872` |

### 1.3 Phát hiện cốt lõi rút ra từ Bảng 1
1. **Phản chiếu trực tiếp quy luật `Local vs Global`:** Trên tập đầy đủ `WD50K` (86.4% bộ ba nhị phân, ngữ cảnh cục bộ thưa), `UniHR` (`0.348`) thắng rõ `GRAN` (`0.329`) nhờ truyền tin toàn cục. Nhưng khi cô lập riêng tập **100% sự kiện có qualifier (`WD50K(100)`)**, một kiến trúc **Local-only sâu 12 lớp (`GRAN-hete`, `14.45M`)** lại nhỉnh hơn nhẹ `UniHR` (`0.6402` vs `0.6336` S/O; `0.6890` vs `0.6780` All) vì ngữ cảnh nội bộ từng sự kiện đã đủ giàu - đổi lại **`UniHR` gọn hơn 2.77x về tham số (`5.22M` vs `14.45M`) và train nhanh gấp 1.92x (`261m` vs `500m`)** trên cùng GPU T4.
2. **Đo định lượng độ lệch bộ lọc trên cùng 1 checkpoint:** Chuyển từ `strict_full` sang `relaxed_ent_pos` làm MRR nhảy **`+0.0242`** ở `GRAN-hete` (`0.6402 -> 0.6644`) và **`+0.0277`** ở `UniHR` (`0.6336 -> 0.6613`), giải thích dứt điểm vì sao không được ghép chéo số từ `StarE Table 3` vào `UniHR Table 1`.
3. **Phá vỡ ngưỡng bão hòa 2 qualifiers của `StarE`:** Cả `GRAN-hete` và `UniHR` đều tăng vọt từ `arity=4` (`~0.704`) lên `arity>=5` (`~0.773 - 0.778`), không bị bão hòa sau 2 qualifiers như `StarE Fig. 4`.

---

## 2. Bảng 2 - Inductive N-ary KG (`JF-Ext`, `Wiki-Ext`, `WD-Ext`)

### 2.1 Đối chiếu đủ 5/5 mô hình theo giao thức 50-Candidate (`MetaNIR Tables 2 & 7`, TB 5 lần chạy)

| Mô hình | Nguồn / Cài đặt | `JF-Ext` Ent / Role MRR | `Wiki-Ext` Ent / Role MRR | `WD-Ext` Ent / Role MRR |
| :--- | :--- | :---: | :---: | :---: |
| **HINGE** *(+ init)* | PDF (`MetaNIR Table 2 & 7`) | `0.193 / 0.180` | `0.071 / 0.123` | `0.076 / 0.116` |
| **StarE** *(+ init)* | PDF (`MetaNIR Table 2 & 7`) | `0.181 / 0.274` | `0.204 / 0.096` | `0.079 / 0.191` |
| **GRAN** *(+ init, code gốc có bug optimizer)* | PDF (`MetaNIR Table 2 & 7`) | `0.215 / 0.542` | `0.177 / 0.508` | `0.066 / 0.103` |
| **GRAN** *(+ static init, đã sửa bug optimizer)* | **Kaggle (`dm-table2-unihr-inductive`)** | - | - | **`0.347 / 0.385`** |
| **UniHR** *(+ static init, `mask=0.0`)* | **Kaggle (`dm-table2-unihr-static`)** | **`0.223 / 0.673`** | **`0.519 / 0.845`** | **`0.422 / 0.524`** |
| **UniHR** *(+ trained init, `mask=0.3`)* | **Kaggle (`dm-table2-unihr-inductive`)** | **`0.546 / 0.823`** | **`0.419 / 0.904`** | **`0.547 / 0.707`** |
| **MetaNIR** (COLING '25) | PDF (`MetaNIR Table 2 & 7`) | **`0.716`** / `0.597` | **`0.591`** / `0.857` | **`0.582`** / `0.650` |

### 2.2 Kiểm toán Độ bền Benchmark Inductive: `50-Cand` vs `Full-Vocab` & `arity=2` vs `arity>=3`

| Cấu hình & Tập dữ liệu | `50-Cand` Ent MRR | `Full-Vocab` Ent MRR ($\Delta$) | `50-Cand` `uent / urel / uboth` Ent MRR | `Full-Vocab` `arity=2` vs `arity>=3` Ent MRR |
| :--- | :---: | :---: | :---: | :---: |
| **`UniHR (+ static init)` `JF-Ext`** | `22.31%` | `6.81%` (`-15.50`) | `31.90% / - / 2.82%` | `4.28%` vs `13.91%` |
| **`UniHR (+ trained init)` `JF-Ext`** | `54.63%` | `17.27%` (`-37.36`) | `64.11% / - / 35.35%` | `11.77%` vs `32.75%` |
| **`UniHR (+ static init)` `Wiki-Ext`** | `51.90%` | `16.76%` (`-35.14`) | `55.97% / 9.93% / 25.57%` | `16.89%` vs `14.98%` |
| **`UniHR (+ trained init)` `Wiki-Ext`** | `41.87%` | `10.96%` (`-30.91`) | `43.54% / 34.60% / 30.99%` | `11.17%` vs `8.03%` |
| **`UniHR (+ static init)` `WD-Ext`** | `42.18%` | `14.44%` (`-27.74`) | `57.08% / 8.38% / 24.97%` | `15.45%` vs **`5.30%`** |
| **`UniHR (+ trained init)` `WD-Ext`** | `54.66%` | `19.48%` (`-35.18`) | `63.49% / 28.78% / 44.80%` | `20.91%` vs **`6.57%`** |
| **`GRAN (+ static init)` `WD-Ext`** | `34.69%` | `14.37%` (`-20.32`) | `35.37% / 42.38% / 33.35%` | `15.89%` vs **`0.59%`** |

### 2.3 Phát hiện cốt lõi rút ra từ Bảng 2
1. **Phát hiện bug nghiêm trọng trong mã nguồn baseline của `MetaNIR` (`MetaNIR/Code/meta_trainer.py:225-252`):** `self.optimizer = optim.Adam(self.model.parameters())` khởi tạo ở dòng 238 bỏ sót toàn bộ `self.layers`, `self.output_linear`, `self.e_conv_layers0` (được tạo ngoài `self.model`), khiến các scorer baseline `i_gran`, `i_stare`, `i_hahe` bị đóng băng ngẫu nhiên! Khi sửa lỗi này, `GRAN (+ static init)` trên `WD-Ext` nhảy từ `0.066` (bài gốc báo) lên **`0.347`**.
2. **`UniHR` vẫn thua `MetaNIR` ở Entity Prediction nhưng vượt ở Role Prediction khi huấn luyện init:** Ở cài đặt thuần transductive (`mask=0.0`), `UniHR` sập mạnh trên tập giàu unseen role `JF-Ext` (`0.223`, riêng `uboth = 0.028`). Khi bật `mask=0.3` cho phép `UniHR` học thêm module khởi tạo unseen + chạy HiSL trên `support`, Entity MRR tăng lên `0.546 / 0.419 / 0.547` (vẫn thấp hơn `MetaNIR`: `0.716 / 0.591 / 0.582`, xác nhận episodic meta-learning + `ExtGNN` vẫn cần thiết cho Entity), nhưng Role MRR vượt `MetaNIR` trên cả 3 tập (`0.823 / 0.904 / 0.707` vs `0.597 / 0.857 / 0.650`).
3. **Sức ép của giao thức `50-Cand` và độ thưa n-ary của `WD-Ext`:** Chuyển từ `50-Cand` sang `Full-Vocab` trên cùng checkpoint làm Entity MRR rơi tới **30-37 điểm**, và riêng trên sự kiện đa nguyên thực sự (`arity >= 3`) của `WD-Ext`, `Full-Vocab` Entity MRR chỉ còn **`6.57%`** (`UniHR`) và **`0.59%`** (`GRAN`).

---

## 3. Liên kết Tệp Kết quả & Mã nguồn Tái lập
- Kết quả JSON gốc tải từ Kaggle:
  - [unihr_wd50k100_results.json](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/outputs/dm-table1-unihr-wd50k100/unihr_wd50k100_results.json)
  - [gran_wd50k100_results.json](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/outputs/dm-table1-gran-wd50k100/gran_wd50k100_results.json)
  - [unihr_inductive_results.json (mask=0.3 + GRAN sanity)](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/outputs/dm-table2-unihr-inductive/table2_inductive/unihr_inductive_results.json)
  - [unihr_inductive_results.json (static mask=0.0)](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/outputs/dm-table2-unihr-static/table2_static/unihr_inductive_results.json)
- Mã nguồn thuần PyTorch:
  - [common_wd50k100.py](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/kaggle/table1_wd50k100/common_wd50k100.py), [run_gran_wd50k100.py](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/kaggle/table1_wd50k100/run_gran_wd50k100.py), [run_unihr_wd50k100.py](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/kaggle/table1_wd50k100/run_unihr_wd50k100.py)
  - [run_unihr_inductive.py](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/kaggle/table2_inductive/run_unihr_inductive.py)
