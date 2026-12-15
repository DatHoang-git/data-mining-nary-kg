# Báo cáo Thực nghiệm Mục 2: Phân tích Chuyên sâu `Local vs Global` trên Đồ thị Tri thức Đa nguyên (Transductive & Inductive)

> **Câu hỏi nghiên cứu trung tâm:** *Trong bài toán dự đoán liên kết trên đồ thị tri thức đa nguyên (N-ary / Hyper-relational KG), ngữ cảnh nội bộ từng sự kiện (`Local`) và ngữ cảnh toàn đồ thị (`Global`) đóng góp bao nhiêu, và trong những điều kiện nào (mất/nhiễu qualifier ở chế độ Transductive, hay thực thể/vai trò chưa từng thấy ở chế độ Inductive) việc thiếu một trong hai gây kịch trần hoặc sập hiệu năng?*
>
> **Xác minh thực nghiệm:** Toàn bộ thí nghiệm Mục 2A và Mục 2B chạy hoàn tất trên cùng môi trường GPU Kaggle Tesla T4 (PyTorch 2.11, thuần PyTorch), đạt `0` lỗi kiểm toán đơn điệu và `0` giá trị `NaN/Inf`.

---

## 1. Mục 2A - Chế độ Transductive trên `WD50K(100)` (`10,594` truy vấn S/O)

### 1.1 Ablation trực tiếp `Local vs Global` trên dữ liệu gốc (Full-Vocab Ranking)
Để cô lập chính xác đóng góp của bộ mã hóa toàn cục (`HiDR GNN`: 2 lớp `CompGCN + GATv2`), chúng tôi huấn luyện thêm biến thể kiểm soát `UniHR-LocalOnly` giữ nguyên 100% kiến trúc bộ giải mã cục bộ 2 lớp, siêu tham số, hạt giống và quy trình lọc của `UniHR-Full`, chỉ tắt nhánh toàn cục; đồng thời đối chiếu với bộ mã hóa thuần cục bộ sâu 12 lớp `GRAN-hete`.

| Mô hình | Kiến trúc (`Global` / `Local`) | `#Params` | Thời gian / VRAM (T4) | `strict_full` S/O (MRR / H@1 / H@10) | `strict_full` All-Ent MRR | `relaxed_ent_pos` S/O MRR | `arity=3` / `4` / `>=5` (`strict_full` S/O) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **UniHR-LocalOnly** | Không `Global` / 2L `Local` (`d=200`) | `4.52M` | `71.2m` / `1.60 GB` | `0.6101 / 0.5537 / 0.7171` | `0.6530` | `0.6333` | `0.5673` / `0.6739` / `0.7298` |
| **UniHR-Full** | 2L `Global` / 2L `Local` (`d=200`) | `5.22M` | `261.0m` / `5.44 GB` | `0.6336 / 0.5767 / 0.7370` | `0.6780` | `0.6613` | `0.5858` / `0.7041` / `0.7730` |
| **GRAN-hete** | Không `Global` / 12L `Local` (`d=256`) | `14.45M` | `499.9m` / `5.83 GB` | **`0.6402 / 0.5819 / 0.7490`** | **`0.6890`** | **`0.6644`** | **`0.5959` / `0.7045` / `0.7782`** |

*Chênh lệch cùng kiến trúc giải mã (`UniHR-Full` - `UniHR-LocalOnly`):* `+0.0235` S/O MRR (`strict_full`), `+0.0280` S/O MRR (`relaxed_ent_pos`), `+0.0250` All-Entity MRR, `+0.0342` Relation MRR (`0.9069` vs `0.8727`), và tăng mạnh nhất ở bậc cao `arity >= 5` (`+0.0432`, từ `0.7298` lên `0.7730`).

### 1.2 Kiểm thử áp lực mất và nhiễu ngữ cảnh cục bộ (`Drop / Swap Qualifiers`)
Trên cùng tập kiểm tra `WD50K(100)` (`10,594` truy vấn S/O) và chính các checkpoint đã nạp lại khớp tuyệt đối (`sai lệch < 4e-6`), chúng tôi áp đặt 3 phép nhiễu trực tiếp vào tập qualifier ở thời điểm suy luận:
- **`drop_1_qual`**: bỏ ngẫu nhiên 1 cặp `(qr, qv)` trong mỗi sự kiện.
- **`drop_all_qual`**: bỏ toàn bộ qualifier, ép sự kiện đa nguyên về bộ ba nhị phân `(s, r, o)`.
- **`swap_1_qual`**: giữ nguyên số lượng qualifier nhưng thay giá trị của 1 qualifier bằng một thực thể khác cùng miền quan hệ qualifier.

#### Bảng 2.1a - Tổng thể toàn tập kiểm tra (`n = 10,594`)

| Mô hình | Điều kiện | `orig_strict` MRR (H@1 / H@10) | `relaxed_full` MRR | `relaxed_ent_pos` MRR (H@1 / H@10) | Tỷ lệ đổi Top-1 (`Flip%`) | `Flip%` trên mẫu đoán đúng gốc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **UniHR-Full** | `orig` | `0.6336` (`0.5767 / 0.7370`) | `0.6563` | `0.6613` (`0.6106 / 0.7535`) | `0.00%` | `0.00%` |
| *(2G + 2L)* | `drop_1_qual` | **`0.2040`** (`0.1288 / 0.3521`) | **`0.2373`** | **`0.2590`** (`0.1852 / 0.4020`) | `81.33%` | `79.20%` |
| | `drop_all_qual` | **`0.0817`** (`0.0356 / 0.1787`) | **`0.0986`** | **`0.1151`** (`0.0621 / 0.2197`) | `92.61%` | `94.71%` |
| | `swap_1_qual` | `0.1263` (`0.0783 / 0.2247`) | `0.1368` | `0.1483` (`0.0995 / 0.2472`) | `89.31%` | `87.77%` |
| **UniHR-LocalOnly** | `orig` | `0.6101` (`0.5537 / 0.7171`) | `0.6296` | `0.6333` (`0.5808 / 0.7319`) | `0.00%` | `0.00%` |
| *(0G + 2L)* | `drop_1_qual` | `0.1222` (`0.0791 / 0.2092`) | `0.1349` | `0.1431` (`0.0998 / 0.2309`) | `88.88%` | `86.98%` |
| | `drop_all_qual` | `0.0341` (`0.0144 / 0.0706`) | `0.0375` | `0.0420` (`0.0205 / 0.0833`) | `96.41%` | `97.82%` |
| | `swap_1_qual` | `0.0987` (`0.0578 / 0.1821`) | `0.1072` | `0.1174` (`0.0737 / 0.2044`) | `91.88%` | `90.90%` |
| **GRAN-hete** | `orig` | **`0.6402`** (`0.5819 / 0.7490`) | **`0.6616`** | **`0.6644`** (`0.6096 / 0.7652`) | `0.00%` | `0.00%` |
| *(0G + 12L)* | `drop_1_qual` | `0.2012` (`0.1409 / 0.3200`) | `0.2300` | `0.2383` (`0.1807 / 0.3530`) | **`78.24%`** | **`77.23%`** |
| | `drop_all_qual` | `0.0762` (`0.0403 / 0.1444`) | `0.0924` | `0.0985` (`0.0615 / 0.1708`) | **`90.61%`** | **`93.69%`** |
| | `swap_1_qual` | **`0.1999`** (`0.1430 / 0.3078`) | **`0.2198`** | **`0.2235`** (`0.1672 / 0.3307`) | **`80.01%`** | **`77.26%`** |

#### Bảng 2.1b - Phân rã kiểm thử áp lực theo bậc `Arity` gốc (`orig_strict` MRR / `Flip%`)

| Điều kiện | Mô hình | `arity = 3` (`n = 6,564`, 1 qual) | `arity = 4` (`n = 3,596`, 2 quals) | `arity >= 5` (`n = 434`, >=3 quals) |
| :--- | :--- | :---: | :---: | :---: |
| **`orig`** | `UniHR-Full` / `LocalOnly` / `GRAN-hete` | `0.5858` / `0.5673` / **`0.5959`** | `0.7041` / `0.6739` / **`0.7045`** | `0.7730` / `0.7298` / **`0.7782`** |
| **`drop_1_qual`** | `UniHR-Full` | **`0.1004`** (`Flip 89.96%`) | **`0.3422`** (`Flip 70.86%`) | `0.6244` (`Flip 37.56%`) |
| | `UniHR-LocalOnly` | `0.0380` (`Flip 95.11%`) | `0.2274` (`Flip 82.01%`) | `0.5249` (`Flip 51.61%`) |
| | `GRAN-hete` | `0.0954` (`Flip 87.11%`) | `0.3394` (`Flip 67.19%`) | **`0.6554`** (`Flip 35.71%`) |
| **`drop_all_qual`** | `UniHR-Full` | **`0.1004`** (`Flip 89.96%`) | **`0.0527`** (`Flip 96.83%`) | **`0.0394`** (`Flip 97.70%`) |
| | `UniHR-LocalOnly` | `0.0380` (`Flip 95.11%`) | `0.0291` (`Flip 98.44%`) | `0.0168` (`Flip 99.31%`) |
| | `GRAN-hete` | `0.0954` (`Flip 87.11%`) | `0.0461` (`Flip 96.16%`) | `0.0350` (`Flip 97.47%`) |
| **`swap_1_qual`** | `UniHR-Full` | `0.0715` (`Flip 92.93%`) | `0.1828` (`Flip 86.32%`) | `0.4861` (`Flip 59.22%`) |
| | `UniHR-LocalOnly` | `0.0496` (`Flip 95.41%`) | `0.1555` (`Flip 88.32%`) | `0.3714` (`Flip 67.97%`) |
| | `GRAN-hete` | **`0.0823`** (`Flip 90.48%`) | **`0.3655`** (`Flip 65.66%`) | **`0.6067`** (`Flip 40.55%`) |

### 1.3 Ba phát hiện định lượng cốt lõi của Mục 2A
1. **Khi ngữ cảnh cục bộ đầy đủ, `Local` sâu bù được phần lớn khoảng trống `Global`, nhưng phải trả giá bằng chi phí mô hình:** [FACT] Trên `WD50K(100)` gốc, bổ sung `Global` giúp kiến trúc 2 lớp tăng `+0.0235` S/O MRR (`0.6101 -> 0.6336`), nhưng `GRAN-hete` thuần cục bộ 12 lớp vẫn nhỉnh hơn nhẹ (`0.6402`) với chi phí tham số cao gấp `2.77x` (`14.45M` vs `5.22M`) và thời gian huấn luyện gấp `1.92x`.
2. **Khi ngữ cảnh cục bộ bị khuyết (`Drop`), `Global` GNN trở thành phao cứu sinh quyết định:** [FACT] Dưới `drop_1_qual` và `drop_all_qual`, `UniHR-Full` giữ MRR cao hơn `UniHR-LocalOnly` lần lượt **1.67x** (`0.2040` vs `0.1222`) và **2.40x** (`0.0817` vs `0.0341`; trên `relaxed_ent_pos` là **2.74x**: `0.1151` vs `0.0420`). Quan trọng hơn, `UniHR-Full` **đảo chiều vượt qua cả `GRAN-hete` 12 lớp** trên toàn bộ các nhóm `drop_all_qual` (`0.0817` vs `0.0762` OSF; `0.1151` vs `0.0985` REP) cũng như `drop_1_qual` ở `arity=3` và `arity=4`. Điều này giải thích bằng chứng nhân quả vì sao trên tập `WD50K` đầy đủ (86.4% bộ ba nhị phân không có qualifier), `UniHR` vượt rõ `GRAN`.
3. **Khi ngữ cảnh cục bộ bị nhiễu sai (`Swap`), chiều sâu `Local` kháng nhiễu tốt hơn `Global` 2 lớp:** [FACT] Dưới `swap_1_qual`, `GRAN-hete` 12 lớp vượt xa `UniHR-Full` (`0.1999` vs `0.1263` tổng thể; ở `arity=4` là `0.3655` vs `0.1828`; ở `arity>=5` là `0.6067` vs `0.4861`, với tỷ lệ đổi Top-1 thấp hơn gần 19 điểm phần trăm). [INFERENCE] Cơ chế: 12 lớp attention phân biệt cạnh của `GRAN-hete` đủ năng lực tự kiểm chứng chéo và hạ trọng số 1 qualifier xung đột ngữ nghĩa so với các qualifier còn lại, trong khi bộ giải mã chỉ 2 lớp của `UniHR` bị biểu diễn toàn cục của thực thể qualifier nhiễu kéo lệch mạnh hơn.

---

## 2. Mục 2B - Chế độ Inductive trên `JF-Ext`, `Wiki-Ext`, `WD-Ext`

Trong chế độ Inductive (chứa thực thể và/hoặc vai trò hoàn toàn chưa xuất hiện lúc huấn luyện), chúng tôi tách rạch ròi 2 trục của `Local vs Global` trên cùng khung khởi tạo `MetaNIR` (`init_mask_rate = 0.3`) và cùng tập kiểm tra:
- **Trục 1 (Tắt/bật `Global` GNN trên đồ thị hỗ trợ):** `UniHR-Full` (`HiDR GNN + Local 2L`) so với `UniHR-LocalOnly` (chỉ giữ khởi tạo `MetaNIR` + bộ giải mã cục bộ 2 lớp, `0` tham số `Global`).
- **Trục 2 (Tách vai trò nội sự kiện `m^z` so với liên sự kiện `m^w` trong đồ thị mẫu vai trò của `MetaNIR`):**
  - `UniHR-mz-only`: chỉ giữ 7 loại cạnh mẫu vai trò nội bộ cùng một sự kiện (`pattern 0..6`, bản chất `Local`).
  - `UniHR-mw-only`: chỉ giữ 9 loại cạnh mẫu vai trò bắc cầu giữa các sự kiện khác nhau qua thực thể chung (`pattern 7..15`, bản chất `Global`).

### 2.1 Đặc trưng cấu trúc đồ thị và độ phủ vai trò chưa thấy (`m^z` vs `m^w`)

| Tập dữ liệu | Đặc trưng tập Test (`arity=2` / `arity>=3`; `uent` / `urel` / `uboth`) | Tổng cạnh đồ thị vai trò `test_support` | `m^z` (`0..6`): cạnh giữ lại / Unseen role cô lập (`0-deg`) | `m^w` (`7..15`): cạnh giữ lại / Unseen role cô lập (`0-deg`) |
| :--- | :--- | :---: | :---: | :---: |
| **`JF-Ext`** | `80.9%` / **`19.1%`**; `64.0%` / `0.0%` / `36.0%` (`650` facts) | `1,733` | `596` (`34.4%`) / **`0 / 296 (0.0%)`** | `1,137` (`65.6%`) / `29 / 296 (9.8%)` |
| **`Wiki-Ext`** | **`95.6%`** / `4.4%`; **`87.7%`** / `0.1%` / `12.2%` (`886` facts) | `1,313` | `258` (`19.6%`) / **`0 / 75 (0.0%)`** | `1,055` (`80.4%`) / `2 / 75 (2.7%)` |
| **`WD-Ext`** | `93.4%` / `6.6%`; `57.0%` / `2.6%` / **`40.4%`** (`876` facts) | `2,888` | `459` (`15.9%`) / **`0 / 192 (0.0%)`** | `2,429` (`84.1%`) / `7 / 192 (3.6%)` |

### 2.2 Kết quả đối chiếu đầy đủ (`50-Candidate` TB 5 lần & `Full-Vocab`, đơn vị MRR `%`)

| Tập dữ liệu | Biến thể | `50c` Ent / Role / Total | `FV` Ent / Role / Total | `50c` Ent (`uent / urel / uboth`) | `FV` Ent (`uent / urel / uboth`) | `50c` Ent (`a=2` / `a>=3`) | `FV` Ent (`a=2` / `a>=3`) | `50c` Role (`uent / urel / uboth`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`JF-Ext`** | `UniHR-Full` (`G+L`, `m^z+m^w`) | `54.63` / `82.33` / `64.39` | `17.27` / `69.86` / `35.80` | `64.11` / `-` / `35.35` | `25.26` / `-` / `1.03` | `48.86` / `70.87` | `11.77` / `32.75` | `78.88` / `-` / `90.23` |
| | `UniHR-LocalOnly` (không `G`, all) | `55.54` / **`93.10`** / `68.78` | `13.37` / **`84.86`** / `38.56` | `72.75` / `-` / `20.55` | `19.55` / `-` / `0.81` | `46.71` / `80.40` | `9.37` / `24.63` | `93.62` / `-` / **`91.92`** |
| | `UniHR-mz-only` (`G+L`, `0..6`) | `47.13` / `67.84` / `54.43` | `14.60` / `60.41` / `30.75` | `66.32` / `-` / `8.08` | `21.25` / `-` / `1.10` | `38.84` / `70.45` | `10.54` / `26.05` | `87.75` / `-` / `22.28` |
| | `UniHR-mw-only` (`G+L`, `7..15`) | **`67.58`** / `71.13` / **`68.83`** | **`32.34`** / `62.78` / **`43.07`** | **`77.46`** / `-` / **`47.49`** | **`37.48`** / `-` / **`21.88`** | **`62.53` / `81.78`** | **`26.91` / `47.62`** | **`94.40`** / `-` / `17.90` |
| | *Tham chiếu `MetaNIR` (PDF)* | *`71.6` / `59.7` / `-`* | `-` | `-` | `-` | `-` | `-` | `-` |
| **`Wiki-Ext`** | `UniHR-Full` (`G+L`, `m^z+m^w`) | `41.87` / `90.44` / `58.32` | `10.96` / `77.63` / `33.54` | `43.54` / `34.60` / `30.99` | `11.78` / `1.27` / `5.66` | `41.81` / `42.71` | `11.17` / `8.03` | `91.91` / **`100.0`** / **`81.50`** |
| | `UniHR-LocalOnly` (không `G`, all) | `56.43` / **`92.22`** / `68.55` | `15.06` / `80.86` / `37.35` | `58.94` / `16.89` / `40.32` | `17.10` / `0.32` / `1.80` | `56.05` / `61.72` | `15.37` / `10.82` | `94.41` / `90.00` / `79.01` |
| | `UniHR-mz-only` (`G+L`, `0..6`) | **`64.51`** / `91.40` / **`73.61`** | **`18.62`** / **`85.38`** / **`41.23`** | **`66.53`** / `22.03` / **`51.60`** | **`20.14`** / `0.67` / **`8.83`** | **`63.89` / `73.11`** | **`18.48` / `20.59`** | **`96.17`** / `51.67` / `62.92` |
| | `UniHR-mw-only` (`G+L`, `7..15`) | `52.31` / `85.17` / `63.44` | `9.15` / `76.49` / `31.96` | `54.80` / `15.99` / `36.31` | `9.83` / `0.21` / `4.79` | `52.15` / `54.56` | `8.80` / `14.03` | `92.53` / `11.52` / `41.29` |
| | *Tham chiếu `MetaNIR` (PDF)* | *`59.1` / `85.7` / `-`* | `-` | `-` | `-` | `-` | `-` | `-` |
| **`WD-Ext`** | `UniHR-Full` (`G+L`, `m^z+m^w`) | **`54.66`** / `70.67` / **`60.12`** | **`19.48`** / `39.70` / `26.38` | **`63.49`** / **`28.78`** / **`44.80`** | **`26.72`** / **`4.92`** / **`11.00`** | **`53.76` / `62.79`** | **`20.91` / `6.57`** | `80.17` / `35.97` / `61.26` |
| | `UniHR-LocalOnly` (không `G`, all) | `48.15` / **`77.50`** / `58.16` | `14.32` / **`49.78`** / **`26.42`** | `58.68` / `17.37` / `36.37` | `21.66` / `3.34` / `5.50` | `48.12` / `48.40` | `15.75` / `1.39` | **`87.02` / `50.52` / `67.64`** |
| | `UniHR-mz-only` (`G+L`, `0..6`) | `46.26` / `59.92` / `50.92` | `15.17` / `44.28` / `25.10` | `55.89` / `15.59` / `35.64` | `24.67` / `0.29` / `3.80` | `46.07` / `47.99` | `16.46` / `3.52` | `82.21` / `16.31` / `35.77` |
| | `UniHR-mw-only` (`G+L`, `7..15`) | `45.44` / `68.20` / `53.20` | `15.67` / `41.29` / `24.41` | `54.41` / `16.56` / `35.57` | `23.50` / `0.31` / `6.48` | `43.97` / `58.74` | `16.77` / `5.80` | `80.17` / `31.21` / `55.97` |
| | *Tham chiếu `GRAN (+init)` (đã sửa bug)* | *`34.69` / `38.46` / `35.97`* | *`14.37` / `27.78` / `18.94`* | *`35.37` / `42.38` / `33.35`* | *`15.49` / `12.69` / `13.02`* | *`36.35` / `19.69`* | *`15.89` / `0.59`* | `-` |
| | *Tham chiếu `MetaNIR` (PDF)* | *`58.2` / `65.0` / `-`* | `-` | `-` | `-` | `-` | `-` | `-` |

*(Ghi chú dữ liệu gốc: trên `JF-Ext`, `test_query_urel = 0`; trên `Wiki-Ext`, `test_query_urel = 1` fact / `10` truy vấn entity và `5` truy vấn role nên cột `urel` của `Wiki-Ext` có kích thước mẫu rất nhỏ.)*

### 2.3 Bốn phát hiện định lượng cốt lõi của Mục 2B
1. **Hiệu ứng tách cực theo tác vụ (`Entity` vs `Role`) của `Global` GNN trong Inductive:**
   - [FACT] Ở **Role Prediction**, `UniHR-LocalOnly` **vượt `UniHR-Full` trên cả 3/3 tập dữ liệu** ở cả hai giao thức `50c` và `Full-Vocab`: `JF-Ext` (`93.10%` vs `82.33%`, FV `84.86%` vs `69.86%`), `Wiki-Ext` (`92.22%` vs `90.44%`, FV `80.86%` vs `77.63%`), và `WD-Ext` (`77.50%` vs `70.67%`, FV `49.78%` vs `39.70%`). [INFERENCE] Khi các vai trò mới đã được khởi tạo trực tiếp qua đồ thị mẫu 16 loại của `MetaNIR`, việc đẩy thêm 2 lớp `CompGCN + GATv2` toàn cục làm trơn hóa (over-smoothing) ranh giới giữa các vai trò gần nhau, gây hại cho dự đoán vai trò.
   - [FACT] Ngược lại, ở **Entity Prediction trên chế độ khó (`WD-Ext` có 40.4% `uboth`; `JF-Ext` Full-Vocab)**, `Global` GNN tạo bước nhảy lớn: trên `WD-Ext`, `UniHR-Full` vượt `UniHR-LocalOnly` `+6.51` điểm (`54.66%` vs `48.15%`, FV `19.48%` vs `14.32%`), đặc biệt trên `arity >= 3` cao gấp **4.7x** ở Full-Vocab (`6.57%` vs `1.39%`) và gấp đôi ở `uboth` FV (`11.00%` vs `5.50%`). Trên `JF-Ext`, `UniHR-Full` cũng vượt `LocalOnly` ở FV Entity (`17.27%` vs `13.37%`) và `uboth` 50c (`35.35%` vs `20.55%`, `+14.80` điểm).
2. **Nghịch lý `Wiki-Ext` chứng minh "Global đồng loạt" có thể phản tác dụng khi đồ thị chủ yếu là nhị phân:**
   - [FACT] Trên `Wiki-Ext` (`95.6%` sự kiện nhị phân `arity=2`, `87.7%` chỉ thiếu thực thể `uent`, và `80.4%` cạnh đồ thị vai trò là cạnh liên sự kiện `m^w`), cả `UniHR-LocalOnly` (`56.43%` Ent) lẫn `UniHR-mz-only` (**`64.51%`** Ent / **`73.61%`** Total, thậm chí vượt điểm Entity `59.1%` của `MetaNIR`) đều bỏ xa `UniHR-Full` (`41.87%` Ent / `58.32%` Total). [INFERENCE] Khi ngữ cảnh cấu trúc chủ yếu là nhị phân ít vai trò mới, khối lượng lớn cạnh liên sự kiện `m^w` (80.4%) đưa nhiễu toàn cục vào không gian biểu diễn của `UniHR-Full`, gây lệch phân phối nặng hơn là hỗ trợ.
3. **Tính bổ trợ bất đối xứng giữa `m^z` (Local intra-fact) và `m^w` (Global inter-fact):**
   - [FACT] **Về liên thông đồ thị:** `m^z` chỉ chiếm `15.9%-34.4%` tổng số cạnh nhưng bảo đảm **`0.0%` vai trò chưa thấy bị cô lập** trên cả 3 tập (vì mọi vai trò mới đều đi kèm ít nhất một vai trò khác trong cùng một sự kiện hỗ trợ). Ngược lại, `m^w` chiếm `65.6%-84.1%` cạnh nhưng bỏ rơi **`2.7%-9.8%`** vai trò mới có bậc vào bằng 0 (`JF-Ext`: 29/296, `WD-Ext`: 7/192).
   - [FACT] **Về sức mạnh dự đoán:** Trên tập cân bằng khó nhất (`WD-Ext`), bỏ `m^z` hay bỏ `m^w` đều làm Total MRR sụt mạnh (`60.12%` -> `50.92%` với `mz_only` và `53.20%` với `mw_only`), và `urel` FV Entity sập từ `4.92%` xuống `0.29%-0.31%`. Trên `JF-Ext` (tỷ lệ đa nguyên cao nhất `19.1%`), riêng `mw_only` đẩy Entity vọt lên `67.58%` (50c) / `32.34%` (FV) (tăng `+15.07` điểm FV so với `UniHR-Full`), nhưng thiếu `m^z` lại khiến `uboth` Role sập thảm từ `90.23%` (`78.01%` FV) xuống chỉ còn `17.90%` (`5.40%` FV) - và bỏ `m^w` (`mz_only`) cũng làm `uboth` Role sập xuống `22.28%` (`2.54%` FV). Cả hai kênh `m^z` và `m^w` đều không thể thay thế lẫn nhau để giữ ổn định đồng thời cho cả Entity và Role ở nhóm khó nhất (`uboth`/`urel`).
4. **Hàm ý chung cho kiến trúc Inductive:** [FACT] `UniHR-Full` có đủ `Global + Local` vẫn chỉ đạt `54.66%` Entity trên `WD-Ext` (thấp hơn `MetaNIR` `58.2%`), nhưng sự nhạy cảm cực lớn với việc chọn `m^z` hay `m^w` chứng tỏ trong Inductive, bài toán không chỉ là "có hay không có `Global`", mà là **cơ chế chọn lọc/gán trọng số động giữa ngữ cảnh nội sự kiện (`m^z`) và liên sự kiện (`m^w`) theo đặc trưng mật độ đa nguyên của từng đồ thị** (thứ mà `MetaNIR` xử lý một phần nhờ meta-learning theo tập và `ExtGNN`).

---

## 3. Tổng hợp trả lời Câu hỏi Nghiên cứu xuyên suốt cả 5 Bài báo

| Bài báo | Thiết kế `Local` (Nội sự kiện) | Thiết kế `Global` (Toàn đồ thị) | Điều kiện tỏa sáng (Bằng chứng thực nghiệm) | Điều kiện kịch trần / Sập hiệu năng (Bằng chứng thực nghiệm) |
| :--- | :--- | :--- | :--- | :--- |
| **HINGE** (WWW '20) | CNN tích chập riêng từng mảnh `(s,r,o)` và `(s,r,o,qr,qv)` | Không | Suy luận nhanh trên dữ liệu nhỏ; tách được từng qualifier rời rạc | **Kịch trần Transductive** (`0.492` trên `WD50K(100)`) vì không tương tác đa chiều giữa các qualifier; **sập Inductive** (`0.071-0.193`) do thiếu cầu nối cấu trúc toàn cục |
| **StarE** (EMNLP '20) | Transformer 2 lớp trên chuỗi qualifier + bộ mã hóa tổng hợp | CompGCN tích hợp qualifier trực tiếp vào nút chính | Tốt trên HKG hỗn hợp nhị phân + đa nguyên (`0.654` trên `WD50K(100)` theo bộ lọc riêng) | **Bão hòa ở >2 qualifiers** (nén toàn bộ qualifier vào một vector tổng hợp); không dự đoán được vai trò/qualifier value; **sập Inductive** (`0.079-0.204`) |
| **GRAN** (ACL '21) | Transformer 12 lớp có thiên kiến cạnh dị thể (`5` loại cạnh) | Không | **Dẫn đầu Transductive khi ngữ cảnh nội bộ đầy đủ** (`0.6402` S/O, `0.6890` All trên `WD50K(100)`); **kháng nhiễu `swap_1_qual` tốt nhất** ở bậc cao (`0.6067` ở `arity>=5`) | **Thua `UniHR` khi ngữ cảnh nội bộ bị khuyết** (`drop_all_qual`: `0.0762` vs `0.0817`; `WD50K` đầy đủ giàu bộ ba nhị phân); **chi phí gấp `2.77x` tham số**; **sập mạnh ở `arity>=3` Inductive** (`0.59%` FV trên `WD-Ext` ngay cả khi đã sửa bug optimizer của `MetaNIR`) |
| **MetaNIR** (COLING '25) | Đồ thị mẫu vai trò nội sự kiện (`m^z`, 7 mẫu) + tương tác vai trò | Đồ thị mẫu vai trò liên sự kiện (`m^w`, 9 mẫu) + `ExtGNN` + meta-learning | **Dẫn đầu Entity Inductive ổn định trên cả 3 tập** (`71.6% / 59.1% / 58.2%` 50c) nhờ tổng quát hóa sang nút/vai trò hoàn toàn chưa thấy | **Chưa tối ưu bằng bộ giải mã Masked Transformer ở Role Prediction** (thua `UniHR-LocalOnly` trên cả 3 tập); **độ khó thực tế bị che bởi giao thức `50-Cand`** (chuyển sang `Full-Vocab` sụt 30-37 điểm) |
| **UniHR** (AAAI '26) | Masked Transformer 2 lớp (có phân biệt cạnh/nút) | `HiDR` 2 lớp (`CompGCN + GATv2` trên siêu đồ thị) | **Cân bằng tốt nhất Transductive:** gọn hơn `GRAN` `2.77x`, **cứu viện mạnh gấp `2.4x` bản `LocalOnly` khi mất qualifier** (`drop_all_qual`), phá ngưỡng bão hòa `arity>=5` (`0.7730`); ở Inductive giúp **`arity>=3` Entity trên `WD-Ext` gấp `4.7x` `LocalOnly`** | **Nhạy hơn `GRAN` 12 lớp trước nhiễu `swap_1_qual`**; khi áp thẳng sang Inductive **bị sập nếu giữ `static init` (`JF-Ext` `22.3%`, `uboth` `2.8%`)**, làm giảm Role MRR so với `LocalOnly`, và bị `m^w` kéo tụt trên đồ thị chủ yếu nhị phân (`Wiki-Ext`) |

**Kết luận một câu cho toàn bộ dự án:**
Trong dự đoán liên kết N-ary KG, **`Local`** quyết định trần độ chính xác, khả năng kháng nhiễu cục bộ (`swap`) và độ sắc nét của dự đoán vai trò (`Role`), còn **`Global`** quyết định khả năng sống sót khi thiếu ngữ cảnh nội bộ (`drop` qualifier / dữ liệu giàu nhị phân) và khi thực thể/vai trò đều chưa từng thấy (`uboth`, `arity>=3` Inductive) - nhưng ở chế độ Inductive, `Global` chỉ phát huy tác dụng khi được chọn lọc đúng cấu trúc giữa mẫu nội sự kiện (`m^z`) và liên sự kiện (`m^w`) thay vì truyền tin đồng loạt.

---

## 4. Phụ lục - Dữ liệu gốc, Mã nguồn & Kiểm toán Tái lập

### 4.1 Tệp kết quả JSON gốc tải trực tiếp từ Kaggle
- **Mục 2A (Transductive `WD50K(100)`, Kaggle kernel `dathoang2006/dm-part2a-transductive-lg`, `4372.4s`, Tesla T4):**
  - [part2a_transductive_lg_results.json](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/outputs/dm-part2a-transductive-lg/part2a_out/part2a_transductive_lg_results.json)
  - [unihr_local_wd50k100_results.json](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/outputs/dm-part2a-transductive-lg/part2a_out/unihr_local_wd50k100_results.json)
- **Mục 2B (Inductive `JF-Ext` / `Wiki-Ext` / `WD-Ext`, Kaggle kernel `dathoang2006/dm-part2b-inductive-lg`, Tesla T4):**
  - [part2b_inductive_lg_results.json](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/outputs/dm-part2b-inductive-lg/part2b_out/part2b_inductive_lg_results.json)
  - [dm-part2b-inductive-lg.log](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/outputs/dm-part2b-inductive-lg/dm-part2b-inductive-lg.log)
- **Tham chiếu Bảng 1 & Bảng 2 (Mục 1):**
  - [results_table1_table2_report.md](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/results_table1_table2_report.md)
  - [unihr_inductive_results.json (mask=0.3 + GRAN)](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/outputs/dm-table2-unihr-inductive/table2_inductive/unihr_inductive_results.json)
  - [unihr_inductive_results.json (static mask=0.0)](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/outputs/dm-table2-unihr-static/table2_static/unihr_inductive_results.json)

### 4.2 Mã nguồn thuần PyTorch & Cấu hình chạy
- Mục 2A: [run_part2a_transductive_lg.py](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/kaggle/part2_transductive/run_part2a_transductive_lg.py) (`epochs=250`, `hidden_dim=200`, `local_layers=2`, `local_heads=4`, `batch_size=1024`, `lr=5e-4`, `seed=42`; nạp checkpoint Table 1 từ `dm-table1-unihr-wd50k100` và `dm-table1-gran-wd50k100` với sai số nạp lại `abs_diff <= 4e-6`).
- Mục 2B: [run_part2b_inductive_lg.py](file:///mnt/lamviec/PROJECTS/Data%20Mining/experiments/kaggle/part2_inductive/run_part2b_inductive_lg.py) (`epochs=200`, `patience=6`, `eval_every=10`, `hidden_dim=200`, `global_layers=2`, `local_layers=2`, `init_mask_rate=0.3`, `batch_size=512`, `lr=5e-4`, `num_sample_cand=50`, `eval_times=5`, `seed=42`).

### 4.3 Kết quả kiểm toán tự động (`0` lỗi)
- Kiểm tra toàn bộ trường số thực trên 4 file JSON (`p2a`, `p2b`, `t2i`, `t2s`): **`0` `NaN/Inf`**.
- Kiểm tra bất biến bộ lọc mẫu vai trò Mục 2B trên cả 3 tập (`train`, `valid_support`, `test_support`): `mz_only` chỉ chứa `etype in [0..6]`, `mw_only` chỉ chứa `etype in [7..15]`, `unihr_local_only` có đúng `global_encoder params = 0`.
- Kiểm tra bất biến đánh giá Mục 2B trên cả 9 lần chạy: `50-Cand MRR >= Full-Vocab MRR` đúng trên mọi nhóm (`entity`, `relation`, `total`, `uent`, `urel`, `uboth`, `arity2`, `arity3plus`).
- Kiểm tra bất biến Mục 2A: trên `arity = 3` (đúng 1 qualifier), kết quả `drop_1_qual == drop_all_qual` khớp tuyệt đối đến 4 chữ số thập phân ở cả 3 mô hình (`0.1004`, `0.0380`, `0.0954`).
