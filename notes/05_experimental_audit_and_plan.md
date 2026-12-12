# Kiểm toán So sánh Thực nghiệm (PDF-Verified) & Kế hoạch Tái hiện Thực nghiệm

> **Phạm vi tài liệu:**
> - **Phần A:** Ma trận kiểm toán tính khả so sánh 100% đối chiếu trực tiếp từ PDF của Survey (EMNLP 2025) và 5 bài báo trọng tâm (`HINGE`, `StarE`, `GRAN`, `MetaNIR`, `UniHR`), trả lời dứt điểm: *nhóm số liệu nào so sánh trực tiếp được, nhóm nào chỉ so kèm cảnh báo lịch sử, và những cặp nào TUYỆT ĐỐI KHÔNG được ghép chéo*.
> - **Phần B:** Kế hoạch thực nghiệm tái hiện khả thi trên Google Colab (T4 16GB / L4 24GB) kèm 2 gói kiểm định phân tích lỗi (Error Analysis & Stress Tests) nhằm xác minh trực tiếp các luận điểm cốt lõi trong mạch thuyết trình.
> - **Chuẩn hóa thuật ngữ:** Không dùng `NKG` gây nhập nhằng; luôn phân biệt rõ **N-ary KG**, **HKG** (Hyper-relational KG), **TKG** (Temporal KG), **HTKG** (Hyper-relational TKG), và **Nested KG** (Nested Factual KG).

---

## PHẦN A: Ma trận Kiểm toán Tính Khả so sánh (100% PDF-Verified)

### A.1. Bảng Tổng quan 5 Nhóm Dữ liệu & Mức độ Hợp lệ So sánh

| Nhóm | Kịch bản & Giao thức Đánh giá | Nguồn Bảng xác minh (PDF) | Các mô hình có mặt | Mức độ hợp lệ | Điều kiện / Cảnh báo bắt buộc khi trích dẫn |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **1A** | **Transductive HKG - Strict Context-Aware Filtering** (`WD50K`, `WikiPeople`; S/O & All; Full-vocab ranking) | **UniHR Table 1** (tr. 5, kế thừa giao thức chuẩn của HyperSAT 2025) | NaLP, StarE, GRAN, tNaLP, HyNT, ShrinkE, HAHE*, NYLON*, HyperSAT, **UniHR** | **Hợp lệ cao nhất (Khuyên dùng chính)** | Mọi mô hình được đánh giá cùng 1 giao thức lọc nghiêm ngặt theo đầy đủ `((h, r, ?), Q)`. Lưu ý: `WikiPeople` chỉ có **2.6%** facts có qualifier. |
| **1B** | **Transductive HKG - S/O Ranking trên tập sạch biến thiên tỷ lệ qualifier** (`WD50K`, `WD50K(33/66/100)`) | **StarE Table 3** (tr. 7352) & **Table 6** (tr. 7359) | Transformer (T/H), StarE (T/H), NaLP-Fix, **HINGE** | **Hợp lệ trực tiếp (HINGE vs StarE)** | Cùng nguồn chạy lại chính thức của nhóm StarE trên bộ dữ liệu sạch không rò rỉ main triple. **Không** trộn số `StarE = 0.349` ở bảng này với `StarE = 0.309` ở UniHR Table 1 (khác filter). |
| **2** | **Transductive HKG lịch sử** (`JF17K`, `WikiPeople`, `WikiPeople-`) | **HINGE Tables 2-5** (tr. 8-10); **StarE Tables 2 & 4** (tr. 7351, 7353); **GRAN Tables 1-5** (tr. 401-403) | m-TransH, RAE, NaLP, NaLP-Fix, **HINGE**, **StarE**, Hy-Transformer, **GRAN** | **Hợp lệ có cảnh báo nghiêm trọng** | `JF17K` rò rỉ **44.5%** main triple (xóa rò rỉ MRR tụt ~20 điểm); `WikiPeople-` chỉ có **2.6%** sự kiện có qualifier; khác biệt đếm `#Relations` giữa GRAN (`501/178`) và HINGE/StarE (`322/375`). |
| **3** | **Inductive N-ary KG (ILPN) - 50 Negative Candidates** (`JF-Ext`, `WIKI-Ext`, `WD-Ext`) | **MetaNIR Tables 1, 2, 3, 4, 7, 8** (tr. 8890-8892, 8896); **Survey Table 12** (tr. 28566) | NeuInfer, HINGE, StarE, GRAN, HAHE, ShrinkE, HyConvE, MaKEr, INGRAM, **MetaNIR** | **Hợp lệ nội bộ nhóm Inductive** | Dùng **50 negative candidates** (trung bình 5 lần chạy), không phải full-vocab. `WIKI-Ext`/`WD-Ext` chỉ có **2.9% / 2.0%** n-ary test facts. Có lỗi tính số học & in ấn nhỏ trong PDF gốc. |
| **4** | **Multi-paradigm, Compositional & Ablation** (`Nested KG`, `TKG`, `HTKG`, `wikimix`) | **UniHR Tables 2, 3, 4, 5, 6, 7, 10, 11** (tr. 6-7, 9-11) & **Fig. 6** (tr. 7) | QuatE, BiVE, NestE, TGeomE+, StarE, GRAN, HypeTKG, **UniHR** | **Hợp lệ nội bộ từng schema** | Sửa dứt điểm lỗi đánh máy cột giữa Table 4: nhãn in `DB15K (H)` thực chất là **`WD50K s/o`** (`0.348 / 0.482`). Không so chéo điểm giữa các loại KG khác nhau. |

---

### A.2. Kiểm toán Chi tiết Từng Nhóm (Kèm Dẫn chứng Bảng/Trang PDF)

#### Nhóm 1: So sánh Trực tiếp Hợp lệ nhất (Transductive HKG)

1. **Nhóm 1A - UniHR Table 1 (tr. 5, Strict Context-Aware Filtering):**
   - **Cơ chế lọc xác minh nguyên văn (UniHR Sec. Experiment Settings, tr. 5):** Chỉ lọc các sự kiện đúng trong tập dữ liệu thỏa mãn đầy đủ ngữ cảnh `((h, r, ?), (k_i : v_i)_{i=1}^m)` (không lọc lỏng theo `(h, r, ?)`). Nhóm UniHR trích thống nhất từ bộ kết quả chuẩn của `HyperSAT (2025)` và tự chạy lại `HAHE*`, `NYLON*`.
   - **Chuỗi tiến hóa có thể so trực tiếp trên `WD50K` (sạch, 13.6% qualifier):**
     - `WD50K s/o (MRR / H@1 / H@10)`: **StarE** (`0.309 / 0.234 / 0.452`) < **GRAN** (`0.329 / 0.259 / 0.465`) < **HAHE*** (`0.343 / 0.269 / 0.484`) < **HyperSAT** (`0.345 / 0.270 / 0.489`) < **UniHR** (`0.348 / 0.278 / 0.482`).
     - `WD50K all (MRR / H@1 / H@10)`: **GRAN** (`0.363 / 0.294 / 0.493`) < **HAHE*** (`0.378 / 0.306 / 0.515`) < **HyperSAT** (`0.380 / 0.306 / 0.520`) < **UniHR** (`0.382 / 0.313 / 0.517`). *(StarE không có cột `all` vì chỉ dự đoán S/O.)*
   - **Trên `WikiPeople` (2.6% qualifier):** `s/o MRR` đi từ **StarE** (`0.458`) -> **GRAN** (`0.477`) -> **HyperSAT** (`0.493`) -> **UniHR** (`0.496`) ~ **HAHE*** (`0.498`).

2. **Nhóm 1B - StarE Table 3 (tr. 7352, S/O Ranking trên `WD50K` và `WD50K(33/66/100)`):**
   - Đây là nguồn duy nhất đặt **HINGE** và **StarE** cạnh nhau trên bộ benchmark sạch `WD50K` với tỷ lệ qualifier kiểm soát được (`13.6% -> 31.2% -> 64.5% -> 100%`):
     - `WD50K`: **HINGE** (`0.243 / 0.176 / 0.377`) vs **StarE (H)** (`0.349 / 0.271 / 0.496`).
     - `WD50K(33)`: **HINGE** (`0.253 / 0.190 / 0.372`) vs **StarE (H)** (`0.331 / 0.268 / 0.451`).
     - `WD50K(66)`: **HINGE** (`0.378 / 0.307 / 0.512`) vs **StarE (H)** (`0.481 / 0.420 / 0.594`).
     - `WD50K(100)`: **HINGE** (`0.492 / 0.417 / 0.636`) vs **StarE (H)** (`0.654 / 0.588 / 0.777`).
   - Kết luận hợp lệ: Khi mật độ qualifier tăng dần đến 100%, khoảng cách vượt trội của GNN toàn đồ thị + 1-N Transformer (`StarE`) so với CNN tách bộ năm (`HINGE`) mở rộng cực rõ (`+0.162` MRR và `+0.171` H@1 trên `WD50K(100)`).

#### Nhóm 2: So sánh Trực tiếp Có Cảnh báo Lịch sử (`JF17K` & `WikiPeople` / `WikiPeople-`)

- **Phạm vi đối chiếu:** HINGE Tables 2-5 (tr. 8-10), StarE Tables 2 & 4 (tr. 7351, 7353), GRAN Tables 1-3 (tr. 401-402).
  - Trên `JF17K` (S/O MRR / H@1 / H@10): **HINGE** (`0.449 / 0.361 / 0.624`) < **StarE (H)** (`0.574 / 0.496 / 0.725`) < **GRAN-hete** (`0.617 / 0.539 / 0.770`).
  - Trên `WikiPeople-` (S/O MRR / H@1 / H@10): **HINGE** (`0.476 / 0.415 / 0.585`) < **StarE (H)** (`0.491 / 0.398 / 0.648`) < **GRAN-hete** (`0.503 / 0.438 / 0.620`).
- **Ba cảnh báo vệ sinh dữ liệu & kiểm toán PDF bắt buộc phải nêu khi trình bày bảng này:**
  1. **Rò rỉ dữ liệu nghiêm trọng trên `JF17K` (StarE Sec. 5 & Table 4, tr. 7350, 7353):** Khoảng **44.5%** test facts của `JF17K` có cùng main triple `(s, r, o)` với train facts. Khi StarE loại bỏ leakage này (`JF17K cleaned`), MRR của `StarE (H)` rơi mạnh từ **`0.574 -> 0.376`** (-19.8 điểm) và `Transformer (T)` rơi từ **`0.534 -> 0.334`** (-20.0 điểm). Do đó điểm số cao trên `JF17K` (kể cả `0.656` All MRR của GRAN) bị thổi phồng do học thuộc bộ ba chính.
  2. **Sự thống trị của triple-only trên `WikiPeople` / `WikiPeople-` (HINGE Table 1-2, tr. 6, 8; StarE Sec. 5, tr. 7350):** Sau khi lọc bỏ literals (~13% sự kiện gốc), chỉ còn đúng **2.6%** sự kiện có qualifier (`9,482 / 369,866`), và ~80% trong số đó chỉ có 1 qualifier. Minh chứng trực tiếp từ HINGE Table 2 (tr. 8): mô hình triple-only **`ConvE (Basic)`** đạt MRR **`0.4781`** và H@10 **`0.6533`**, cao hơn cả **`HINGE`** (`0.4763` và `0.5846`), dù HINGE thắng ở H@1 (`0.4154` vs `0.3666`).
  3. **Khác biệt cách đếm `#Relations` và sai số nhỏ trong bảng gốc:**
     - `GRAN Table 1` (tr. 401) báo cáo `JF17K` có `501` relations và `WikiPeople-` có `178` relations; trong khi `HINGE Table 1` (tr. 6) và `StarE Table 1` (tr. 7350) ghi `322` và `375` (do quy ước đếm/ánh xạ thuộc tính khác nhau của mã nguồn gốc).
     - `HINGE Table 1` có lệch cộng tổng trên WikiPeople: Train `280,520 + 7,389 = 287,909` (lệch 9 so với `287,918`); Test `36,597 + 971 = 37,568` (lệch 18 so với `37,586`); và Sec. 4.4 (tr. 9) viết nhầm tỷ lệ hyper-relational test của JF17K là `73.6%` thay vì `57.6%` trong Table 1.
     - `StarE` có độ lệch nhỏ `0.537` (Table 2) vs `0.534` (Table 4) cho `Transformer (T)` trên JF17K.

#### Nhóm 3: So sánh Trực tiếp Inductive (`JF-Ext`, `WIKI-Ext`, `WD-Ext`)

- **Phạm vi đối chiếu:** MetaNIR Tables 1, 2, 3, 4, 7, 8 (tr. 8890-8892, 8896) và Survey Table 12 (tr. 28566).
  - *Entity Prediction (Table 2, MRR / H@1 / H@10%):*
    - `JF-Ext`: HINGE (`0.193 / 12.2 / 31.6`), StarE (`0.181 / 11.4 / 26.0`), GRAN (`0.215 / 12.7 / 33.6`), INGRAM (`0.474 / 33.5 / 74.0`) vs **MetaNIR** (**`0.716 / 63.4 / 90.3`**).
    - `WIKI-Ext`: HINGE (`0.071`), StarE (`0.204`), GRAN (`0.177`), INGRAM (`0.354 / 26.1 / 52.0`) vs **MetaNIR** (**`0.591 / 45.5 / 90.4`**).
    - `WD-Ext`: HINGE (`0.076`), StarE (`0.079 / 2.1 / 13.1`), GRAN (`0.066 / 0.6 / 12.7`), INGRAM (`0.265 / 16.3 / 50.8`) vs **MetaNIR** (**`0.582 / 43.3 / 90.1`**).
  - *Phân rã loại unseen trên `WD-Ext` (Table 3, MRR):* MetaNIR vượt INGRAM ở cả `u_ent` (`0.633` vs `0.270`), `u_both` (`0.549` vs `0.264`), và `u_rel` (`0.283` vs `0.167` - cho thấy unseen role đơn thuần vẫn là ca khó nhất).
  - *Role Prediction (Table 7, MRR):* MetaNIR dẫn đầu trên cả 3 tập (`JF-Ext 0.597`, `WIKI-Ext 0.857`, `WD-Ext 0.650`).
- **Ba cảnh báo kiểm toán bắt buộc đối với MetaNIR:**
  1. **Giao thức 50 negative candidates (MetaNIR Sec. 6.1, tr. 8891):** Mỗi query fact chỉ xếp hạng đáp án đúng trong **50 ứng viên âm lấy mẫu ngẫu nhiên** (trung bình 5 lần chạy), dễ hơn rất nhiều so với full-vocabulary ranking (chấm trên `34,825 - 47,155` thực thể) của StarE, GRAN, UniHR. Ngoài ra, tập test của MetaNIR rất nhỏ (`|E^{te}| = 1,183 - 1,854`).
  2. **Độ thưa n-ary cực lớn trên `WIKI-Ext` và `WD-Ext` (MetaNIR Table 1, tr. 8890):** Tỷ lệ sự kiện n-ary ($N$) trên `WIKI-Ext` chỉ là `2.1%` train / **`2.9%` test**, và trên `WD-Ext` chỉ là `1.0%` train / **`2.0%` test** (97-98% là bộ ba nhị phân!). Chỉ có `JF-Ext` có mật độ n-ary cao (`54.0%` train / `21.0%` test). Vì vậy, điểm số cao trên `WD-Ext` chưa chứng minh được sức mạnh trên sự kiện nhiều qualifier nếu không tách riêng `arity >= 3` (đây là mục tiêu chính của **Gói Thực nghiệm B** bên dưới).
  3. **Sai sót số học & in ấn phát hiện trong PDF gốc MetaNIR:**
     - Sec. 6.2 (tr. 8891) ghi mức cải thiện tương đối MRR trên `WIKI-Ext` là `93.3%`, nhưng phép tính đúng từ Table 2 là $(0.591 - 0.354) / 0.354 = \mathbf{66.95\%}$ (JF-Ext `51.05%` và WD-Ext `119.62%` là đúng).
     - Appendix D Table 7 (tr. 8896): dòng `WIKI-Ext` của `NeuInfer` và `ShrinkE` trùng nhau từng chữ số (`0.346 / 35.0 / 33.5 / 31.7`).
     - Appendix D Table 8 (tr. 8896): dòng `-Update` của `JF-Ext` và `WD-Ext` trùng nhau hệt nhau (`0.165 / 47.1 / 26.6 / 4.0`), và ô `-Role feature` JF-Ext H@10 in thừa dấu chấm `.62.9`.

#### Nhóm 4: Multi-paradigm, Compositional & Ablation (UniHR & Survey)

- **Nested KG (UniHR Table 2 & Appendix A Tables 6-7, tr. 6, 9-10):**
  - Base LP MRR: `UniHR (Trf)` dẫn đầu trên `FBH` (`0.401` vs NestE `0.371`) và `DBHE` (`0.296` vs NestE `0.289`; riêng `UniHR + ConvE (s_f)` đạt `0.307`).
  - Triple Prediction MRR: `UniHR (Trf)` dẫn đầu trên `FBH` (`0.946` vs NestE `0.922`) và ngang bằng trên `DBHE` (`0.862`), nhưng tụt trên `FBHE` (`0.793` vs NestE `0.851`) - cần đổi sang `UniHR + ConvE` mới vượt lên `0.909` (lưu ý Appendix A tr. 9 viết nhầm chênh lệch này là `0.58 (6.4%)` thay vì đúng `0.058 (6.8%)`).
- **TKG & HTKG (UniHR Table 3 & Table 5, tr. 6-7):**
  - `wikidata12k` (TKG): `UniHR` đạt MRR `0.334` / H@1 `0.242` / H@3 `0.368` (nhỉnh hơn TGeomE+ `0.333`, nhưng thua H@10 `0.527` vs `0.546`).
  - `WiKi-hy` & `YAGO-hy` (HTKG): `UniHR` đạt MRR **`0.692`** và **`0.841`**, vượt cả `StarE` (`0.565 / 0.765`), `GRAN` (`0.661 / 0.808`) lẫn mô hình chuyên biệt `HypeTKG` (`0.687 / 0.832`), dù thua nhẹ H@1 trước `HypeTKG` (`0.626` vs `0.633`; `0.810` vs `0.817`).
- **Ablation & Xác minh dứt điểm lỗi cột `DB15K (H)` (UniHR Table 4, tr. 6):**
  - Nhãn in trên PDF là `DB15K (H)`, nhưng `DB15K` không hề tồn tại trong Table 8 (9 bộ dữ liệu của bài báo) và điểm đầy đủ của `UniHR` tại cột này (`0.348` MRR / `0.482` H@10) **khớp chính xác 100%** với **`WD50K s/o`** trong Table 1. Khi trình bày trên slide, ghi rõ là **`WD50K s/o` *(PDF in nhầm `DB15K (H)`)***.
- **Joint Training trên `wikimix` (UniHR Table 10-11, tr. 11):** Huấn luyện chung giảm Mean Rank **17.1%** trên `WikiPeople*` (`835.8 -> 692.7` s/o; `829.0 -> 686.5` all) và **39.7%** trên `wikidata12k*` (`818.7 -> 493.6`). *(Lưu ý: thân bài tr. 7 đảo nhãn tham chiếu giữa Fig. 4a và 4b; Appendix C đảo nhãn giữa Table 10 và Table 11.)*
- **Cảnh báo bất thường trong Survey Table 11 (tr. 28566, Few-shot `WikiAnimals`):** Giá trị in trong PDF có lỗi phi logic `Hits@1 > Hits@10` (`StarE: 0.233 > 0.215`; `HANCL: 0.288 > 0.258`). Tuyệt đối không trích cột `WikiAnimals` để so sánh.

---

### A.3. Danh sách Các Cặp TUYỆT ĐỐI KHÔNG Ghép Chéo Số Trực Tiếp

| STT | Cặp số liệu dễ bị nhầm khi ghép chéo | Nguyên nhân bản chất không thể so trực tiếp | Cách xử lý đúng trên Slide / Báo cáo |
| :---: | :--- | :--- | :--- |
| **1** | **StarE trên WD50K trong bài gốc (`0.349` MRR, StarE Table 3)** vs **UniHR / StarE trên WD50K trong UniHR Table 1 (`0.348` / `0.309` MRR)** | Khác biệt **Relaxed Filtering** (lọc theo `(h, r, ?)`) vs **Strict Context-Aware Filtering** (lọc theo `((h, r, ?), Q)`). Tương tự: **HAHE trên WD50K** ở Survey Table 4 (`0.402` MRR) vs UniHR Table 1 (`0.343` s/o, `0.378` all); **GRAN trên WikiPeople-** ở GRAN Table 2 (`0.503`) vs UniHR Table 1 (`0.477`). | Tách làm 2 bảng rõ ràng: Bảng HINGE vs StarE trích nguyên từ StarE Table 3; Bảng StarE vs GRAN vs HAHE vs UniHR trích nguyên từ UniHR Table 1 (strict). |
| **2** | **MetaNIR trên `WD-Ext` (`0.582` MRR, MetaNIR Table 2)** vs **UniHR / StarE trên `WD50K` (`0.348` / `0.309` MRR)** | Khác đồng thời 3 trục: (i) **50 negative candidates** vs **full-vocabulary ranking** (47,155 thực thể); (ii) **Inductive** vs **Transductive**; (iii) Quy mô `WD-Ext` chỉ có `1,183` test entities và `2.0%` n-ary test facts. | Để MetaNIR ở slide Inductive riêng biệt, chỉ so sánh nội bộ với các baseline được chạy cùng giao thức 50-neg trong MetaNIR Table 2 & 3. |
| **3** | **HINGE / StarE / GRAN trên `JF17K` gốc** vs **bất kỳ mô hình nào trên `WD50K`** | `JF17K` gốc rò rỉ **44.5%** main-triple giữa train và test, đẩy MRR tăng giả ~20 điểm (`0.574 -> 0.376` khi làm sạch). | Chỉ dùng `JF17K` để minh họa lịch sử và cảnh báo data leakage; lấy `WD50K` làm thước đo chính cho Transductive HKG. |
| **4** | **Subject/Object Ranking (`s/o`)** vs **All-Entity Ranking (`all`)** trên cùng bộ dữ liệu | Dự đoán qualifier values thường dễ hơn dự đoán Subject/Object nên điểm `all` luôn cao hơn `s/o` (vd. trên WD50K, UniHR đạt `0.382` all vs `0.348` s/o; GRAN đạt `0.363` all vs `0.329` s/o). | Luôn ghi rõ nhãn `s/o` hay `all` ở tiêu đề cột; khi so với StarE (chỉ có `s/o`), chỉ lấy cột `s/o` của GRAN và UniHR. |
| **5** | **Điểm số xuyên schema (`Nested KG` FBH/FBHE vs `TKG` wikidata12k vs `HTKG` WiKi-hy vs `HKG` WD50K)** | Tập ứng viên, mật độ đồ thị và bản chất truy vấn hoàn toàn khác nhau (vd. Triple Prediction trên FBH chỉ xếp hạng trong tập atomic facts, MRR lên tới `0.946`, không thể so với `0.348` trên WD50K). | Đánh giá từng loại KG theo từng khối riêng trong bảng Multi-paradigm của UniHR. |

---

## PHẦN B: Kế hoạch Tái hiện Thực nghiệm & Phân tích Lỗi (Colab Runbook)

### B.1. Bảng Đánh giá Tính Khả thi của 5 Kho Mã nguồn Chính thức

| Mô hình | Kho mã nguồn chính thức (từ PDF) | Stack kỹ thuật gốc | Mức độ khả thi trên Colab (T4 16GB / L4 24GB) | Chiến lược xử lý thực tế cho nhóm |
| :--- | :--- | :--- | :---: | :--- |
| **StarE** | `https://github.com/migalkin/StarE` | PyTorch `2.1.1`, PyG `2.4.0` (đã có cập nhật hiện đại), bộ dữ liệu sạch `WD50K` & `WD50K(33/66/100)` sẵn sàng | **Rất cao** | **Chạy chính (Gói A).** Dùng trực tiếp bộ dữ liệu sạch `WD50K` / `WD50K(100)` từ repo để làm mốc chuẩn chung cho cả StarE và UniHR. |
| **MetaNIR** | `https://github.com/JiyaoWei/MetaNIR` | PyTorch `1.9.1` (dễ nâng cấp lên PyTorch 2.x), dataset nhỏ `3K-5K` facts (`JF-Ext`, `WIKI-Ext`, `WD-Ext`) | **Rất cao (nhanh nhất)** | **Chạy chính (Gói B).** Chạy toàn bộ `JF-Ext` và `WD-Ext` chỉ trong vài chục phút đến vài giờ trên Colab T4, kèm script stress-test arity và full-ranking. |
| **UniHR** | `https://github.com/zjukg/UniHR` | PyTorch `1.10`, PyG `2.1` (tương thích PyTorch 2.x + PyG 2.4+ với chỉnh nhỏ API) | **Trung bình - Cao** | **Chạy chính (Gói A).** Giảm `batch_size` mặc định từ `2048` xuống **`256` hoặc `512`** (kèm gradient accumulation 4 bước nếu cần) để tránh OOM trên T4 16GB / L4 24GB. |
| **HINGE** | `https://github.com/eXascaleInfolab/HINGE_code/` | PyTorch `1.4` / TensorFlow `2.2` (legacy 2020, phụ thuộc cũ, chạy 1-1 scoring rất chậm) | **Thấp (Legacy)** | **Không ưu tiên chạy lại.** Kết quả HINGE trên `WD50K(33/66/100)` đã được StarE tái hiện chuẩn ở Table 3; tốn thời gian sửa dependency cũ không mang lại thêm insight mới. |
| **GRAN** | `https://github.com/PaddlePaddle/Research/tree/master/KG/ACL2021_GRAN` | PaddlePaddle `1.5` / CUDA `9.0` (không tương thích GPU Colab CUDA 11.8/12.x) | **Không tương thích nguyên bản** | **Dùng thay thế sạch bằng PyTorch:** (1) Chạy ablation của UniHR với **tắt Inter-fact MP (`--global_layers 0`)** trên đúng cùng strict context-aware filter để mô phỏng chính xác cài đặt *local-only / global-blind* kiểu GRAN; (2) Nếu muốn chạy đúng mã nguồn GRAN PyTorch, lấy module PyTorch GRAN có sẵn trong repo `MetaNIR` hoặc `LHRLAB/HAHE`. |

---

### B.2. Gói Thực nghiệm A - Transductive: Kiểm toán Local-vs-Global, Filtering & Arity Slicing

#### 1. Mục tiêu kiểm chứng trong mạch truyện
1. **Kiểm chứng chênh lệch giao thức lọc (Strict vs Relaxed Filtering):** Trên **cùng 1 checkpoint đã huấn luyện** của StarE và UniHR trên `WD50K(100)` (hoặc `WD50K`), chấm điểm 2 lần bằng hai bộ lọc: `relaxed (h, r, ?)` vs `strict ((h, r, ?), Q)` để định lượng chính xác độ lệch MRR (giải thích tại sao StarE gốc báo `0.349` nhưng UniHR Table 1 báo `0.309`).
2. **Kiểm chứng luận điểm Local vs Global trên cùng phần cứng:** So sánh công bằng **StarE (H)** (Global GNN + Vanilla Trf), **UniHR (Local-only / `--global_layers 0`)** (xấp xỉ GRAN: chỉ có intra-fact attention, bỏ inter-fact global GNN), và **UniHR (Full: Intra + Inter-fact)** trên cùng 1 GPU (Colab L4 hoặc T4) với **cùng strict context-aware filter**.
3. **Phân tích lỗi theo Arity (Arity Slicing - điểm đóng góp riêng của nhóm):** Các bài báo gốc chỉ báo cáo MRR trung bình toàn tập (hoặc chỉ tách thô `n=2` vs `n>2` như GRAN Table 5). Nhóm viết script đánh giá tách MRR / Hits@1 / Hits@10 theo từng bậc: **`arity = 2`**, **`arity = 3`**, **`arity = 4`**, và **`arity >= 5`** để kiểm chứng trực tiếp:
   - Hiện tượng StarE bão hòa sau 2 qualifiers (`arity >= 4`, StarE Fig. 4) có thật sự bị UniHR phá vỡ không?
   - Liệu tắt global inter-fact MP (`--global_layers 0`) làm tụt mạnh ở `arity = 2` (ít thông tin nội bộ, cần ngữ cảnh toàn đồ thị) hay ở `arity >= 4`?
4. **Đo chi phí phần cứng công bằng:** Ghi log **thời gian/epoch (giây)** và **Peak VRAM (`torch.cuda.max_memory_allocated()`)** trên cùng 1 GPU cho cả 3 cấu hình.
5. *(Tùy chọn mở rộng nếu dư thời gian Colab):* Chạy StarE trên **`JF17K` gốc** vs **`JF17K` đã lọc trùng main triple** để tự tay tái hiện cú rơi ~20 điểm MRR (StarE Table 4).

#### 2. Quy trình chạy từng bước trên Google Colab (T4 16GB / L4 24GB)

- **Bước A.1 - Chuẩn bị môi trường chuẩn chung:**
  - Chọn Runtime GPU **L4 (24GB)** (khuyên dùng cho `WD50K`) hoặc **T4 (16GB)** (chạy rất mượt `WD50K(100)`).
  - Cài đặt PyTorch + PyG tương thích CUDA của Colab (vd. `torch==2.1.2+cu121`, `torch-geometric==2.4.0`), gắn Google Drive (`/content/drive/MyDrive/dm_nary_exp/`) để lưu checkpoint, tránh mất dữ liệu khi Colab ngắt phiên.
- **Bước A.2 - Chuẩn bị dữ liệu sạch & Export chung:**
  - Clone `https://github.com/migalkin/StarE`, tải bộ `WD50K` và `WD50K(100)` (ưu tiên chạy hoàn chỉnh trên **`WD50K(100)`** trước: `22,738` train / `3,279` valid / `5,297` test, 100% sự kiện có qualifier, chạy chỉ tốn ~1-2 giờ; sau đó mở rộng sang `WD50K` full nếu đủ GPU hours).
  - Viết script chuyển đổi format `WD50K(100)` (và `WD50K`) sang đúng cấu trúc đầu vào HiDR của `zjukg/UniHR` để đảm bảo **cùng 100% tập train/valid/test và cùng bảng ánh xạ entity/relation ID**.
- **Bước A.3 - Huấn luyện 3 cấu hình & Ghi log phần cứng:**
  1. **Run A1 (`StarE`):** Chạy `StarE (H) + Transformer (H)` với cấu hình chuẩn (`emb_dim=200`, `num_layers=2`, `alpha=0.8`, `batch_size=128`, `lr=1e-4`, `epochs=200-400` với early stopping trên valid MRR). Ghi `sec/epoch`, `peak_vram_gb`.
  2. **Run A2 (`UniHR-Full`):** Clone `https://github.com/zjukg/UniHR`, giảm `batch_size` từ `2048` -> **`256`** (T4) hoặc **`512`** (L4), điều chỉnh `lr` tương ứng nếu cần, bật cả `intra-fact` và `inter-fact` HiSL. Ghi `sec/epoch`, `peak_vram_gb`.
  3. **Run A3 (`UniHR-LocalOnly`):** Chạy lại đúng cấu hình Run A2 nhưng **tắt inter-fact message passing** (giữ nguyên `intra-fact` GAT + Masked Transformer Decoder, đặt số lớp inter-fact = `0` theo ablation `w/o inter-fact MP` trong UniHR Table 4).
- **Bước A.4 - Script Đánh giá Thống nhất & Arity Slicing (Python post-evaluation):**
  - Xuất danh sách ranking/điểm số dự đoán trên tập test của cả 3 run (với bài toán S/O để so sánh trực tiếp StarE vs UniHR-Local vs UniHR-Full, và thêm bài toán All-entity cho 2 bản UniHR).
  - Tính đồng thời 2 bảng:
    1. **Filter Audit Table:** `Strict Context-Aware MRR/H@1/H@10` vs `Relaxed Main-Triple MRR/H@1/H@10` trên cùng checkpoint -> đo chênh lệch $\Delta_{\text{filter}}$.
    2. **Arity Slicing Table:** Gom nhóm test queries theo `arity = 2 + len(qualifiers)` thành 4 bucket: `arity = 2` (trên `WD50K`), `arity = 3` (1 qual), `arity = 4` (2 quals), `arity >= 5` (>=3 quals) -> vẽ biểu đồ đường MRR theo arity cho 3 mô hình.

---

### B.3. Gói Thực nghiệm B - Inductive: Kiểm định Độ thưa N-ary & Stress-test 50-Neg trên MetaNIR

#### 1. Mục tiêu kiểm chứng trong mạch truyện
- Từ kiểm toán PDF ở Phần A, ta phát hiện 2 nghi vấn cực kỳ sắc bén về kết quả rất cao của `MetaNIR` (`0.582` MRR trên `WD-Ext`):
  1. `WD-Ext` chỉ có **`1.0%` train / `2.0%` test** sự kiện n-ary (98% là bộ ba nhị phân!). Liệu khoảng cách áp đảo của MetaNIR trên `WD-Ext` có thực sự giữ vững trên nhóm **True N-ary (`arity >= 3`)**, hay chủ yếu do 98% bộ ba nhị phân kéo lên?
  2. MetaNIR đánh giá bằng **50 negative candidates** trên tập thực thể rất nhỏ (`|E^{te}| = 1,183` trên `WD-Ext`, `1,854` trên `JF-Ext`). Khi chuyển sang **Full-vocabulary ranking** (xếp hạng trên toàn bộ `|E^{te}|`), MRR của MetaNIR và baseline `GRAN` / `StarE` biến động mạnh cỡ nào?

#### 2. Quy trình chạy từng bước trên Google Colab (T4 16GB là dư sức)

- **Bước B.1 - Chuẩn bị môi trường & dữ liệu:**
  - Clone `https://github.com/JiyaoWei/MetaNIR` trên Colab T4. Kiểm tra và vá nhẹ bất kỳ lỗi tương thích PyTorch 2.x nào (nếu có, vd. kiểu dữ liệu index tensor hoặc API `torch.load`).
  - Xác nhận thống kê thực tế của 2 bộ dữ liệu đối cực nằm sẵn trong repo:
    - **`JF-Ext`:** Giàu n-ary (`54.0%` train, `21.0%` test, `94.5%` unseen entities, `82.5%` unseen roles).
    - **`WD-Ext`:** Cực thưa n-ary (`1.0%` train, `2.0%` test, `93.0%` unseen entities, `56.5%` unseen roles).
- **Bước B.2 - Huấn luyện MetaNIR & 1-2 Baseline đối chứng:**
  - **Run B1 (`MetaNIR` trên `JF-Ext` và `WD-Ext`):** Dùng cấu hình mặc định trong bài (`dim = 512`, `2` tầng GNN theo Fig. 4; nếu cần giảm thời gian thử nghiệm nhanh, chạy 3 seeds thay vì 5 seeds và ghi rõ số seed).
  - **Run B2 (Ablation `-Update` của MetaNIR trên `JF-Ext` & `WD-Ext`):** Tái hiện cú sụt thảm từ `0.582 -> 0.166` (Table 4) và đồng thời kiểm chứng nghi vấn lỗi in ấn trùng lặp dòng `-Update` trong Table 8 (Appendix D) của PDF gốc!
- **Bước B.3 - Script Đánh giá 3 Chiều Slicing (Error Analysis & Stress Test):**
  - Can thiệp nhẹ vào hàm `evaluate()` của `MetaNIR` để lưu rank từng test query kèm metadata `(arity, unseen_type)` rồi tổng hợp 3 bảng:
    1. **Arity Slicing (`Binary arity=2` vs `True N-ary arity>=3`):** Tính riêng MRR / H@1 / H@10 trên `JF-Ext` và `WD-Ext`. *Kỳ vọng kiểm chứng:* So sánh chênh lệch hiệu năng giữa binary và true n-ary để kết luận MetaNIR mạnh thực sự trên đa nguyên hay bị chi phối bởi bộ ba nhị phân.
    2. **Unseen Slicing (`u_ent` vs `u_rel` vs `u_both`):** Tách 3 nhóm truy vấn trên cả `JF-Ext` và `WD-Ext` (bổ sung cho bài gốc chỉ báo cáo Table 3 trên `WD-Ext`), phân tích lỗi tại sao `u_rel` luôn thấp nhất (`0.283` trên `WD-Ext`).
    3. **Candidate Pool Stress Test (`K_neg = 50` vs `K_neg = 500` vs `Full-vocab |E^{te}|`):** Vì `|E^{te}|` chỉ khoảng `1,183 - 1,854`, chạy đánh giá full-vocab trên checkpoint đã huấn luyện chỉ tốn **< 5 phút**. Kết quả cho thấy chính xác mức độ "nới lỏng" của giao thức 50-neg trong bài gốc!

---

### B.4. Ma trận Liên kết: Luận điểm Mạch truyện <-> Thí nghiệm Kiểm chứng

| Luận điểm cần chứng minh / phản biện trong Báo cáo | Gói thí nghiệm | Chỉ số đầu ra & Biểu đồ dự kiến | Tiêu chí xác nhận hoặc bác bỏ (Falsification Criteria) |
| :--- | :---: | :--- | :--- |
| **1. Strict vs Relaxed filtering tạo sai lệch lớn trên WD50K** | Gói A (Bước A.4) | Bảng $\Delta_{\text{filter}}$ trên cùng checkpoint StarE & UniHR | Nếu $\Delta_{\text{MRR}} \ge 0.02$, xác nhận trực tiếp nguyên nhân chênh `0.349` vs `0.309` và bảo vệ tính hợp lý của Audit Matrix. |
| **2. Kết hợp Intra-fact + Inter-fact (UniHR) vượt cả Global-only (StarE) lẫn Local-only (`--global_layers 0`)** | Gói A (Run A1-A3) | Bảng MRR/H@1/H@10 + Biểu đồ đường **MRR theo `arity = 2, 3, 4, >=5`** + Bảng `sec/epoch` & `Peak VRAM` | Kiểm tra xem `UniHR-Full` có thực sự vượt `StarE` ở vùng `arity >= 4` (vượt ngưỡng bão hòa 2 qualifiers) mà không tốn VRAM/thời gian quá mức không. |
| **3. Sức mạnh Inductive của MetaNIR có bền vững trên True N-ary (`arity >= 3`) và khi bỏ giao thức 50-neg không?** | Gói B (Bước B.3) | Bảng tách `arity=2` vs `arity>=3`, bảng `u_ent/u_rel/u_both`, và đường cong suy giảm MRR theo `K_neg = 50 -> 500 -> Full` | Nếu trên `WD-Ext` (`arity>=3`) hoặc ở `Full-vocab`, MRR của MetaNIR giảm sâu đột biến, ta có bằng chứng định lượng cực đắt giá để phản biện benchmark inductive hiện hành ở Phần 5. |
| **4. Tầng GNN Update là lõi sống còn của MetaNIR** | Gói B (Run B2) | Đối chiếu `MetaNIR` vs `-Update` trên `JF-Ext` & `WD-Ext` (Entity & Role) | Xác minh trực tiếp mức sụt `> 0.40` MRR khi bỏ GNN Update và giải tỏa nghi vấn lỗi chép trùng dòng trong Table 8 PDF gốc. |
