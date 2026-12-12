# Thiết kế Slide & Kịch bản Thuyết trình - Phần 4 (Thực nghiệm & Đối chiếu) và Phần 5 (Tổng kết & Hướng mở)

> **Quy tắc trình bày thống nhất:**
> - Mỗi slide tuân thủ đúng 4 mục: **Mục tiêu** -> **Nội dung hiển thị trên slide** (tối giản chữ, ưu tiên bảng/sơ đồ) -> **Diễn giải miệng** -> **Câu nối**.
> - Không dùng viết tắt `NKG` gây nhập nhằng; luôn ghi rõ **N-ary KG**, **HKG**, **TKG**, **HTKG**, **Nested KG**.
> - Mọi con số trích dẫn đều đã kiểm chứng 100% từ PDF gốc; các ô chờ kết quả tự chạy lại của nhóm được đánh dấu rõ `[SLOT THỰC NGHIỆM NHÓM]`.

---

## PHẦN 4: KẾT QUẢ THỰC NGHIỆM & ĐỐI CHIẾU

### Slide 4.1 - Độ đo Đánh giá & Kiểm toán Vệ sinh Dữ liệu (Dataset Hygiene)

- **Mục tiêu:** Thiết lập thước đo chuẩn (`MRR`, `Hits@K`) và chỉ ra ngay 3 "cạm bẫy dữ liệu" kinh điển trong các bộ benchmark N-ary KG để người nghe không bị đánh lừa bởi các con số cao giả tạo.

- **Nội dung hiển thị trên slide:**
  - **Khung trên (Công thức 2 độ đo chính - Survey Eq. 1-2, tr. 28564):**
    $$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}, \qquad \text{Hits@K} = \frac{|\{q \in Q : \text{rank}_q \le K\}|}{|Q|}$$
    *(Ghi chú nhỏ: Survey EMNLP 2025 không định nghĩa Mean Rank hay Filtered setting; giao thức lọc cần kiểm chứng trực tiếp từ từng bài gốc.)*
  - **Bảng trọng tâm - 3 "Cạm bẫy" Benchmark đã kiểm chứng từ PDF:**

| Bộ dữ liệu | Quy mô (`#Facts` / `Arity`) | Tỷ lệ n-ary (`w/ Quals`) | Cạm bẫy phát hiện từ bài báo gốc | Hệ quả định lượng |
| :--- | :---: | :---: | :--- | :--- |
| **JF17K** (Freebase) | 100,947 / `2-6` | 45.9% | **~44.5% test facts trùng main triple với train** (StarE Sec. 5) | Xóa rò rỉ -> MRR của StarE rơi **`0.574 -> 0.376`** (-19.8 điểm) |
| **WikiPeople-** (Wikidata) | 369,866 / `2-7` | **2.6%** | 97.4% là bộ ba thuần; ~80% qualifier chỉ có 1 cặp | Triple-only **`ConvE (Basic)`** đạt MRR `0.4781` > HINGE `0.4763` |
| **WIKI-Ext / WD-Ext** (Inductive) | 19,998 / 14,157 *(tổng 4 split)* | **2.9% / 2.0%** *(test)* | 97-98% truy vấn kiểm thử là bộ ba nhị phân | Cần tách riêng `arity >= 3` khi đánh giá năng lực n-ary |
| **WD50K** (Wikidata sạch) | 236,507 / `2-67` | **13.6%** *(và bản 33/66/100)* | Đã xóa trùng main triple (rò rỉ nghịch đảo còn < 4%) | **Thước đo chuẩn sạch nhất** cho Transductive HKG |

- **Diễn giải miệng:**
  - Trước khi xem bất kỳ bảng điểm nào, ta cần kiểm tra hai thứ: thước đo và vệ sinh dữ liệu. Toàn bộ lĩnh vực dùng 2 độ đo xếp hạng chính là MRR và Hits@K (càng gần 1 càng tốt).
  - Tuy nhiên, nếu chỉ nhìn điểm số thô mà không kiểm toán dữ liệu, ta sẽ rơi vào 3 cạm bẫy lớn. Thứ nhất, `JF17K` bị rò rỉ tới 44.5% bộ ba chính giữa tập train và test - xóa rò rỉ đi là MRR của StarE rơi tự do gần 20 điểm từ `0.574` xuống `0.376`. Thứ hai, `WikiPeople-` sau khi lọc bỏ literals chỉ còn đúng 2.6% sự kiện có qualifier, đến mức một mô hình bộ ba cổ điển như `ConvE Basic` vẫn đạt MRR nhỉnh hơn HINGE. Thứ ba, hai tập inductive `WIKI-Ext` và `WD-Ext` của MetaNIR cũng gặp tình trạng thưa n-ary tương tự (chỉ 2.0%-2.9% ở tập test). Vì vậy, `WD50K` (cùng các biến thể 33/66/100) là chuẩn sạch đáng tin cậy nhất cho transductive.

- **Câu nối:** Ngoài chuyện dữ liệu sạch hay bẩn, bản thân *cách chấm điểm* giữa các bài báo cũng khác nhau - điều này quyết định cặp mô hình nào được phép so trực tiếp và cặp nào tuyệt đối cấm ghép chéo.

---

### Slide 4.2 - Nguyên tắc Phân tách So sánh Công bằng (Comparability Audit)

- **Mục tiêu:** Chứng minh độ chặt chẽ khoa học của báo cáo bằng cách vạch ranh giới rõ ràng giữa **các nhóm so sánh hợp lệ** và **4 cặp tuyệt đối không được ghép chéo số**.

- **Nội dung hiển thị trên slide:**
  - **Cột trái - 3 Nhóm SO SÁNH TRỰC TIẾP HỢP LỆ:**
    1. **Transductive HKG (Strict Filter):** `StarE` vs `GRAN` vs `HAHE` vs `HyperSAT` vs `UniHR` trên `WD50K` & `WikiPeople` *(UniHR Table 1)*.
    2. **Transductive HKG (Tỷ lệ Qualifier 33/66/100):** `HINGE` vs `StarE` trên `WD50K` & `WD50K(33/66/100)` *(StarE Table 3)*.
    3. **Inductive ILPN (50-Neg):** `HINGE` / `StarE` / `GRAN` / `INGRAM` vs `MetaNIR` trên `JF-Ext`, `WIKI-Ext`, `WD-Ext` *(MetaNIR Table 2 & 3)*.
  - **Cột phải - 4 Cặp TUYỆT ĐỐI CẤM GHÉP CHÉO:**

| Cặp cấm ghép chéo | Ví dụ số liệu dễ gây nhầm | Lý do sai lệch bản chất |
| :--- | :--- | :--- |
| **Relaxed vs Strict Filter** | StarE WD50K: `0.349` *(StarE)* vs `0.309` *(UniHR)* | Lọc theo `(h, r, ?)` vs lọc đầy đủ `((h, r, ?), Q)` |
| **50-Neg vs Full-Vocab** | MetaNIR WD-Ext `0.582` vs UniHR WD50K `0.348` | Xếp hạng trong 50 mẫu âm vs 47,155 thực thể |
| **S/O vs All-Entity** | UniHR WD50K: `0.348` *(s/o)* vs `0.382` *(all)* | Dự đoán qualifier value dễ hơn Subject/Object |
| **Khác Schema KG** | Nested FBH `0.946` vs HKG WD50K `0.348` | Tập ứng viên & cấu trúc truy vấn khác hẳn nhau |

- **Diễn giải miệng:**
  - Khi tổng hợp 5 bài báo trải dài 6 năm, sai lầm phổ biến nhất là nhặt số từ mỗi bài ghép vào cùng một bảng. Kiểm toán trực tiếp PDF cho thấy có 4 ranh giới tuyệt đối không được vượt qua.
  - Điển hình nhất: trên cùng tập `WD50K`, bài gốc StarE báo MRR `0.349`, nhưng trong bảng của UniHR lại ghi StarE chỉ đạt `0.309`. Không có ai chạy sai cả - sự chênh lệch nằm ở bộ lọc đánh giá: bài gốc lọc lỏng theo bộ ba chính `(h, r, ?)`, còn UniHR áp dụng bộ lọc nghiêm ngặt theo toàn bộ ngữ cảnh `((h, r, ?), Q)` của HyperSAT 2025. Tương tự, tuyệt đối không lấy MRR `0.582` của MetaNIR (chấm trên 50 mẫu âm) đặt cạnh `0.348` của UniHR (chấm trên hơn 47 nghìn thực thể). Do đó, ở các slide tiếp theo, nhóm tách bạch hoàn toàn các bảng theo đúng giao thức kiểm soát.

- **Câu nối:** Tuân thủ nghiêm ngặt quy tắc này, ta xem xét kết quả đối chiếu có kiểm soát đầu tiên: nhóm **Transductive HKG**.

---

### Slide 4.3 - Đối chiếu Transductive Có kiểm soát (`WD50K` & `WikiPeople`)

- **Mục tiêu:** Trình bày bằng chứng định lượng sạch nhất cho trục tiến hóa `HINGE -> StarE -> GRAN -> UniHR` bằng 2 bảng tách bạch đúng giao thức.

- **Nội dung hiển thị trên slide:**
  - **Bảng A - Tác động mật độ Qualifier: `HINGE` vs `StarE` (StarE Table 3, tr. 7352, S/O Ranking):**

| Mô hình | WD50K (13.6%) MRR / H@1 | WD50K(33) MRR / H@1 | WD50K(66) MRR / H@1 | WD50K(100) MRR / H@1 / H@10 |
| :--- | :---: | :---: | :---: | :---: |
| Transformer (T) *(triple-only)* | 0.275 / 0.207 | 0.218 / 0.158 | 0.270 / 0.197 | 0.351 / 0.261 / 0.530 |
| **HINGE** (WWW '20) | 0.243 / 0.176 | 0.253 / 0.190 | 0.378 / 0.307 | 0.492 / 0.417 / 0.636 |
| **StarE (H) + Trf (H)** (EMNLP '20) | **0.349 / 0.271** | **0.331 / 0.268** | **0.481 / 0.420** | **0.654 / 0.588 / 0.777** |

  - **Bảng B - Chuỗi Tiến hóa cùng Giao thức Strict Context-Aware (UniHR Table 1, tr. 5):**

| Mô hình | WikiPeople s/o MRR / H@10 | WikiPeople all MRR / H@10 | WD50K s/o MRR / H@1 / H@10 | WD50K all MRR / H@1 / H@10 |
| :--- | :---: | :---: | :---: | :---: |
| **StarE** (EMNLP '20) | 0.458 / 0.611 | - | 0.309 / 0.234 / 0.452 | - |
| **GRAN** (ACL '21) | 0.477 / 0.596 | 0.480 / 0.599 | 0.329 / 0.259 / 0.465 | 0.363 / 0.294 / 0.493 |
| HAHE* (WWW '23) | **0.498** / 0.610 | **0.497** / 0.614 | 0.343 / 0.269 / 0.484 | 0.378 / 0.306 / 0.515 |
| HyperSAT (2025) | 0.493 / 0.610 | 0.496 / 0.613 | 0.345 / 0.270 / **0.489** | 0.380 / 0.306 / **0.520** |
| **UniHR** (AAAI '26) | 0.496 / **0.619** | 0.496 / **0.621** | **0.348 / 0.278** / 0.482 | **0.382 / 0.313** / 0.517 |

- **Diễn giải miệng:**
  - Nhìn vào Bảng A (trên cùng tập sạch WD50K): khi tăng tỷ lệ qualifier từ 13.6% lên 100%, `StarE` nới rộng khoảng cách áp đảo so với `HINGE` (+0.162 MRR trên WD50K(100)), và H@1 của StarE (`0.588`) thậm chí vượt cả H@10 của baseline triple-only (`0.530`). Điều này khẳng định giá trị rõ rệt của việc mô hình hóa qualifier và truyền tin đồ thị.
  - Sang Bảng B dưới cùng bộ lọc strict context-aware: ta thấy một đường tiến hóa cực kỳ nhất quán trên `WD50K`. `StarE` (`0.309` s/o MRR) bị `GRAN` (`0.329`) vượt qua nhờ mã hóa 4 loại cạnh cục bộ - đồng thời GRAN dự đoán được cả cột `all` (`0.363`). Cuối cùng, khi kết hợp cả truyền tin nội bộ lẫn toàn đồ thị, `UniHR` vươn lên dẫn đầu MRR và H@1 trên cả `WD50K s/o` (`0.348 / 0.278`) và `WD50K all` (`0.382 / 0.313`), sánh ngang hoặc nhỉnh hơn cả các mô hình chuyên biệt cho riêng HKG như `HAHE` và `HyperSAT`.

- **Câu nối:** Nhưng điều gì xảy ra với `HINGE`, `StarE`, và `GRAN` khi bước sang bối cảnh thực tế có hơn 90% thực thể chưa từng xuất hiện lúc huấn luyện?

---

### Slide 4.4 - Đối chiếu Inductive Có kiểm soát (`JF-Ext`, `WIKI-Ext`, `WD-Ext`)

- **Mục tiêu:** Trình bày cú sụp đổ của nhóm Transductive trên kịch bản Inductive (ILPN), bước nhảy vọt của MetaNIR, đồng thời thể hiện tính phản biện khoa học qua phân tích `u_ent / u_rel / u_both` và cảnh báo giao thức 50-neg.

- **Nội dung hiển thị trên slide:**
  - **Bảng A - Entity Prediction (MetaNIR Table 2, tr. 8891; giao thức 50 negative candidates, TB 5 lần chạy):**

| Mô hình | JF-Ext (54% n-ary) MRR / H@1 / H@10(%) | WIKI-Ext (2.9% test) MRR / H@1 / H@10(%) | WD-Ext (2.0% test) MRR / H@1 / H@10(%) |
| :--- | :---: | :---: | :---: |
| HINGE *(transductive + init)* | 0.193 / 12.2 / 31.6 | 0.071 / 1.1 / 15.8 | 0.076 / 0.8 / 15.9 |
| StarE *(transductive + init)* | 0.181 / 11.4 / 26.0 | 0.204 / 12.6 / 27.5 | 0.079 / 2.1 / 13.1 |
| GRAN *(transductive + init)* | 0.215 / 12.7 / 33.6 | 0.177 / 12.4 / 22.2 | 0.066 / 0.6 / 12.7 |
| INGRAM *(inductive binary)* | 0.474 / 33.5 / 74.0 | 0.354 / 26.1 / 52.0 | 0.265 / 16.3 / 50.8 |
| **MetaNIR** (COLING '25) | **0.716 / 63.4 / 90.3** | **0.591 / 45.5 / 90.4** | **0.582 / 43.3 / 90.1** |

  - **Bảng B - Phân rã theo loại Unseen trên `WD-Ext` (MetaNIR Table 3, tr. 8891, MRR / H@10%):**

| Mô hình | `u_ent` (chỉ unseen entity) | `u_rel` (chỉ unseen role) | `u_both` (cả hai unseen) |
| :--- | :---: | :---: | :---: |
| INGRAM | 0.270 / 50.0 | 0.167 / 32.6 | 0.264 / 55.9 |
| **MetaNIR** | **0.633 / 95.6** | **0.283 / 65.2** | **0.549 / 89.5** |

  - **Hộp lưu ý kiểm toán PDF (góc dưới):** *Bản PDF gốc (Sec. 6.2) tính nhầm mức tăng MRR trên WIKI-Ext là `93.3%`; số đúng từ Table 2 là `(0.591 - 0.354) / 0.354 = 66.95%` (JF-Ext `+51.05%`, WD-Ext `+119.62%`).*

- **Diễn giải miệng:**
  - Bảng A cho thấy thực tế phũ phàng của nhóm Transductive: ngay cả khi đã được gắn thêm module khởi tạo unseen của MetaNIR, `HINGE`, `StarE`, `GRAN` vẫn sụp đổ hoàn toàn trên `WD-Ext` (MRR chỉ còn `0.066 - 0.079`, H@1 dưới 2.1%).
  - `MetaNIR` tạo ra cú nhảy vọt ngoạn mục, vượt mô hình inductive nhị phân mạnh nhất `INGRAM` tới **+51.1%** trên `JF-Ext`, **+66.95%** trên `WIKI-Ext` (lưu ý nhóm đã kiểm tra và đính chính lỗi tính `93.3%` trong bài báo gốc), và **+119.6%** trên `WD-Ext`. Tương tự ở Role Prediction (Table 7), MetaNIR cũng dẫn đầu cả 3 tập (`0.597 / 0.857 / 0.650`).
  - Tuy nhiên, phân rã ở Bảng B bộc lộ một điểm yếu thú vị: dù MetaNIR rất mạnh với `u_ent` (`0.633`) và `u_both` (`0.549`), bài toán **`u_rel` (chỉ có unseen role)** vẫn khó nhất (`0.283`). Cộng thêm việc `WD-Ext` có 98% là binary triples và dùng 50 negative candidates, đây chính là lý do nhóm đưa ra gói thực nghiệm phản biện riêng ở Slide 4.6.

- **Câu nối:** Quay trở lại trục đa schema, liệu một mô hình thống nhất như UniHR có bị "đánh đổi hiệu năng" hay "phình chi phí" khi phải gánh cùng lúc 5 loại KG khác nhau hay không?

---

### Slide 4.5 - Đa Mô hình hóa (Multi-Paradigm), Ablation & Hiệu quả Tính toán (UniHR)

- **Mục tiêu:** Chứng minh UniHR đạt hiệu năng cạnh tranh hoặc dẫn đầu trên cả 5 loại KG (HKG, Nested KG, TKG, HTKG, Hybrid `wikimix`), đồng thời tối ưu hơn hẳn về tham số và thời gian huấn luyện.

- **Nội dung hiển thị trên slide:**
  - **Bảng A - Kết quả Đa loại KG & Compositional HTKG (UniHR Tables 2, 3, 5, 10):**

| Loại KG & Tập dữ liệu | Baseline chuyên biệt mạnh nhất | **UniHR (AAAI '26)** | Nhận xét mấu chốt |
| :--- | :--- | :---: | :--- |
| **Nested KG** (`FBH` Base LP / Triple Pred MRR) | NestE: `0.371` / `0.922` | **0.401 / 0.946** | Dẫn đầu cả 2 tác vụ *(FBHE cần ConvE để đạt `0.909`)* |
| **TKG** (`wikidata12k` MRR / H@1 / H@10) | TGeomE+: `0.333 / 0.232 / 0.546` | **0.334 / 0.242** / 0.527 | Vượt MRR & H@1, nhẹ hơn rõ rệt |
| **HTKG** (`WiKi-hy` / `YAGO-hy` MRR) | HypeTKG: `0.687` / `0.832` *(GRAN: `0.661`/`0.808`)* | **0.692 / 0.841** | Thắng cả mô hình chuyên biệt HTKG lẫn GRAN/StarE |
| **Hybrid `wikimix`** (Joint vs Separate MR) | UniHR tách rời: `835.8` (HKG) / `818.7` (TKG) | **692.7 (-17.1%) / 493.6 (-39.7%)** | Tri thức đa dạng bổ trợ mạnh cho nhau |

  - **Bảng B - Ablation (UniHR Table 4, tr. 6) & Chi phí trên `WD50K` (Fig. 6, tr. 7):**
    - *Ablation MRR:* Bỏ `intra-fact MP` đánh mạnh nhất vào **Nested KG** (`FBHE: 0.793 -> 0.754`); bỏ `inter-fact MP` đánh mạnh nhất vào **HKG** (`WD50K s/o [in nhầm DB15K(H)]: 0.348 -> 0.338`) và **TKG** (`wikidata12k: 0.334 -> 0.319`).
    - *Chi phí `WD50K` (`#Params` / `Time`):* **UniHR** (**`10.55M` / `23.4h`**) vs StarE (`10.81M` / `48.0h`) vs HAHE (`42.35M` / `29.2h`) vs HyperSAT (`41.03M` / `>80h`).

- **Diễn giải miệng:**
  - Nỗi lo thường thấy với các mô hình "all-in-one" là *biết nhiều nhưng không tinh* và *nặng nề*. Bảng thực nghiệm của UniHR bác bỏ cả hai nỗi lo đó.
  - Trên các đồ thị phức hợp có cả qualifier lẫn thời gian (`WiKi-hy` và `YAGO-hy`), UniHR không chỉ bỏ xa `StarE` và `GRAN` mà còn vượt luôn mô hình chuyên biệt `HypeTKG` về MRR (`0.692` và `0.841`). Quan trọng hơn, khi gộp chung `WikiPeople` và `wikidata12k` vào tập lai `wikimix`, huấn luyện chung giúp giảm Mean Rank tới 17.1% trên HKG và 39.7% trên TKG - tức các loại KG thực sự khuếch đại ngữ nghĩa cho nhau.
  - Về chi phí trên `WD50K` (Figure 6): nhờ tính toán động fact/relation nodes không lưu bảng tham số, UniHR chỉ dùng `10.55M` tham số và `23.4` giờ huấn luyện - nhanh gấp đôi `StarE` (48 giờ) và gọn hơn 4 lần so với `HAHE` hay `HyperSAT` (>80 giờ).

- **Câu nối:** Toàn bộ số liệu vừa rồi được kiểm toán từ các bài báo gốc. Tuy nhiên, còn 2 câu hỏi sâu mà các bài báo gốc chưa trả lời tường minh - đó chính là mục tiêu của **2 gói thực nghiệm tái hiện và phân tích lỗi do nhóm thiết kế**.

---

### Slide 4.6 - Thực nghiệm Tái hiện & Phân tích Lỗi của Nhóm (Design & Result Slots)

- **Mục tiêu:** Trình bày thiết kế 2 gói thí nghiệm kiểm chứng độc lập của nhóm trên Colab T4/L4 (nhằm kiểm toán chênh lệch bộ lọc, tách lỗi theo Arity, và stress-test giao thức 50-neg của MetaNIR) với các ô trống có cấu trúc sẵn để điền kết quả chạy thực tế.

- **Nội dung hiển thị trên slide:**
  - **Gói A - Transductive Audit trên `WD50K(100)` / `WD50K` (Cùng 1 GPU & Strict Filter):**

| Cấu hình chạy lại | Strict MRR | Relaxed MRR ($\Delta$) | `arity=2` | `arity=3` | `arity=4` | `arity>=5` | Sec/Epoch | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **StarE** (`migalkin/StarE`) | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` |
| **UniHR-LocalOnly** (`--global_layers 0`) | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` |
| **UniHR-Full** (`zjukg/UniHR`, bs=256/512) | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` | `[SLOT]` |

  - **Gói B - Inductive & Sparsity Stress Test trên `MetaNIR` (`JF-Ext` vs `WD-Ext`):**

| Bộ dữ liệu | Arity Slicing: `arity=2` vs `arity>=3` (MRR) | Unseen Slicing: `u_ent` / `u_rel` / `u_both` | Stress-test Pool: `50-neg` -> `500-neg` -> `Full-vocab` |
| :--- | :---: | :---: | :---: |
| **`JF-Ext`** *(21% n-ary test)* | `[SLOT: bin vs n-ary]` | `[SLOT]` | `[SLOT: 50 -> 500 -> 1,854]` |
| **`WD-Ext`** *(2.0% n-ary test)* | `[SLOT: bin vs n-ary]` | `[SLOT]` | `[SLOT: 50 -> 500 -> 1,183]` |

- **Diễn giải miệng:**
  - Thay vì chỉ thuật lại số liệu cũ, nhóm thiết kế 2 gói thực nghiệm bổ sung nhắm đúng vào hai điểm mù mà các bài báo gốc bỏ ngỏ.
  - Ở **Gói A**, nhóm chạy cùng lúc `StarE`, `UniHR-Full` và biến thể `UniHR-LocalOnly` (tắt tầng inter-fact để xấp xỉ thiết lập global-blind của GRAN trên nền PyTorch) trên cùng 1 GPU Colab và cùng bộ dữ liệu sạch `WD50K(100)` / `WD50K`. Ngoài việc đo trực tiếp độ lệch giữa strict và relaxed filter trên cùng checkpoint, nhóm viết script tách lỗi theo từng bậc `arity = 2, 3, 4, >=5` để kiểm tra liệu UniHR có phá vỡ ngưỡng bão hòa 2 qualifiers của StarE hay không, kèm thời gian/epoch và Peak VRAM thực tế.
  - Ở **Gói B**, nhóm stress-test `MetaNIR` trên hai tập đối cực `JF-Ext` (giàu n-ary) và `WD-Ext` (98% binary): tách riêng điểm của bộ ba nhị phân (`arity=2`) với đa nguyên thực sự (`arity>=3`), và nâng tập ứng viên từ `50-neg` lên **Full-vocabulary** (chỉ ~1.1k-1.8k thực thể nên chạy rất nhanh) để đo sức bền thực sự của MetaNIR.

- **Câu nối:** Khép lại phần thực nghiệm và kiểm toán, ta cùng bước sang **Phần 5** để tổng hợp bức tranh toàn cảnh 5 mô hình, rút ra các quy luật tiến hóa cốt lõi và xác định các khoảng trống nghiên cứu mở cho giai đoạn sau năm 2026.

---

## PHẦN 5: TỔNG KẾT, THẢO LUẬN & HƯỚNG MỞ

### Slide 5.1 - Ma trận Đối chiếu Toàn diện 5 Mô hình (2020 - 2026)

- **Mục tiêu:** Đưa toàn bộ 5 mô hình lên một bảng tổng hợp duy nhất theo 7 trục kiến trúc và phạm vi ứng dụng, giúp người nghe đối chiếu ngay lập tức sự đánh đổi (trade-off) của từng thế hệ.

- **Nội dung hiển thị trên slide:**

| Trục so sánh | **HINGE** (WWW '20) | **StarE** (EMNLP '20) | **GRAN** (ACL '21) | **MetaNIR** (COLING '25) | **UniHR** (AAAI '26) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Biểu diễn đầu vào** | Base triple + `(k, v)` | Đồ thị HKG `(s, r, o, Q)` | Đồ thị con dị biệt 4 loại cạnh | Role-value + Role Graph 16 mẫu | HiDR bộ ba 2 tầng (atomic + fact) |
| **Kiến trúc lõi** | 2 nhánh 2D CNN + `min` | GNN (CompGCN) + Trf Decoder | 12 lớp Edge-biased Attention | Meta-learning + Hier-GNN + **GRAN** | HiSL (Intra-GAT + Inter-Corr) + Trf/ConvE |
| **Ngữ cảnh (Local / Global)** | Chỉ Local *(tách quintuple)* | Global mạnh, Local Decoder yếu | Chỉ Local *(mạnh nhất nội bộ)* | Global + Local *(trên Support)* | **Cả Local (Intra) & Global (Inter)** |
| **Từ vựng (Vocab Setting)** | Transductive | Transductive | Transductive | **Inductive (Unseen Ent & Role)** | Transductive |
| **Phạm vi dự đoán** | H/T, Rel, Key, Value | Chỉ Subject / Object | **Toàn bộ** (S/O, Val, Rel, Attr) | Entity & Role *(mọi vị trí)* | **Toàn bộ** + Triple Prediction |
| **Loại KG hỗ trợ** | HKG | HKG | HKG / N-ary KG | N-ary KG *(inductive)* | **5 loại** (Triple, HKG, TKG, HTKG, Nested) |
| **Nút thắt chính** | Mù đồ thị; 1-1 + curriculum chậm | GNN nặng (48h-96h); bão hòa >2 qual | Mù multi-hop; chưa chạy WD50K | Chưa xóa fact sai; benchmark 50-neg thưa | Quay về Transductive; nhạy decoder FBHE |

- **Diễn giải miệng:**
  - Bảng ma trận này tóm gọn toàn bộ tiến trình 6 năm nghiên cứu trên 7 trục quyết định. Có thể thấy không có mô hình nào thắng tuyệt đối trên mọi trục cùng lúc.
  - Ba mô hình đầu (`HINGE`, `StarE`, `GRAN`) đặt nền móng cho HKG nhưng đều bị khóa trong thế giới từ vựng đóng và một loại schema duy nhất. Hai công trình SOTA mới nhất bẻ gãy hai bức tường khác nhau: `MetaNIR` (2025) đột phá sang **trục từ vựng mở (Inductive)** bằng cách tái sử dụng chính `GRAN` làm scorer, còn `UniHR` (2026) đột phá sang **trục đa schema (Unified 5 loại KG)** bằng cách hợp nhất tư duy cục bộ của `GRAN` và toàn cục của `StarE` trên một biểu diễn phân cấp thống nhất.

- **Câu nối:** Nhìn sâu vào bảng ma trận này, có đúng **3 quy luật tiến hóa bản chất** lặp đi lặp lại xuyên suốt 6 năm phát triển của lĩnh vực.

---

### Slide 5.2 - Ba Quy luật Tiến hóa Cốt lõi (Evolutionary Takeaways)

- **Mục tiêu:** Đúc kết tri thức ở tầm nguyên lý (không dừng ở liệt kê công cụ) - giúp người nghe nhớ lâu 3 bài học thiết kế cốt lõi từ chuỗi 5 bài báo.

- **Nội dung hiển thị trên slide:**
  - **Quy luật 1 - Từ "Tách rời" đến "Hợp nhất Local + Global":**
    - `HINGE` (chỉ cục bộ rời rạc) -> `StarE` (ưu tiên toàn cục, yếu cục bộ) -> `GRAN` (bỏ toàn cục, tối ưu cực đại cục bộ) -> **`UniHR` (hợp nhất Intra-fact GAT + Inter-fact Message Passing)**.
    - *Bài học (UniHR Table 4):* Local quyết định trên Nested KG, Global quyết định trên HKG/TKG - thiếu một trong hai đều chạm trần.
  - **Quy luật 2 - Từ "Học thuộc ID" sang "Chuyển giao Cấu trúc Phổ quát":**
    - Nhóm Transductive chết cứng ở bảng tra cứu tĩnh `E, R` (`MRR < 0.08` trên WD-Ext).
    - **`MetaNIR`** chứng minh chỉ cần 16 mẫu vị trí vai trò bất biến ($m^z, m^w$) + Episodic Meta-learning là đủ tổng quát hóa cho cả unseen entity lẫn unseen role mà không cần văn bản.
  - **Quy luật 3 - Vòng xoáy Biện chứng của Reification (2020 vs 2026):**
    - *2020 (`HINGE`):* Bác bỏ Reification cổ điển vì **xóa bộ ba gốc** và **thêm nút ảo làm phình tham số/nhiễu** (-2.2% H/T, -5.7% Rel).
    - *2026 (`UniHR - HiDR`):* Hồi sinh Reification phân cấp thành công nhờ **2 điều kiện đủ**: (i) Giữ nguyên atomic triple `(h, r, t)` song song với nút $f$; (ii) Sinh động vector $f, e_r$ từ atomic nodes (chỉ thêm đúng 3 embedding quan hệ kết nối).

- **Diễn giải miệng:**
  - Nếu phải gói gọn toàn bộ báo cáo hôm nay trong 3 bài học kiến trúc, thì đó là 3 quy luật này.
  - Quy luật thứ nhất cho thấy sự dao động con lắc giữa ngữ cảnh cục bộ và toàn cục cuối cùng hội tụ ở kiến trúc hai tầng: bài toán không phải chọn Local hay Global, mà là tách biệt hai pha để chúng không triệt tiêu nhau.
  - Quy luật thứ hai là sự dịch chuyển từ ghi nhớ ID sang học cấu trúc bất biến: chính 16 mẫu vị trí vai trò của MetaNIR mở ra cánh cửa suy luận trên đồ thị đang mở rộng.
  - Đắt giá nhất là Quy luật thứ ba - vòng xoáy biện chứng của Reification. Năm 2020, HINGE chứng minh Reification làm hỏng kết quả. Sáu năm sau, UniHR đưa Reification trở lại làm lõi của HiDR và lập kỷ lục SOTA. Sự khác biệt không phải là mâu thuẫn, mà là bài học kỹ thuật sâu sắc: *biểu diễn phân cấp chỉ thắng khi không phá hủy liên kết nguyên tử gốc và không gây bùng nổ tham số nút ảo*.

- **Câu nối:** Chính từ giao điểm bỏ ngỏ giữa hai cực SOTA năm 2025 và 2026, ta nhìn thấy ngay **4 khoảng trống nghiên cứu mở** đáng giá nhất cho tương lai.

---

### Slide 5.3 - Bốn Khoảng trống Nghiên cứu Mở (Open Research Gaps)

- **Mục tiêu:** Chỉ ra các hướng nghiên cứu mở có căn cứ trực tiếp từ ma trận đối chiếu của nhóm và Section 6 / Limitations của Survey EMNLP 2025 (Wei et al.).

- **Nội dung hiển thị trên slide:**
  - **Bố cục 4 ô vuông (2x2 Grid):**
    1. **Giao điểm bỏ ngỏ: `Inductive x Unified Hierarchical`** *(Chưa có công trình nào giải quyết)*
       - `MetaNIR` giải Inductive nhưng bó hẹp ở N-ary KG; `UniHR` thống nhất 5 loại KG nhưng lại Transductive.
       - *Câu hỏi mở:* Kết hợp mẫu cấu trúc phổ quát (kiểu Role Graph / Meta-learning) lên đồ thị phân tầng `HiDR` để suy luận Inductive xuyên schema (HKG + TKG + Nested).
    2. **Typed Literals, Đa phương thức & Benchmark sạch cho Inductive**
       - Hầu hết benchmark hiện tại (`WikiPeople-`, `WD50K`, `MetaNIR`) đều lọc bỏ số thực, ngày tháng, văn bản và hình ảnh; `WIKI-Ext`/`WD-Ext` chỉ còn 2.0-2.9% n-ary test facts.
       - *Hướng mở:* Tích hợp bộ mã hóa số/thời gian/đa phương thức ngay trong khung N-ary KG và xây dựng benchmark Inductive giàu n-ary + đánh giá full-ranking.
    3. **Đồ thị Động (Growing/Dynamic N-ary KG) & Xóa tri thức sai** *(Survey §6.2 & MetaNIR §8)*
       - Học liên tục (Continual learning) khi sự kiện mới sinh liên tục mà không quên tri thức cũ, kết hợp khả năng **xóa/chỉnh sửa sự kiện sai lệch** (MetaNIR mới xử lý chiều thêm mới).
    4. **Tích hợp LLM & Suy luận Giải thích Nhân quả** *(Survey §6.1, §6.3)*
       - *LLM cho N-ary KG:* Chưa có lời giải trọn vẹn do rào cản chuyển đổi cấu trúc đa nguyên sang prompt và giới hạn độ dài ngữ cảnh khi xếp hạng toàn bộ ứng viên.
       - *Explainability:* Vượt khỏi tập luật cứng định nghĩa trước (như `HyperMLN`) sang **Causal Attribution** và **Counterfactual Analysis** cho các tổ hợp qualifier phức tạp.

- **Diễn giải miệng:**
  - Khi đặt 2 bài báo mới nhất cạnh nhau, khoảng trống nghiên cứu số 1 hiện ra rõ mồn một: **giao điểm giữa Inductive và Unified Hierarchical**. MetaNIR mở khóa thực thể và vai trò mới nhưng chỉ đứng trên N-ary KG; UniHR hợp nhất 5 loại KG nhưng quay về từ vựng đóng. Một kiến trúc suy luận quy nạp trực tiếp trên biểu diễn phân cấp đa schema vẫn đang hoàn toàn bỏ ngỏ.
  - Ba khoảng trống còn lại đến từ thực tiễn triển khai và được Survey EMNLP 2025 nhấn mạnh: một là phải giữ lại literals (số, ngày tháng, đơn vị đo) và dữ liệu đa phương thức thay vì xóa sạch như các benchmark hiện hành; hai là bài toán đồ thị động vừa học mới vừa xóa được sự kiện sai; và ba là tích hợp LLM cùng năng lực giải thích nhân quả (counterfactual analysis) thay vì chỉ dừng ở các mô hình hộp đen neural.

- **Câu nối:** Ta khép lại báo cáo với thông điệp tổng kết ngắn gọn và sẵn sàng bước vào phần trao đổi, phản biện.

---

### Slide 5.4 - Kết luận & Thảo luận (Q&A)

- **Mục tiêu:** Chốt lại thông điệp xuyên suốt bằng 1 luận điểm đọng lại và chuẩn bị sẵn phương án trả lời 3 câu hỏi phản biện sắc bén nhất từ giảng viên / hội đồng.

- **Nội dung hiển thị trên slide:**
  - **Thông điệp chốt (1 câu trung tâm):**
    > *"Tiến hóa của Link Prediction trên N-ary KG (2020-2026) là hành trình rời bỏ bộ ba tĩnh rời rạc để tiến tới các kiến trúc **biểu diễn phân cấp (Local + Global)**, **tổng quát hóa cấu trúc (Inductive)** và **thống nhất đa schema (Unified)** - với bài kiểm chứng sống còn nằm ở kỷ luật vệ sinh dữ liệu và đánh giá công bằng."*
  - **3 Mốc tóm tắt cuối slide:**
    - `2020-2021` (*HINGE -> StarE -> GRAN*): Định hình HKG & cân bằng Local vs Global.
    - `2025-2026` (*MetaNIR & UniHR*): Phá tường Từ vựng đóng (Inductive) & Phá tường Schema (Unified).
    - `Tương lai`: **Inductive Unified KG** + Typed Literals + Causal Explainability.
  - **Lời cảm ơn & Mời đặt câu hỏi (Q&A).**

- **Diễn giải miệng (kèm 3 kịch bản trả lời Q&A dự phòng - chỉ đọc khi được hỏi):**
  - *Lời kết:* Như vậy, nhóm đã trình bày trọn vẹn bức tranh từ định nghĩa bài toán, phân loại tổng quan từ Survey EMNLP 2025, giải phẫu kiến trúc 5 mô hình cột mốc, đến kiểm toán so sánh công bằng và các hướng nghiên cứu mở. Cảm ơn thầy/cô và các bạn đã lắng nghe; nhóm rất mong nhận được câu hỏi và góp ý phản biện.
  - *Dự phòng Q&A 1 - "Tại sao Reification bị HINGE 2020 chê nhưng UniHR 2026 lại dùng và thắng?"*
    - Trả lời: Reification 2020 thay thế bộ ba `(h, r, t)` bằng 3 cạnh qua nút ảo nên cắt đứt liên kết trực tiếp giữa `h` và `t`, đồng thời cấp phát hàng trăm nghìn embedding nút ảo độc lập gây nhiễu. HiDR của UniHR **giữ nguyên `(h, r, t)` ở tầng atomic** và **sinh động vector nút `f` qua 1-layer MLP từ `(h, r, t)`** (chỉ tăng đúng 3 embedding cho 3 connected relations), nên vừa không mất cấu trúc gốc vừa không phình tham số.
  - *Dự phòng Q&A 2 - "Tại sao StarE có điểm `0.349` ở bài gốc nhưng chỉ còn `0.309` ở bảng UniHR?"*
    - Trả lời: Do khác biệt bộ lọc đánh giá trên `WD50K`. Bài gốc lọc lỏng theo bộ ba chính `(h, r, ?)`, còn bảng UniHR (theo HyperSAT 2025) lọc nghiêm ngặt theo đầy đủ ngữ cảnh `((h, r, ?), Q)` nên thứ hạng bị siết chặt hơn; nhóm đã tách riêng hai bảng và thiết kế Gói Thực nghiệm A để đo chính xác độ lệch này trên cùng 1 checkpoint.
  - *Dự phòng Q&A 3 - "Điểm `0.582` của MetaNIR trên WD-Ext có nghĩa là MetaNIR mạnh hơn UniHR `0.348` trên WD50K không?"*
    - Trả lời: **Tuyệt đối không thể so trực tiếp.** MetaNIR đánh giá theo giao thức **50 negative candidates** trên tập con nhỏ (`1,183` test entities, 98% là binary triples), trong khi UniHR chấm **full-vocabulary ranking** trên `47,155` thực thể với lọc strict context-aware. Hai mô hình giải hai bài toán khác nhau (Inductive vs Transductive Unified).

- **Câu nối:** *(Kết thúc bài thuyết trình.)*
