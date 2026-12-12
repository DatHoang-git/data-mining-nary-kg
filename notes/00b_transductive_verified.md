# Xác minh trực tiếp 3 bài báo Transductive Hyper-Relational KG: HINGE (WWW 2020), StarE (EMNLP 2020), GRAN (Findings of ACL-IJCNLP 2021)

> **Quy tắc kiểm chứng:** Toàn bộ số liệu, công thức, nhãn khối kiến trúc, thống kê bộ dữ liệu và bảng thực nghiệm dưới đây được trích xuất và đối chiếu trực tiếp từ văn bản PDF (`papers/txt_layout/*.txt`) và ảnh trang gốc (`figures/raw/*.png`). Các giá trị không xuất hiện trong bài báo gốc được ghi rõ `NOT VERIFIED` hoặc `–` đúng theo ký hiệu bảng gốc.

---

## 1. HINGE (Rosso et al., WWW 2020)

- **Thông tin xuất bản:** Paolo Rosso, Dingqi Yang, Philippe Cudré-Mauroux. *"Beyond Triplets: Hyper-Relational Knowledge Graph Embedding for Link Prediction"*. Proceedings of The Web Conference 2020 (WWW '20), April 20-24, 2020, Taipei, Taiwan, 11 trang. DOI: `10.1145/3366423.3380257`.
- **Mã nguồn:** `https://github.com/eXascaleInfolab/HINGE_code/` (Footnote 2, tr. 7).

### 1.1. Bài toán giải quyết, hạn chế công trình trước & Biểu diễn đầu vào

- **Hạn chế của các hướng tiếp cận trước (Sec. 1, Sec. 2.1, Sec. 2.3, Sec. 4.1.3, tr. 1-3, 7):**
  1. **Biểu diễn chỉ dùng triplet `(h, r, t)`:** Làm đơn giản hóa quá mức dữ liệu thực tế (hơn 30% thực thể trong Freebase tham gia vào sự kiện siêu quan hệ theo Wen et al., 2016). Khi ép sự kiện siêu quan hệ về triplet có 3 cách nhưng đều bất lợi:
     - *Basic:* Chỉ giữ base triplet `(h, r, t)` và bỏ hết `(k, v)` -> mất thông tin không thể phục hồi.
     - *Reification:* Tạo thực thể nhân tạo `q := (h, r, t)` và thêm các triplet `(q, k, v)` -> sinh thêm thực thể/triplet nhân tạo làm nhiễu mô hình nhúng.
     - *Relation Path:* Nối `h` tới `v` qua quan hệ nhân tạo `rk_hat` biểu diễn đường đi `r -> k`, tạo `(h, rk_hat, v)` -> sinh thêm quan hệ và sự kiện nhân tạo làm nhiễu cấu trúc gốc.
  2. **Biểu diễn n-ary phẳng (flat n-ary representation) của m-TransH, RAE, NaLP:** Chuyển sự kiện siêu quan hệ thành tập các cặp key-value `{r_h: h, r_t: t, k_1: v_1, ..., k_n: v_n}` (không còn cấu trúc triplet), đối xử bình đẳng mọi cặp `(k, v)`. Điều này không tương thích với schema của KG hiện đại, nơi base triplet là cấu trúc nền tảng lưu giữ thông tin cốt lõi cho link prediction. Riêng `m-TransH` và `RAE` chỉ học tương tác giữa các thực thể (không phân biệt quan hệ riêng lẻ trong meta-relation) nên chỉ dự đoán được entity, không dự đoán được relation.
  3. **Lỗi negative sampling của NaLP (Sec. 4.1.2, tr. 6):** Khi làm nhiễu khóa `r_h` thành `r'_h` mà giữ nguyên `r_t`, mẫu âm `{r'_h: h, r_t: t, k_i: v_i}` trở nên phi thực tế vì `r'_h` không khớp với `r_t`. Tác giả đề xuất `NaLP-Fix` sửa lỗi bằng cách đồng thời làm nhiễu cả `r_h` và `r_t` thành `r'_h` và `r'_t`.
- **Định nghĩa hình thức đầu vào (Sec. 3, Def. 3.1 & Def. 3.2, tr. 3-4):**
  - *Hyper-relational fact:* Gồm 1 base triplet `(h, r, t)` và một tập các cặp key-value đi kèm `(k_i, v_i)` với `i = 1, ..., n` (trong đó `h, t, v_i` là thực thể; `r, k_i` là quan hệ).
  - *Triple fact:* Chỉ gồm base triplet `(h, r, t)` không có key-value pair.
- **Ví dụ minh họa cụ thể (Running Example, Sec. 1 & Fig. 1, tr. 1-2):**
  - Base triplet: `{Marie Curie, educated at, University of Paris}`.
  - Các cặp key-value `(k, v)`: `{academic major, Physics}`, `{academic degree, Master of Science}`.
  - Biểu diễn n-ary đối chiếu (Fig. 1(b)): Quan hệ n-ary `"education"` với 4 cặp `{education_head: Marie Curie, education_tail: University of Paris, education_major: Physics, education_degree: Master of Science}`.

### 1.2. Kiến trúc, Công thức, Huấn luyện & Phạm vi dự đoán

- **Ba mục tiêu thiết kế (Sec. 3.1, tr. 4):** (I) Học hiệu quả trên cả triple facts và hyper-relational facts mà key-value không làm nhiễu quá trình học base triplet; (II) Tận dụng key-value pairs để hỗ trợ đánh giá base triplet; (III) Xử lý số lượng key-value pairs tùy ý `n`.
- **Ba mô-đun kiến trúc (Sec. 3.2, Fig. 2, tr. 4-5):**
  1. **Module 1 - Learning from the base triplet `(h, r, t)` (Sec. 3.2.1):**
     - Ghép 3 vector nhúng `h, r, t in R^K` thành ma trận "ảnh" `T in R^{3 x K}`.
     - Đưa qua lớp 2D CNN gồm `n_f` bộ lọc kích thước `3 x 3` -> thu được `n_f` feature maps kích thước `K - 2`, sau đó áp dụng BatchNorm + ReLU và làm phẳng (Flatten) thành vector đặc trưng tương quan bộ ba: `phi in R^{1 x n_f(K - 2)}`.
  2. **Module 2 - Learning from key-value pairs `(k_i, v_i)` together with `(h, r, t)` (Sec. 3.2.2):**
     - Với mỗi cặp `(k_i, v_i)` (`i = 1, ..., n`), ghép 5 vector `h, r, t, k_i, v_i in R^K` thành ma trận `H in R^{5 x K}`.
     - Đưa qua lớp 2D CNN gồm `n_f` bộ lọc kích thước `5 x 3` -> thu được `n_f` feature maps kích thước `K - 2`, áp dụng BatchNorm + ReLU và Flatten thành vector đặc trưng tương quan bộ năm: `psi_i in R^{1 x n_f(K - 2)}`.
     - Lặp lại cho cả `n` cặp `(k_i, v_i)`. Với triple fact (`n = 0`), mô-đun này không kích hoạt.
  3. **Module 3 - Merging relatedness feature vectors for prediction (Sec. 3.2.3):**
     - Ghép `phi` và `n` vector `psi_i` thành ma trận kích thước `(n + 1) x n_f(K - 2)`.
     - Lấy giá trị nhỏ nhất theo từng cột (`element-wise min` dọc trục hàng) để thu được **overall relatedness feature vector** kích thước `1 x n_f(K - 2)`. Giả định: một sự kiện đúng đòi hỏi đồng thời base triplet và mọi bộ năm `(h, r, t, k_i, v_i)` đều có độ tương quan cao, nên giá trị `min` theo từng chiều đặc trưng cũng phải cao.
     - Chiếu qua lớp **Fully Connected projection** để xuất điểm dự đoán vô hướng `sigma(omega)`.
- **Hàm mất mát và Huấn luyện (Sec. 3.4, Eq. 1, Sec. 4.1.2, tr. 5-7):**
  - **Softplus loss** (negative log-likelihood của mô hình logistic):
    $$\mathcal{L} = \sum_{\omega \in \Omega} \left( \log(1 + e^{-\sigma(\omega)}) + \log(1 + e^{\sigma(\omega')}) \right)$$
  - Sinh mẫu âm: Với mỗi sự kiện dương `omega`, sinh 1 mẫu âm `omega'` bằng cách làm nhiễu ngẫu nhiên 1 thực thể (`h, t`, hoặc `v_i`) hoặc 1 quan hệ (`r` hoặc `k_i`).
  - **Optimizer & Siêu tham số (Sec. 3.4, Sec. 4.1.2, Sec. 4.6):** Adam optimizer, ReLU activation, Batch Normalization sau 2 lớp CNN; `n_f = 400`, embedding dimension `K = 100`, batch size `128`, learning rate `0.0001`.
- **Phạm vi dự đoán (Prediction Scope - Sec. 4.1.4 & Sec. 4.5):**
  - Dự đoán toàn bộ các thành phần của sự kiện:
    1. **Head/Tail prediction:** `(?, r, t)` và `(h, r, ?)` (báo cáo trung bình).
    2. **Relation prediction:** `(h, ?, t)`.
    3. **Key prediction:** `(?, v_i)` và **Value prediction:** `(k_i, ?)` trong sự kiện siêu quan hệ.

### 1.3. Chỉ mục Hình vẽ & Phân tích Trực quan các Khối Kiến trúc

| Hình | Chú thích gốc (Exact Caption) | Tệp ảnh PNG |
| :--- | :--- | :--- |
| **Figure 1** (tr. 2) | *"Figure 1: An example of a hyper-relational fact and its corresponding n-ary representation"* | [01_HINGE_Rosso2020_WWW_p2.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/01_HINGE_Rosso2020_WWW_p2.png) |
| **Figure 2** (tr. 5) | *"Figure 2: Overview of our proposed method HINGE"* | [01_HINGE_Rosso2020_WWW_p5.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/01_HINGE_Rosso2020_WWW_p5.png) |
| **Figure 3** (tr. 10) | *"Figure 3: Impact of the number of filters n_f"* | [01_HINGE_Rosso2020_WWW_p10.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/01_HINGE_Rosso2020_WWW_p10.png) |
| **Figure 4** (tr. 10) | *"Figure 4: Impact of the embedding dimension K"* | [01_HINGE_Rosso2020_WWW_p10.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/01_HINGE_Rosso2020_WWW_p10.png) |

- **Ánh xạ trực quan từng khối trên Figure 2 (`01_HINGE_Rosso2020_WWW_p5.png`):**
  - **Nhánh trên (1. Learning from the base triplet `(h, r, t)`):** 3 vector xếp chồng `(h_vec, r_vec, t_vec)` -> mũi tên `Convolve` qua khối `n_f filters` (3x3) -> `n_f feature maps` -> mũi tên `Flatten` -> `Triple-wise relatedness feature vector phi for h, r, t`.
  - **Nhánh dưới (2. Learning from key-value pairs `(k_1, v_1) ... (k_n, v_n)` together with the base triplet `(h, r, t)`):** 5 vector xếp chồng `(h_vec, r_vec, t_vec, k_i_vec, v_i_vec)` -> mũi tên `Convolve` qua khối `n_f filters` (5x3) -> `n_f feature maps` -> mũi tên `Flatten` -> `Quintuple-wise relatedness feature vector psi_i for h, r, t, k_i, v_i` (ghi chú bên dưới: *"Repeat for all (k, v) pairs in a hyper-relational fact"*).
  - **Nhánh phải (3. Merging relatedness feature vectors for prediction):** Dấu ngoặc gom nhánh trên và mọi vector nhánh dưới -> mũi tên `Concatenate` tạo ma trận `(n + 1)` hàng -> ngoặc `min` lấy cực tiểu theo cột -> `Overall relatedness feature vector` -> mũi tên `Fully connected projection` -> `Predicted score sigma`.
- **Phân tích Figure 3 & Figure 4 (`01_HINGE_Rosso2020_WWW_p10.png`, Sec. 4.6):**
  - **Figure 3 (`K = 100` cố định, `n_f` từ 10 đến 800):** 4 biểu đồ con (Head/Tail & Relation trên WikiPeople và JF17K, trục Y là MRR và Hit@1). Hiệu năng tăng mạnh ở vùng `n_f < 400` và đi ngang (flatten out) từ `n_f >= 400` ở hầu hết các trường hợp -> chọn `n_f = 400`.
  - **Figure 4 (`n_f = 400` cố định, `K` từ 5 đến 200):** 4 biểu đồ con tương tự. Hiệu năng tăng nhanh từ `K = 5` đến `100` rồi đi ngang khi `K >= 100` -> chọn `K = 100`.

### 1.4. Toàn bộ Bảng Thực nghiệm đã Kiểm chứng

#### Bảng 1 (Table 1, tr. 6): Thống kê bộ dữ liệu
*(Lưu ý: WikiPeople đã lọc bỏ các sự kiện chứa non-entity literals.)*

| Dataset | #Entity | #Relation | Train: Only triple | Train: Only hyper-rel | Train: Total | Test: Only triple | Test: Only hyper-rel | Test: Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **JF17K** | 28,645 | 322 | 44,210 (57.8%) | 32,169 (42.2%) | 76,379 (100%) | 10,417 (42.4%) | 14,151 (57.6%) | 24,568 (100%) |
| **WikiPeople** | 34,839 | 375 | 280,520 (97.4%) | 7,389 (2.6%) | 287,918 (100%)* | 36,597 (97.4%) | 971 (2.6%) | 37,586 (100%)* |

*\*Ghi chú kiểm chứng sai số trong bài báo gốc:*
1. Ở WikiPeople Table 1: `280,520 + 7,389 = 287,909` (lệch 9 so với tổng `287,918` in trong bảng); `36,597 + 971 = 37,568` (lệch 18 so với tổng `37,586` in trong bảng).
2. Ở Sec. 4.4 (tr. 9), văn bản viết JF17K test có `73.6%` hyper-relational facts, mâu thuẫn với Table 1 và Sec. 4.3.1 (tr. 9) đều ghi `57.6%` (`14,151 / 24,568 = 57.6%`).

#### Kiểm định giả thuyết Null Model vs Basic (Sec. 4.2, tr. 7)
- So sánh 9 baseline học từ triplet trên **Basic** (base triplet gốc) so với **Null Model** (rút ngẫu nhiên 1 triplet bằng relation path từ biểu diễn n-ary phẳng):
  - **WikiPeople:** Basic vượt Null Model trung bình **+77.5%** (Head/Tail) và **+58.3%** (Relation).
  - **JF17K:** Basic vượt Null Model trung bình **+125.2%** (Head/Tail; Abstract/Sec. 1 ghi 125.27%) và **+114.9%** (Relation).
  - Kiểm định one-tailed paired t-test trên cả 9 baseline bác bỏ giả thuyết null ở mức ý nghĩa `p-value << 0.01`.

#### Bảng 2 (Table 2, tr. 8): Kết quả đầy đủ Link Prediction trên WikiPeople và JF17K

| Setting | Method | WikiPeople H/T MRR | WikiPeople H/T H@10 | WikiPeople H/T H@1 | WikiPeople Rel MRR | WikiPeople Rel H@10 | WikiPeople Rel H@1 | JF17K H/T MRR | JF17K H/T H@10 | JF17K H/T H@1 | JF17K Rel MRR | JF17K Rel H@10 | JF17K Rel H@1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Null Model** | TransE | 0.2021 | 0.4377 | 0.1031 | 0.2060 | 0.2626 | 0.1683 | 0.1916 | 0.3553 | 0.1079 | 0.6240 | 0.7356 | 0.5522 |
| | TransH | 0.1998 | 0.4400 | 0.0992 | 0.2203 | 0.2909 | 0.1785 | 0.1916 | 0.3529 | 0.1093 | 0.6382 | 0.7543 | 0.5623 |
| | TransR | 0.2009 | 0.4355 | 0.1015 | 0.1485 | 0.1972 | 0.1196 | 0.1921 | 0.3603 | 0.1085 | 0.6201 | 0.7207 | 0.5543 |
| | TransD | 0.1083 | 0.3416 | 0.0074 | 0.2985 | 0.4816 | 0.2089 | 0.0626 | 0.1890 | 0.0028 | 0.2155 | 0.2894 | 0.1718 |
| | Rescal | 0.1325 | 0.2986 | 0.0626 | 0.6561 | 0.8174 | 0.5474 | 0.1095 | 0.2031 | 0.0630 | 0.5679 | 0.6781 | 0.4954 |
| | DistMult | 0.1144 | 0.3083 | 0.0385 | 0.4281 | 0.5520 | 0.3315 | 0.0997 | 0.2145 | 0.0475 | 0.0512 | 0.2255 | 0.0323 |
| | ComplEx | 0.1050 | 0.2932 | 0.0329 | 0.3719 | 0.4467 | 0.3093 | 0.0828 | 0.1824 | 0.0382 | 0.1283 | 0.3277 | 0.0474 |
| | Analogy | 0.1144 | 0.2991 | 0.0406 | 0.4178 | 0.4903 | 0.3535 | 0.0917 | 0.1952 | 0.0438 | 0.1167 | 0.2495 | 0.0581 |
| | ConvE | 0.2383 | 0.4548 | 0.1470 | N/A | N/A | N/A | 0.2270 | 0.4174 | 0.1357 | N/A | N/A | N/A |
| **Basic** | TransE | 0.3242 | 0.6064 | 0.1216 | 0.3482 | 0.4200 | 0.2734 | 0.2556 | 0.4529 | 0.1576 | 0.8574 | 0.9064 | 0.8270 |
| | TransH | 0.3206 | 0.6029 | 0.1155 | 0.3724 | 0.4448 | 0.2980 | 0.2570 | 0.4564 | 0.1619 | 0.8618 | 0.9134 | 0.8328 |
| | TransR | 0.3264 | 0.6090 | 0.1236 | 0.2446 | 0.4996 | 0.1651 | 0.2806 | 0.4974 | 0.1791 | 0.8431 | 0.8924 | 0.8137 |
| | TransD | 0.2200 | 0.5414 | 0.0205 | 0.5657 | 0.8804 | 0.4160 | 0.1343 | 0.3105 | 0.0501 | 0.6803 | 0.7872 | 0.6189 |
| | Rescal | 0.2772 | 0.4915 | 0.1404 | 0.7936 | 0.9023 | 0.7306 | 0.1709 | 0.3340 | 0.0952 | 0.7887 | 0.8491 | 0.7480 |
| | DistMult | 0.2468 | 0.5087 | 0.0645 | 0.6008 | 0.6776 | 0.5479 | 0.1752 | 0.3531 | 0.0955 | 0.2779 | 0.5340 | 0.1381 |
| | ComplEx | 0.2466 | 0.4944 | 0.0648 | 0.5676 | 0.6135 | 0.5367 | 0.1669 | 0.3307 | 0.0906 | 0.2380 | 0.3445 | 0.1765 |
| | Analogy | 0.2521 | 0.5033 | 0.0688 | 0.5984 | 0.6386 | 0.5699 | 0.1776 | 0.3471 | 0.0996 | 0.2667 | 0.4247 | 0.1773 |
| | ConvE | 0.4781 | 0.6533 | 0.3666 | N/A | N/A | N/A | 0.3190 | 0.5470 | 0.2129 | N/A | N/A | N/A |
| **Relation Path** | TransE | 0.3191 | 0.6067 | 0.1160 | 0.2773 | 0.3379 | 0.2444 | 0.2832 | 0.4826 | 0.1832 | 0.8251 | 0.8940 | 0.7814 |
| | TransH | 0.3198 | 0.6084 | 0.1155 | 0.2399 | 0.3267 | 0.1906 | 0.2863 | 0.4899 | 0.1850 | 0.8179 | 0.8897 | 0.7738 |
| | TransR | 0.3214 | 0.6086 | 0.1167 | 0.1593 | 0.2154 | 0.1272 | 0.3075 | 0.5170 | 0.2051 | 0.6866 | 0.7779 | 0.6383 |
| | TransD | 0.2083 | 0.5228 | 0.0146 | 0.3344 | 0.5053 | 0.2443 | 0.1279 | 0.3204 | 0.0362 | 0.4333 | 0.5561 | 0.3676 |
| | Rescal | 0.2637 | 0.4780 | 0.1255 | 0.7535 | 0.8673 | 0.6895 | 0.1692 | 0.3188 | 0.0966 | 0.8336 | 0.8957 | 0.7914 |
| | DistMult | 0.2400 | 0.4987 | 0.0588 | 0.5787 | 0.6429 | 0.5360 | 0.2261 | 0.4084 | 0.1368 | 0.2817 | 0.5551 | 0.1574 |
| | ComplEx | 0.2415 | 0.4861 | 0.0672 | 0.4975 | 0.5415 | 0.4716 | 0.2193 | 0.3930 | 0.1352 | 0.2126 | 0.3361 | 0.1477 |
| | Analogy | 0.2443 | 0.4936 | 0.0688 | 0.5139 | 0.5555 | 0.4887 | 0.2244 | 0.3986 | 0.1413 | 0.2523 | 0.4308 | 0.1625 |
| | ConvE | 0.4700 | 0.6537 | 0.3527 | N/A | N/A | N/A | 0.3665 | 0.5876 | 0.2574 | N/A | N/A | N/A |
| **Reification** | TransE | 0.3207 | 0.5977 | 0.1224 | 0.3253 | 0.3850 | 0.2747 | 0.2285 | 0.3806 | 0.1503 | 0.8793 | 0.9187 | 0.8559 |
| | TransH | 0.3244 | 0.6011 | 0.1242 | 0.3160 | 0.3873 | 0.2694 | 0.2302 | 0.3815 | 0.1538 | 0.8774 | 0.9218 | 0.8506 |
| | TransR | 0.3225 | 0.6002 | 0.1225 | 0.2396 | 0.2968 | 0.1817 | 0.2838 | 0.4722 | 0.1914 | 0.8751 | 0.9157 | 0.8510 |
| | TransD | 0.2123 | 0.5253 | 0.0195 | 0.5293 | 0.8611 | 0.3821 | 0.0950 | 0.2121 | 0.0366 | 0.5562 | 0.6610 | 0.5010 |
| | Rescal | 0.2751 | 0.4815 | 0.1430 | 0.7684 | 0.8816 | 0.7053 | 0.1354 | 0.2608 | 0.0759 | 0.6958 | 0.7620 | 0.6556 |
| | DistMult | 0.2276 | 0.4867 | 0.0519 | 0.5902 | 0.6611 | 0.5422 | 0.1523 | 0.2888 | 0.0875 | 0.1135 | 0.3251 | 0.0332 |
| | ComplEx | 0.2365 | 0.4795 | 0.0614 | 0.5375 | 0.5882 | 0.5039 | 0.1325 | 0.2552 | 0.0760 | 0.1311 | 0.2451 | 0.0717 |
| | Analogy | 0.2478 | 0.4901 | 0.0718 | 0.5838 | 0.6277 | 0.5562 | 0.1329 | 0.2594 | 0.0742 | 0.1548 | 0.2983 | 0.0852 |
| | ConvE | 0.4657 | 0.6434 | 0.3559 | N/A | N/A | N/A | 0.3469 | 0.5410 | 0.2500 | N/A | N/A | N/A |
| **Original** | m-TransH | 0.0633 | 0.3006 | 0.0633 | N/A | N/A | N/A | 0.2060 | 0.4627 | 0.2060 | N/A | N/A | N/A |
| | RAE | 0.0586 | 0.3064 | 0.0586 | N/A | N/A | N/A | 0.2153 | 0.4668 | 0.2153 | N/A | N/A | N/A |
| | NaLP | 0.4084 | 0.5461 | 0.3311 | 0.4818 | 0.8516 | 0.3198 | 0.2209 | 0.3310 | 0.1650 | 0.6391 | 0.8215 | 0.5472 |
| | NaLP-Fix | 0.4202 | 0.5564 | 0.3429 | 0.8200 | 0.9757 | 0.7197 | 0.2446 | 0.3585 | 0.1852 | 0.7469 | 0.8921 | 0.6665 |
| | **HINGE** | **0.4763** | **0.5846** | **0.4154** | **0.9500** | **0.9977** | **0.9159** | **0.4489** | **0.6236** | **0.3611** | **0.9367** | **0.9894** | **0.9014** |

*(Ghi chú: Trên WikiPeople Head/Tail, ConvE ở chế độ Basic đạt MRR 0.4781 và H@10 0.6533 cao hơn HINGE 0.4763 và 0.5846, nhưng HINGE vượt ở H@1: 0.4154 vs 0.3666; mức cải thiện trung bình 3 chỉ số trong Table 3 là +0.81%.)*

#### Bảng 3 (Table 3, tr. 9): Mức cải thiện trung bình của HINGE so với baseline triple-only tốt nhất
*(So với ConvE cho Head/Tail; Rescal/TransH/TransE cho Relation. Null Model bị loại.)*

| Dataset Transformation Setting | WikiPeople Head/Tail | WikiPeople Relation | JF17K Head/Tail | JF17K Relation |
| :--- | :---: | :---: | :---: | :---: |
| **Basic** | 0.81% | 18.55% | 41.45% | 8.41% |
| **Relation Path** | 2.85% | 24.65% | 22.96% | 12.24% |
| **Reification** | 3.28% | 22.22% | 29.71% | 6.52% |

- So với **Basic**, trên WikiPeople: Relation Path giảm trung bình 3.4% (H/T) và 20.5% (Rel); Reification giảm 2.2% (H/T) và 5.7% (Rel) (Sec. 4.3.1, tr. 9).
- So với **NaLP-Fix** (Sec. 4.3.2, tr. 9): HINGE cải thiện **+13.2%** (H/T) và **+15.1%** (Rel) trên WikiPeople; **+84.1%** (H/T) và **+23.8%** (Rel) trên JF17K. Bản thân NaLP-Fix cải thiện so với NaLP: +2.8% (H/T), +69.9% (Rel) trên WikiPeople; +10.4% (H/T), +15.8% (Rel) trên JF17K.

#### Bảng 4 (Table 4, tr. 10): Phân tách kết quả trên Triple Fact và Hyper-Relational Fact

| Fact Type | Method | WikiPeople H/T MRR | WikiPeople H/T H@10 | WikiPeople H/T H@1 | WikiPeople Rel MRR | WikiPeople Rel H@10 | WikiPeople Rel H@1 | JF17K H/T MRR | JF17K H/T H@10 | JF17K H/T H@1 | JF17K Rel MRR | JF17K Rel H@10 | JF17K Rel H@1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Triple Fact** | NaLP-Fix | 0.4216 | 0.5592 | 0.3436 | 0.8057 | 0.9728 | 0.7022 | 0.0901 | 0.1802 | 0.0464 | 0.6005 | 0.8253 | 0.4806 |
| | **HINGE** | **0.4765** | **0.5874** | **0.3937** | **0.9493** | **0.9979** | **0.9145** | **0.2641** | **0.4965** | **0.1572** | **0.8723** | **0.9846** | **0.7965** |
| **Hyper-relational Fact** | NaLP-Fix | 0.3050 | 0.4757 | 0.2154 | 0.7605 | 0.9476 | 0.6517 | 0.3420 | 0.4760 | 0.2693 | 0.8542 | 0.9381 | 0.8067 |
| | **HINGE** | **0.3213** | **0.4888** | **0.2322** | **0.9432** | **1.0000** | **0.8876** | **0.5850** | **0.7172** | **0.5112** | **0.9841** | **0.9929** | **0.9785** |

#### Bảng 5 (Table 5, tr. 10): Kết quả Key/Value Prediction trên sự kiện siêu quan hệ

| Method | WikiPeople Value MRR | WikiPeople Value H@10 | WikiPeople Value H@1 | WikiPeople Key MRR | WikiPeople Key H@10 | WikiPeople Key H@1 | JF17K Value MRR | JF17K Value H@10 | JF17K Value H@1 | JF17K Key MRR | JF17K Key H@10 | JF17K Key H@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NaLP-Fix | 0.5301 | 0.6377 | 0.4581 | 0.7121 | 0.8713 | 0.6317 | 0.4251 | 0.5789 | 0.3426 | 0.7643 | 0.8970 | 0.6945 |
| **HINGE** | **0.5552** | **0.6647** | **0.5000** | **0.9402** | **0.9910** | **0.9007** | **0.5506** | **0.6880** | **0.4714** | **0.9986** | **0.9996** | **0.9978** |

- Cải thiện trung bình của HINGE so với NaLP-Fix (Sec. 4.5, tr. 9): **+6.0%** (Value) và **+29.4%** (Key) trên WikiPeople; **+28.7%** (Value) và **+28.6%** (Key) trên JF17K.

### 1.5. Giao thức Đánh giá & Hạn chế được Ghi nhận

- **Giao thức lọc (Filtered setting, Sec. 4.1.4 & Sec. 4.5, tr. 7, 9):** Thay phần tử bị thiếu bằng toàn bộ thực thể (hoặc quan hệ) ứng viên; loại bỏ các ứng viên tạo thành sự kiện đúng đã xuất hiện trong tập train hoặc test (ngoại trừ chính test fact đang xét); chấm điểm toàn bộ ứng viên còn lại và xếp hạng giảm dần. Báo cáo **MRR**, **Hits@10**, **Hits@1** (không báo cáo MR hay Hits@5).
- **Hạn chế (được chỉ ra trong bài hoặc bởi StarE & GRAN):**
  1. **Trong bài (Sec. 5, tr. 10):** Chưa hỗ trợ literals (số, văn bản) và dữ liệu đa phương thức (hình ảnh).
  2. **Được StarE (Sec. 2, tr. 7347) chỉ ra:** (a) HINGE tách sự kiện thành các bộ năm `(h, r, t, k_i, v_i)` độc lập rồi `min-pool`, thiếu độ chi tiết khi biểu diễn một instance quan hệ gắn kèm tập qualifier; (b) HINGE phải huấn luyện tuần tự theo curriculum learning (sắp xếp sự kiện theo số lượng qualifier tăng dần), gây tốn kém trên đồ thị lớn.
  3. **Được GRAN (Sec. 1, Sec. 4.2, Appendix C) chỉ ra:** (a) Các cặp `(k_i, v_i)` được mô hình hóa độc lập trước khi gộp `min`, bỏ qua tương quan ngữ nghĩa trực tiếp giữa các cặp qualifier với nhau; (b) Chấm điểm từng sự kiện theo cặp dương-âm (1-1 scoring) khiến đánh giá và hội tụ chậm hơn nhiều so với 1-N scoring.

---

## 2. StarE (Galkin et al., EMNLP 2020)

- **Thông tin xuất bản:** Mikhail Galkin, Priyansh Trivedi, Gaurav Maheshwari, Ricardo Usbeck, Jens Lehmann. *"Message Passing for Hyper-Relational Knowledge Graphs"*. Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP 2020), pages 7346-7359, November 16-20, 2020.
- **Mã nguồn & Dữ liệu:** `https://github.com/migalkin/StarE` (Footnote 8, tr. 7351); WD50K tại `https://zenodo.org/record/4036498` (Footnote 5, tr. 7350).

### 2.1. Bài toán giải quyết, hạn chế công trình trước & Biểu diễn đầu vào

- **Hạn chế của công trình trước (Sec. 1 & Sec. 2, tr. 7346-7348):**
  1. **Mô hình n-ary / hypergraph (`m-TransH`, `RAE`, `HypE`, `HSimple`, `GETD`):** Chuyển sự kiện siêu quan hệ thành một quan hệ trừu tượng duy nhất (ví dụ `educatedAt_academicDegree`) làm mất hoàn toàn phân biệt vai trò entity-relation giữa main triple và qualifier; ghép tổ hợp quan hệ chính-phụ gây bùng nổ tổ hợp; riêng `GETD` chỉ hỗ trợ arity cố định (phải tách riêng 3-ary và 4-ary).
  2. **`NaLP`:** Tách `(s, p, o)` nhân tạo thành `(p_s: s)` và `(p_o: o)` ngang hàng với `k` qualifier -> không phân biệt ngữ nghĩa giữa main triple và qualifier.
  3. **`HINGE`:** Tách thành từng quintuple rồi `min-pool`, và yêu cầu huấn luyện tuần tự kiểu curriculum learning theo số lượng qualifier tăng dần.
  4. **GNN cũ (`GCN`, `GAT`, `GIN`, `R-GCN`, `CompGCN`):** Chưa hỗ trợ cấu trúc siêu quan hệ có qualifier gắn trên cạnh.
  5. **Lỗi nghiêm trọng của 2 bộ benchmark cũ (Sec. 5, tr. 7350):**
     - **WikiPeople:** ~13% statements chứa ít nhất 1 literal; sau khi lọc bỏ literal, chỉ còn **< 3%** (2.6%) statements có qualifier, và trong số đó ~**80%** chỉ có đúng 1 qualifier -> điểm tổng bị thống trị bởi triple-only facts.
     - **JF17K:** Chứa **~44.5%** test statements có cùng main triple `(s, r, o)` với train statements (data leakage nghiêm trọng, cho phép mô hình triple-only học thuộc).
- **Định nghĩa hình thức đầu vào (Sec. 3, tr. 7348):**
  - Đồ thị siêu quan hệ `G = (V, R, E)`, mỗi cạnh `e_j in V x R x V x P(R x V)` viết dưới dạng `(s, r, o, Q)`, với `(s, r, o)` là main triple và `Q = {(qr_i, qv_i)}` là tập cặp qualifier (`qr_i in R, qv_i in V`).
  - Tiền xử lý đồ thị (Sec. 3, Footnote 2, tr. 7348-7350): Thêm cạnh nghịch đảo `(o, r^{-1}, s, Q)` giữ nguyên tập `Q` và cạnh self-loop `(v, r_self, v)`.
  - Biểu diễn thưa (Appendix B, Fig. 7, tr. 7357): Dùng 2 ma trận COO thưa nối qua chỉ số sự kiện `k` duy nhất (1 ma trận cho `(s, o, r, index)`, 1 ma trận cho `(index, qr, qv)`), độ phức tạp bộ nhớ `O(|E| + |Q|)`.
- **Ví dụ minh họa cụ thể (Running Example, Fig. 1, Sec. 3, tr. 7346, 7348):**
  - Hai sự kiện về `Albert Einstein (Q937)` với quan hệ `educated at (P69)`:
    1. `(Albert Einstein [Q937], educated at [P69], ETH Zurich [Q11942], {(Academic degree [P512]: Bachelor [Q787674]), (Academic major [P812]: Mathematics [Q853077])})`.
    2. `(Albert Einstein [Q937], educated at [P69], University of Zurich [Q206702], {(Academic degree [P512]: Doctorate [Q849697]), (Academic major [P812]: Physics [Q413])})`.

### 2.2. Kiến trúc, Công thức, Huấn luyện & Phạm vi dự đoán

- **Kiến trúc Encoder-Decoder (Sec. 4, Fig. 2 & Fig. 3, tr. 7349-7350):**
  1. **StarE Encoder (Message Passing GNN mở rộng từ CompGCN):**
     - Tổng hợp các cặp qualifier của cạnh `r` nối `u` và `v` (Eq. 7):
       $$\mathbf{h}_q = \mathbf{W}_q \sum_{(qr, qv) \in Q_{j_{rvu}}} \phi_q(\mathbf{h}_{qr}, \mathbf{h}_{qv})$$
     - Trộn biểu diễn quan hệ chính `h_r` với vector qualifier `h_q` qua hàm `gamma` (Eq. 6 - bản chọn mặc định là weighted sum; ngoài ra thử `concat` `[h_r, h_q]` và `mul` `h_r * h_q`):
       $$\gamma(\mathbf{h}_r, \mathbf{h}_q) = \alpha \odot \mathbf{h}_r + (1 - \alpha) \odot \mathbf{h}_q$$
     - Cập nhật biểu diễn nút `v` qua message passing có trọng số theo hướng `W_{lambda(r)}` (incoming, outgoing, self-loop) và hàm hợp thành `phi_r` (Eq. 5):
       $$\mathbf{h}_v = f\left(\sum_{(u, r) \in \mathcal{N}(v)} \mathbf{W}_{\lambda(r)} \phi_r\big(\mathbf{h}_u, \gamma(\mathbf{h}_r, \mathbf{h}_q)_{vu}\big)\right)$$
     - Sau `L` lớp StarE, thu được ma trận nhúng đã cập nhật `(V_bar, R_bar)`.
  2. **Transformer Decoder mặc định (`StarE + Trf`, Sec. 4, Fig. 3, tr. 7349-7350):**
     - Với truy vấn `(s, r, Q)` cần dự đoán `o`: tuyến tính hóa thành chuỗi `[s, r, qr_1, qv_1, qr_2, qv_2, ..., PAD]` và tra cứu vector từ `(V_bar, R_bar)` qua `Index Select`.
     - Đưa qua khối Transformer (2 lớp, hidden dim 512, 4 heads) -> trung bình hóa đầu ra (`Pooling`) -> lớp Fully Connected thu vector truy vấn cố định `QUERY` -> nhân vô hướng với `V_bar` và qua hàm `sigmoid`: `sigmoid(QUERY . V_bar)` tạo phân phối xác suất trên toàn bộ thực thể `V`.
  3. **Các Decoder thử nghiệm thêm (Appendix D, tr. 7358-7359):** `StarE + ConvE` (2D CNN kernel 7x7, 200 filters, lr 0.001), `StarE + ConvKB` (2D CNN kernel `L_Q x 7`, 200 filters, lr 0.001), `StarE + MskTrf` (chèn token `[MASK]` vào vị trí `o`: `(s, r, [MASK], Q)`, lấy biểu diễn tại `[MASK]` qua FC, lr 0.0001).
- **Hàm mất mát, Huấn luyện & Siêu tham số (Sec. 6.1, Appendix C, Table 5, tr. 7351, 7358):**
  - Huấn luyện theo chế độ **1-N scoring** với **Binary Cross-Entropy (BCE) loss + label smoothing (0.1)**, tối ưu bằng **Adam**.
  - Số epochs: **500** trên WikiPeople; **400** trên JF17K và các bản WD50K.
  - Cấu hình chọn tốt nhất (Table 5, Appendix C): 2 StarE layers, embedding dim `200`, batch size `128`, lr `0.0001`, `phi_q = phi_r = rotate` (RotatE), `gamma = weighted sum` với `alpha = 0.8`, qualifier aggregation = `sum`, StarE dropout `0.3`, Transformer 2 layers / hidden dim `512` / `4` heads / dropout `0.1`, label smoothing `0.1`. Độ dài tối đa sự kiện: `15` (tối đa 6 cặp qualifier) cho WD50K & JF17K; `7` cho WikiPeople.
- **Phạm vi dự đoán (Prediction Scope - Sec. 4 & Sec. 6.1, tr. 7349, 7351):**
  - **Chỉ dự đoán Subject (`s`) và Object (`o`) của main triple** (thông qua inverse relations cho truy vấn `s`), sau đó lấy trung bình. Không đánh giá dự đoán qualifier value (`qv_i`), primary relation (`r`), hay qualifier relation (`qr_i`).

### 2.3. Chỉ mục Hình vẽ & Phân tích Trực quan các Khối Kiến trúc

| Hình | Chú thích gốc (Exact Caption) | Tệp ảnh PNG |
| :--- | :--- | :--- |
| **Figure 1** (tr. 7346) | *"Figure 1: A comparison of triple-based and hyper-relational facts."* | [02_StarE_Galkin2020_EMNLP_p1.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/02_StarE_Galkin2020_EMNLP_p1.png) |
| **Figure 2** (tr. 7349) | *"Figure 2: The mechanism in which STARE encodes a hyper-relational fact from Fig. 1.B..."* | [02_StarE_Galkin2020_EMNLP_p4.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/02_StarE_Galkin2020_EMNLP_p4.png) |
| **Figure 3** (tr. 7349) | *"Figure 3: Architecture of a STARE based link prediction model..."* | [02_StarE_Galkin2020_EMNLP_p4.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/02_StarE_Galkin2020_EMNLP_p4.png) |
| **Figure 4** (tr. 7353) | *"Figure 4: Statement length experiment. STARE (H) + Transformer (H) saturates after two qualifiers with slightly increase, whereas Transformer (H) is unstable in handling qualifiers."* | [02_StarE_Galkin2020_EMNLP_p8.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/02_StarE_Galkin2020_EMNLP_p8.png) |
| **Figure 5 & 6** (tr. 7357) | *"Figure 5: Number of qualifiers per statement"* & *"Figure 6: In-degree distribution"* | [02_StarE_Galkin2020_EMNLP_p12.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/02_StarE_Galkin2020_EMNLP_p12.png) |
| **Figure 7** (tr. 7357) | *"Figure 7: Sparse representation for hyper-relational facts..."* | [02_StarE_Galkin2020_EMNLP_p12.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/02_StarE_Galkin2020_EMNLP_p12.png) |
| **Figure 8** (tr. 7359) | *"Figure 8: Gamma experiment."* | [02_StarE_Galkin2020_EMNLP_p14.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/02_StarE_Galkin2020_EMNLP_p14.png) |

- **Ánh xạ trực quan từng khối trên Figure 2 & Figure 3 (`02_StarE_Galkin2020_EMNLP_p4.png`):**
  - **Figure 2 (Cơ chế StarE message passing):** Hàng trên cùng gồm 6 ô đầu vào: `r` (`P69`), `q_r1` (`P512`), `q_v1` (`Q849697`), `q_r2` (`P812`), `q_v2` (`Q853077` - *lưu ý nhỏ: trên ảnh gốc bài báo in nhầm mã Q853077 của Mathematics thay vì Q413 Physics cho Q206702*), `o` (`Q206702`). Từng cặp `(q_r1, q_v1)` và `(q_r2, q_v2)` đi qua `phi_q` -> hội tụ tại nút tổng `Sigma` -> qua `W_q` -> hợp nhất với `r` tại nút `gamma` -> hợp thành với `o` tại `phi_r` -> nhân `W_{lambda(r)}` -> tổng hợp cùng các cạnh khác tại `Sigma` để cập nhật nút đích `s` (`Q937`).
  - **Figure 3 (Toàn bộ pipeline LP):** `Initial Embedding Matrices (V, R)` -> `StarE Encoder` -> `Updated Embedding Matrices (V_bar, R_bar)` -> `Index Select` -> chuỗi vector `[s, r, q_r1, q_v1, q_r2, q_v2, PAD, PAD]` -> `Transformer + Pooling + Fully Connected` -> `sigmoid(QUERY . V_bar) -> Distribution over V`.
- **Phân tích Figure 4 & Figure 8:**
  - **Figure 4 (`p8.png`, Sec. 6.3):** Thay đổi trần số qualifier `n in [1..6]` trên 4 tập WD50K. Đường liền (`StarE`) bão hòa sau `n = 2` và giữ ổn định hoặc tăng nhẹ; đường đứt (`Trf(S)`, tức Transformer (H) không có StarE) suy giảm khi `n` tăng.
  - **Figure 8 (`p14.png`, Appendix E):** Biểu đồ cột so sánh 3 hàm `gamma` (`sum` với `alpha=0.8`, `concat`, `mul`) trên 4 chỉ số (MRR, H@1, H@5, H@10) và 4 tập WD50K -> cả ba cho kết quả gần như tương đương, chứng tỏ StarE bền vững với lựa chọn `gamma`.

### 2.4. Toàn bộ Bảng Thực nghiệm đã Kiểm chứng

#### Bảng 1 (Table 1, tr. 7350): Thống kê WD50K và các benchmark cũ
*(WD50K lấy từ Wikidata dump tháng 8/2019 dựa trên seed entities từ FB15K-237 qua P646, bỏ literals, bỏ thực thể xuất hiện < 2 lần, loại mọi train/valid statement trùng main triple với test. Tỷ lệ rò rỉ nghịch đảo trực tiếp/ngữ nghĩa P1696 còn lại < 4%, tức 1.6k / 46k test instances - Appendix A. 99.9% = 236,393 statements có <= 5 qualifiers, 114 statements còn lại có tối đa 20 qualifiers.)*

| Dataset | Statements | w/ Quals (%) | Entities | Relations | E in quals | R in quals | Train | Valid | Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WD50K** | 236,507 | 32,167 (13.6%) | 47,156 | 532 | 5,460 | 45 | 166,435 | 23,913 | 46,159 |
| **WD50K (33)** | 102,107 | 31,866 (31.2%) | 38,124 | 475 | 6,463 | 47 | 73,406 | 10,568 | 18,133 |
| **WD50K (66)** | 49,167 | 31,696 (64.5%) | 27,347 | 494 | 7,167 | 53 | 35,968 | 5,154 | 8,045 |
| **WD50K (100)** | 31,314 | 31,314 (100%) | 18,792 | 279 | 7,862 | 75 | 22,738 | 3,279 | 5,297 |
| **WikiPeople** | 369,866 | 9,482 (2.6%) | 34,839 | 375 | 416 | 35 | 294,439 | 37,715 | 37,712 |
| **JF17K** | 100,947 | 46,320 (45.9%) | 28,645 | 322 | 3,652 | 180 | 76,379 | - | 24,568 |

#### Bảng 2 (Table 2, tr. 7351): Link Prediction (S/O) trên WikiPeople và JF17K

| Exp # | Method | WikiPeople MRR | WikiPeople H@1 | WikiPeople H@5 | WikiPeople H@10 | JF17K MRR | JF17K H@1 | JF17K H@5 | JF17K H@10 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | m-TransH | 0.063 | 0.063 | - | 0.300 | 0.206 | 0.206 | - | 0.463 |
| 1 | RAE | 0.059 | 0.059 | - | 0.306 | 0.215 | 0.215 | - | 0.469 |
| 1 | NaLP-Fix | 0.420 | 0.343 | - | 0.556 | 0.245 | 0.185 | - | 0.358 |
| 1 | HINGE | 0.476 | **0.415** | - | 0.585 | 0.449 | 0.361 | - | 0.624 |
| 1,4 | Transformer (H) | 0.469 | 0.403 | 0.538 | 0.586 | 0.512 | 0.434 | 0.593 | 0.665 |
| 1,4 | **StarE (H) + Transformer (H)** | **0.491** | 0.398 | **0.592** | **0.648** | **0.574** | **0.496** | **0.658** | **0.725** |
| 4 | Transformer (T) | 0.474 | 0.419 | 0.532 | 0.575 | 0.537 | 0.473 | 0.606 | 0.663 |
| 4 | StarE (T) + Transformer (T) | 0.493 | 0.400 | 0.592 | 0.648 | 0.562 | 0.493 | 0.637 | 0.702 |

*(Lưu ý kiểm chứng: Sec. 6.1 tr. 7351 ghi mức tăng trên JF17K là "11.3 (25%) MRR, 13 (33%) H@1, 7.8 (12%) H@10", hơi lệch nhẹ so với hiệu trực tiếp trên Table 2 giữa StarE (H) 0.574/0.496/0.725 và HINGE 0.449/0.361/0.624 hay Transformer (H) 0.512/0.434/0.665.)*

#### Bảng 3 (Table 3, tr. 7352): Link Prediction (S/O) trên WD50K và các biến thể tỷ lệ qualifier

| Exp # | Method | WD50K MRR | WD50K H@1 | WD50K H@10 | WD50K(33) MRR | WD50K(33) H@1 | WD50K(33) H@10 | WD50K(66) MRR | WD50K(66) H@1 | WD50K(66) H@10 | WD50K(100) MRR | WD50K(100) H@1 | WD50K(100) H@10 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | Baseline (Transformer (T)) | 0.275 | 0.207 | 0.404 | 0.218 | 0.158 | 0.334 | 0.270 | 0.197 | 0.417 | 0.351 | 0.261 | 0.530 |
| 4 | StarE (T) + Transformer (T) | 0.308 | 0.228 | 0.465 | 0.246 | 0.173 | 0.388 | 0.297 | 0.212 | 0.470 | 0.380 | 0.276 | 0.584 |
| 4 | NaLP-Fix | 0.177 | 0.131 | 0.264 | 0.204 | 0.164 | 0.277 | 0.334 | 0.284 | 0.423 | 0.458 | 0.398 | 0.563 |
| 4 | HINGE | 0.243 | 0.176 | 0.377 | 0.253 | 0.190 | 0.372 | 0.378 | 0.307 | 0.512 | 0.492 | 0.417 | 0.636 |
| 1,2,4 | Baseline (Transformer (H)) | 0.286 | 0.222 | 0.406 | 0.276 | 0.227 | 0.371 | 0.404 | 0.352 | 0.502 | 0.562 | 0.499 | 0.677 |
| 1,2,4 | **StarE (H) + Transformer (H)** | **0.349** | **0.271** | **0.496** | **0.331** | **0.268** | **0.451** | **0.481** | **0.420** | **0.594** | **0.654** | **0.588** | **0.777** |

- Khoảng cách H@1 giữa `StarE (H) + Trf (H)` và `Trf (H)` tăng dần theo tỷ lệ qualifier: **+4.1** trên WD50K(33), **+6.8** trên WD50K(66), **+8.9** trên WD50K(100) (Sec. 6.2).
- Trên WD50K(100), H@1 của StarE (H) là **0.588**, vượt cả H@10 của triple baseline StarE (T) (**0.584**) và Transformer (T) (**0.530**) (Sec. 6.4).

#### Bảng 4 (Table 4, tr. 7353): Thí nghiệm rò rỉ dữ liệu trên JF17K gốc vs JF17K đã làm sạch
*(H = StarE (H) + Transformer (H); T = Transformer (T). Cả hai sụt giảm ~20 điểm MRR sau khi xóa leakage.)*

| Metric | JF17K (original) H | JF17K (original) T* | JF17K (cleaned) H | JF17K (cleaned) T |
| :--- | :---: | :---: | :---: | :---: |
| **MRR** | 0.574 | 0.534 | 0.376 | 0.334 |
| **H@1** | 0.496 | 0.471 | 0.278 | 0.242 |
| **H@5** | 0.658 | 0.602 | 0.485 | 0.428 |
| **H@10** | 0.725 | 0.661 | 0.582 | 0.514 |

*\*Lưu ý kiểm chứng:* Trên Table 2, `Transformer (T)` trên JF17K ghi `0.537 / 0.473 / 0.606 / 0.663`, còn trên Table 4 ghi `0.534 / 0.471 / 0.602 / 0.661`.

#### Bảng 6 (Table 6, Appendix D, tr. 7359): So sánh các Decoder ghép với StarE Encoder

| Method | WD50K MRR | WD50K H@1 | WD50K H@10 | WD50K(33) MRR | WD50K(33) H@1 | WD50K(33) H@10 | WD50K(66) MRR | WD50K(66) H@1 | WD50K(66) H@10 | WD50K(100) MRR | WD50K(100) H@1 | WD50K(100) H@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **StarE + Trf** | **0.349** | **0.271** | **0.496** | **0.331** | **0.268** | 0.451 | **0.481** | **0.420** | 0.594 | **0.654** | **0.588** | **0.777** |
| StarE + ConvE | 0.341 | 0.260 | **0.496** | 0.323 | 0.254 | **0.456** | 0.460 | 0.392 | 0.590 | 0.627 | 0.550 | 0.772 |
| StarE + ConvKB | 0.323 | 0.241 | 0.479 | 0.316 | 0.247 | 0.448 | 0.448 | 0.377 | 0.584 | 0.621 | 0.544 | 0.763 |
| StarE + MskTrf | 0.341 | 0.262 | 0.489 | 0.324 | 0.260 | 0.446 | 0.479 | 0.417 | **0.595** | 0.649 | 0.579 | 0.774 |

#### Phần cứng, Số lượng tham số & Thời gian chạy (Appendix C, tr. 7358)
- Phần cứng: **1 GPU Tesla V100** (khuyến nghị >= 12 GB VRAM).
- Thời gian & Tham số cho `StarE (H) + Transformer (H)`:
  - **WD50K:** 10.8M tham số, ~**2 ngày** (400 epochs).
  - **WD50K (33):** 9M tham số, ~**20 giờ**.
  - **WD50K (66):** 6.8M tham số, ~**9 giờ** *(bài báo gốc đánh máy thiếu chữ "(66)" ở dòng này)*.
  - **WD50K (100):** 5M tham số, ~**5 giờ**.
  - **JF17K:** 7.1M tham số, ~**10 giờ** (400 epochs).
  - **WikiPeople:** 8.2M tham số, ~**4 ngày** (500 epochs).

### 2.5. Giao thức Đánh giá & Hạn chế được Ghi nhận

- **Giao thức đánh giá (Sec. 6.1, tr. 7351):** Filtered setting theo Bordes et al. (2013), đánh giá riêng lẻ dự đoán subject và object rồi lấy trung bình; báo cáo **MRR, H@1, H@5, H@10**.
- **Hạn chế:**
  1. **Trong bài (Sec. 6.3, Sec. 7):** Hiệu năng bão hòa sau 2 cặp qualifier (chưa rõ do đặc tính dữ liệu hay giới hạn tổng hợp của mô hình); chỉ đánh giá link prediction S/O (chưa làm node/graph classification hay dự đoán qualifier/relation).
  2. **Được GRAN (Sec. 1, Sec. 4.2, Appendix C) chỉ ra:** (a) Bộ mã hóa GNN trên toàn đồ thị quá nặng về tính toán (chậm gấp 9-10 lần GRAN trên WikiPeople-); (b) Bộ giải mã Transformer tuyến tính hóa truy vấn bằng vanilla self-attention nên bỏ qua cấu trúc cục bộ của sự kiện n-ary trong quá trình giải mã.

---

## 3. GRAN (Wang et al., Findings of ACL-IJCNLP 2021)

- **Thông tin xuất bản:** Quan Wang, Haifeng Wang, Yajuan Lyu, Yong Zhu (Baidu Inc.). *"Link Prediction on N-ary Relational Facts: A Graph-based Approach"*. Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021, pages 396-407, August 1-6, 2021.
- **Mã nguồn:** `https://github.com/PaddlePaddle/Research/tree/master/KG/ACL2021_GRAN` (Footnote 1, tr. 396).

### 3.1. Bài toán giải quyết, hạn chế công trình trước & Biểu diễn đầu vào

- **Hạn chế của công trình trước (Sec. 1 & Sec. 4.2, tr. 396-397, 400):**
  1. **Nhóm flat n-ary (`RAE`, `NaLP`, `RAM`, `n-CP`, `n-TuckER`, `GETD`):** Coi mọi thuộc tính (attribute) trong sự kiện n-ary có tầm quan trọng ngang nhau; các phương pháp phân rã tensor (`n-CP`, `n-TuckER`, `GETD`) chỉ hoạt động trên tập dữ liệu cùng arity cố định.
  2. **Nhóm primary triple + auxiliary pairs tách rời (`HINGE`, `NeuInfer`):** Mô hình hóa từng cặp thuộc tính-giá trị độc lập trước bước tổng hợp cuối cùng, bỏ qua mối tương quan ngữ nghĩa trực tiếp giữa các cặp auxiliary với nhau.
  3. **Nhóm Encoder-Decoder (`StarE`, `Hy-Transformer`):** StarE gánh bộ mã hóa đồ thị rất nặng về tính toán (trong khi theo Yu & Yang 2021, encoder nặng có thể không cần thiết nếu decoder đủ biểu cảm); cả StarE và Hy-Transformer đều dùng vanilla Transformer decoder, chỉ bắt phụ thuộc toàn cục (global) mà bỏ qua cấu trúc cục bộ (local) của sự kiện n-ary khi giải mã.
- **Định nghĩa hình thức đầu vào & Biểu diễn đồ thị không đồng nhất (Sec. 2 & Sec. 3.1, tr. 397-398):**
  - Sự kiện n-ary `F = ((s, r, o), {(a_i: v_i)}_{i=1}^m)` có arity `n = m + 2`, được biểu diễn tương đương thành một **đồ thị không đồng nhất (heterogeneous graph)** `G = (V, L)`:
    - Tập đỉnh `V = {r, s, o, a_1, ..., a_m, v_1, ..., v_m}` với `|V| = 2m + 3`, hàm gán loại đỉnh `phi: V -> {entity, relation}`.
    - Tập cạnh `L` gồm `2m + 2` cạnh vô hướng thuộc **4 loại cạnh** (`psi: L -> {subject-relation, object-relation, relation-attribute, attribute-value}`):
      - 1 cạnh `subject-relation`: `(s, r)`
      - 1 cạnh `object-relation`: `(o, r)`
      - `m` cạnh `relation-attribute`: `{(r, a_i)}_{i=1}^m`
      - `m` cạnh `attribute-value`: `{(a_i, v_i)}_{i=1}^m`
- **Ví dụ minh họa cụ thể (Running Example, Sec. 1, tr. 396-397):**
  - Sự kiện 5-ary: *"Marie Curie received Nobel Prize in Physics in 1903 together with Pierre Curie and Antoine Henri Becquerel"*.
  - Dạng primary triple + auxiliary pairs: Primary triple `(Marie Curie, award-received, Nobel Prize in Physics)` và 3 cặp auxiliary `{point-in-time: 1903, together-with: Pierre Curie, together-with: Antoine Henri Becquerel}`.
  - Ví dụ phụ về JF17K (Sec. 4.1, tr. 400): quan hệ `music.group_membership` với 3 giá trị `(Guitar, Dean Fertita, Queens of the Stone Age)`.

### 3.2. Kiến trúc, Công thức, Huấn luyện & Phạm vi dự đoán

- **Kiến trúc tổng thể (Sec. 3.2 & Appendix A, Fig. 2, tr. 398-399, 406-407):**
  - Không dùng GNN encoder trên toàn KG. Thay vào đó, với sự kiện thiếu 1 phần tử được thay bằng token đặc biệt `[MASK]`, toàn bộ đồ thị sự kiện `G_tilde` (`2m + 3` đỉnh) đi qua:
    1. **Input Embedding Layer:** Ánh xạ từng đỉnh (`r, ?, o, a_1, ..., a_m, v_1, ..., v_m`) sang vector chiều `d`.
    2. **Stack `L` lớp Graph Attention (Edge-biased fully-connected attention):** Mỗi lớp gồm 2 sub-layer (Edge-biased Multi-Head Attention + Element-wise Feed-Forward với kích hoạt **GELU**), bao quanh bởi Residual Connection + Layer Normalization (Appendix A; Sec. 3.3 có nhắc dùng batch normalization/dropout trong mục huấn luyện).
    3. **Prediction Layer:** Lấy vector trạng thái ẩn `h` của riêng token `[MASK]` sau lớp thứ `L` đưa qua 2 phép biến đổi tuyến tính và Softmax.
- **Công thức Edge-biased Fully-Connected Attention (Sec. 3.2, Eq. 1-3, tr. 398-399):**
  - Với mỗi head (`d_x = d, d_z = d / H`), độ tương đồng giữa đỉnh `i` và `j`:
    $$\alpha_{ij} = \frac{(\mathbf{W}^Q \mathbf{x}_i)^\top (\mathbf{W}^K \mathbf{x}_j + \mathbf{e}_{ij}^K)}{\sqrt{d_z}} \quad (1)$$
  - Cập nhật biểu diễn đỉnh `i`:
    $$\mathbf{z}_i = \sum_{j=1}^{|\mathcal{V}|} \frac{\exp(\alpha_{ij})}{\sum_{k=1}^{|\mathcal{V}|} \exp(\alpha_{ik})} (\mathbf{W}^V \mathbf{x}_j + \mathbf{e}_{ij}^V) \quad (2)$$
  - Định nghĩa Edge-aware Attentive Biases `(e_{ij}^K, e_{ij}^V) in R^{d_z}` (chia sẻ trên mọi lớp và mọi head, Eq. 3):
    $$(\mathbf{e}_{ij}^K, \mathbf{e}_{ij}^V) = \begin{cases} (0, 0), & \text{if } (i, j) \notin \mathcal{L} \\ (\mathbf{e}_1^K, \mathbf{e}_1^V), & \text{if } \psi(i, j) = \text{subject-relation} \\ (\mathbf{e}_2^K, \mathbf{e}_2^V), & \text{if } \psi(i, j) = \text{object-relation} \\ (\mathbf{e}_3^K, \mathbf{e}_3^V), & \text{if } \psi(i, j) = \text{relation-attribute} \\ (\mathbf{e}_4^K, \mathbf{e}_4^V), & \text{if } \psi(i, j) = \text{attribute-value} \end{cases} \quad (3)$$
- **Lớp Dự đoán & Hàm mất mát (Sec. 3.3, Eq. 4-5, tr. 399):**
  - Từ một sự kiện huấn luyện `F`, tạo toàn bộ **`2m + 3` mẫu huấn luyện** (mỗi mẫu che 1 đỉnh bằng `[MASK]`).
  - Dự đoán phân phối xác suất `p` (chia sẻ ma trận `W_2` với input embedding layer, Eq. 4):
    $$\mathbf{p} = \text{Softmax}\big(\mathbf{W}_2^\top (\mathbf{W}_1 \mathbf{h} + \mathbf{b}_1) + \mathbf{b}_2\big) \quad (4)$$
  - Hàm mất mát Cross-Entropy với Label Smoothing tách biệt cho entity (`epsilon^(e)`) và relation (`epsilon^(r)`) (Eq. 5; lưu ý bài báo in thiếu dấu trừ trước tổng `sum_t y_t log p_t` theo quy ước tối thiểu hóa cross-entropy):
    $$\mathcal{L} = \sum_t y_t \log p_t \quad (5)$$
    trong đó `y_t = 1 - epsilon` cho nhãn đúng và `epsilon / (|E| - 1)` (hoặc `|R| - 1`) cho nhãn khác.
- **Optimizer & Siêu tham số cố định (Sec. 3.3, Sec. 4.3, Appendix B, tr. 399, 401, 407):**
  - Adam optimizer, warmup tuyến tính 10% số bước đầu rồi suy giảm tuyến tính (linear decay).
  - Cố định trên mọi bộ dữ liệu: `L = 12` lớp graph attention, `H = 4` heads, hidden size `d = 256`, batch size `b = 1024`, learning rate `eta = 5e-4`.
  - Ba biến thể ablation (Sec. 4.3): **GRAN-hete** (4 loại cạnh Eq. 3), **GRAN-homo** (1 cặp bias `(e^K, e^V)` chung cho mọi cạnh, bỏ dị biệt loại cạnh), **GRAN-complete** (`(0, 0)` cho mọi cặp đỉnh -> suy biến về vanilla Transformer).
- **Phạm vi dự đoán (Prediction Scope - Sec. 2 Def. 2, Sec. 4.4-4.5):**
  - **Đầy đủ nhất trong cả 3 mô hình:** Dự đoán bất kỳ đỉnh nào trong đồ thị sự kiện: **All Entities** (`s, o, v_1, ..., v_m`), **Subject/Object** (`s, o`), **All Relations** (`r, a_1, ..., a_m`), và **Primary Relation** (`r`).

### 3.3. Chỉ mục Hình vẽ & Phân tích Trực quan các Khối Kiến trúc

| Hình | Chú thích gốc (Exact Caption) | Tệp ảnh PNG |
| :--- | :--- | :--- |
| **Figure 1** (tr. 396) | *"Figure 1: An n-ary fact as a heterogenous graph, with relations/attributes and entities/values as vertices, and four types of edges designed between the vertices."* | [03_GRAN_Wang2021_ACLFindings_p1.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/03_GRAN_Wang2021_ACLFindings_p1.png) |
| **Figure 2** (tr. 398) | *"Figure 2: Overview of the graph learning process, with edge-biased fully-connected attention illustrated."* | [03_GRAN_Wang2021_ACLFindings_p3.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/03_GRAN_Wang2021_ACLFindings_p3.png) |

- **Ánh xạ trực quan từng khối trên Figure 1 & Figure 2 (`p1.png`, `p3.png`):**
  - **Figure 1 (`p1.png`):** Hình vuông biểu diễn `Relation/attribute` (`r, a_1, a_2, ..., a_m`); hình tròn biểu diễn `Entity/value` (`s, o, v_1, v_2, ..., v_m`). Nút `r` nằm ở trung tâm, nối sang trái với `s` (cạnh gạch đơn `subject-relation`) và `o` (cạnh gạch đôi `object-relation`), nối sang phải với từng `a_i` (cạnh mũi tên đối đầu `relation-attribute`), và mỗi `a_i` nối với `v_i` tương ứng (cạnh mũi tên chữ X `attribute-value`).
  - **Figure 2 trái (`p3.png`):** Đầu vào `r, ?, o, a_1, ..., a_m, v_1, ..., v_m` -> `Input Embedding` -> khối lặp `L x` gồm `[Edge-biased fully-connected attention -> Add & Norm -> Feed Forward -> Add & Norm]` (có đường kết nối tắt residual đi vòng qua từng sub-layer) -> chỉ lấy nhánh của token `?` (`[MASK]`) đưa vào `Linear & Softmax` -> xuất thực thể dự đoán `s`.
  - **Figure 2 phải (`p3.png`):** Ma trận attention vuông kích thước `(2m + 3) x (2m + 3)` với hàng và cột đánh nhãn `r, s, o, a_1, ..., a_m, v_1, ..., v_m`. Phần lớn các ô để trắng (`Normal attention`, bias = 0); các ô có cạnh thật được tô họa tiết riêng cho từng loại cạnh: `(r, s)` và `(s, r)` là họa tiết X (`subject-relation`), `(r, o)` và `(o, r)` là họa tiết lưới (`object-relation`), `(r, a_i)` và `(a_i, r)` là sọc dọc (`relation-attribute`), `(a_i, v_i)` và `(v_i, a_i)` là sọc ngang (`attribute-value`).

### 3.4. Toàn bộ Bảng Thực nghiệm đã Kiểm chứng

#### Bảng 1 (Table 1, tr. 401): Thống kê 7 bộ dữ liệu thử nghiệm
*(Khi không có dev set trên JF17K, tách 20% train làm dev để chọn siêu tham số, sau đó gộp train+dev huấn luyện lại và đánh giá trên test giống StarE.)*

| Dataset | All facts | Higher-arity facts (%) | Entities | Relations | Train | Dev | Test | Arity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **JF17K** | 100,947 | 46,320 (45.9%) | 28,645 | 501 | 76,379 | – | 24,568 | 2-6 |
| **WikiPeople** | 382,229 | 44,315 (11.6%) | 47,765 | 193 | 305,725 | 38,223 | 38,281 | 2-9 |
| **WikiPeople-** | 369,866 | 9,482 (2.6%) | 34,825 | 178 | 294,439 | 37,715 | 37,712 | 2-7 |
| **JF17K-3** | 34,544 | 34,544 (100%) | 11,541 | 208 | 27,635 | 3,454 | 3,455 | 3 |
| **JF17K-4** | 9,509 | 9,509 (100%) | 6,536 | 69 | 7,607 | 951 | 951 | 4 |
| **WikiPeople-3** | 25,820 | 25,820 (100%) | 12,270 | 112 | 20,656 | 2,582 | 2,582 | 3 |
| **WikiPeople-4** | 15,188 | 15,188 (100%) | 9,528 | 95 | 12,150 | 1,519 | 1,519 | 4 |

*(Ghi chú: Số `#Relations` của JF17K ở GRAN là 501 và WikiPeople- là 178, khác với 322 và 375 ở HINGE/StarE do cách đếm/ánh xạ thuộc tính của bộ mã nguồn JF17K/WikiPeople.)*

#### Bảng 2 (Table 2, tr. 402): Entity Prediction trên tập mixed-arity (JF17K, WikiPeople, WikiPeople-)

| Method | JF17K All MRR | JF17K All H@1 | JF17K All H@10 | JF17K S/O MRR | JF17K S/O H@1 | JF17K S/O H@10 | WikiPeople All MRR | WikiPeople All H@1 | WikiPeople All H@10 | WikiPeople- S/O MRR | WikiPeople- S/O H@1 | WikiPeople- S/O H@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RAE | .310 | .219 | .504 | .215 | .215 | .467 | .172 | .102 | .320 | .059 | .059 | .306 |
| NaLP | .366 | .290 | .516 | .221 | .165 | .331 | .338 | .272 | .466 | .408 | .331 | .546 |
| HINGE | – | – | – | .449 | .361 | .624 | – | – | – | .476 | .415 | .585 |
| NeuInfer | .517 | .436 | .675 | – | – | – | .350 | .282 | .467 | – | – | – |
| RAM | .539 | .463 | .690 | – | – | – | .380 | .279 | .539 | – | – | – |
| StarE | – | – | – | .574 | .496 | .725 | – | – | – | .491 | .398 | **.648** |
| Hy-Transformer | – | – | – | .582 | .501 | .742 | – | – | – | .501 | .426 | .634 |
| **GRAN-hete** | **.656** | **.582** | **.799** | **.617** | **.539** | **.770** | **.479** | **.410** | **.604** | **.503** | **.438** | .620 |
| GRAN-homo | .650 | .576 | .795 | .611 | .533 | .767 | .465 | .386 | .602 | .487 | .410 | .618 |
| GRAN-complete | .622 | .546 | .774 | .591 | .510 | .753 | .460 | .381 | .601 | .489 | .413 | .617 |

#### Bảng 3 (Table 3, tr. 402): Relation Prediction trên tập mixed-arity (JF17K, WikiPeople, WikiPeople-)

| Method | JF17K All MRR | JF17K All H@1 | JF17K All H@10 | JF17K Primary MRR | JF17K Primary H@1 | JF17K Primary H@10 | WikiPeople All MRR | WikiPeople All H@1 | WikiPeople All H@10 | WikiPeople- Primary MRR | WikiPeople- Primary H@1 | WikiPeople- Primary H@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NaLP | .825 | .762 | .927 | .639 | .547 | .822 | .735 | .595 | .938 | .482 | .320 | .852 |
| HINGE | – | – | – | .937 | .901 | .989 | – | – | – | .950 | .916 | **.998** |
| NeuInfer | .861 | .832 | .904 | – | – | – | .765 | .686 | .897 | – | – | – |
| **GRAN-hete** | **.996** | **.993** | **.999** | **.992** | **.988** | **.998** | **.960** | **.946** | **.977** | **.957** | **.942** | .976 |
| GRAN-homo | .980 | .965 | .998 | .964 | .939 | .997 | .940 | .910 | .975 | .932 | .899 | .971 |
| GRAN-complete | .979 | .963 | .998 | .963 | .935 | .997 | .940 | .910 | .976 | .935 | .902 | .974 |

#### Bảng 4 (Table 4, tr. 403): Entity Prediction (All Entities) trên 4 tập single-arity (3-ary & 4-ary)

| Method | JF17K-3 MRR | JF17K-3 H@1 | JF17K-3 H@10 | JF17K-4 MRR | JF17K-4 H@1 | JF17K-4 H@10 | WikiPeople-3 MRR | WikiPeople-3 H@1 | WikiPeople-3 H@10 | WikiPeople-4 MRR | WikiPeople-4 H@1 | WikiPeople-4 H@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RAE | .505 | .430 | .644 | .707 | .636 | .835 | .239 | .168 | .379 | .150 | .080 | .273 |
| NaLP | .515 | .431 | .679 | .719 | .673 | .805 | .301 | .226 | .445 | .342 | .237 | .540 |
| n-CP | .700 | .635 | .827 | .787 | .733 | .890 | .330 | .250 | .496 | .265 | .169 | .445 |
| n-TuckER | .727 | .664 | .852 | .804 | .748 | .902 | .365 | .274 | .548 | .362 | .246 | .570 |
| GETD | .732 | .669 | .856 | .810 | .755 | .913 | .373 | .284 | .558 | .386 | .265 | .596 |
| **GRAN-hete** | **.806** | **.759** | **.896** | **.852** | **.801** | **.939** | **.416** | **.325** | **.608** | **.431** | **.309** | **.642** |
| GRAN-homo | .803 | .755 | **.896** | .848 | .795 | .937 | .410 | .315 | .606 | .426 | .305 | .631 |
| GRAN-complete | .730 | .670 | .862 | .844 | .794 | .930 | .408 | .314 | .602 | .365 | .248 | .604 |

#### Bảng 5 (Table 5, tr. 403): Phân tách Ablation theo Arity (`n = 2` vs `n > 2`, MRR)

| Variant | JF17K S/O (n=2) | JF17K S/O (n>2) | JF17K Values (n>2) | WikiPeople S/O (n=2) | WikiPeople S/O (n>2) | WikiPeople Values (n>2) | WikiPeople- S/O (n=2) | WikiPeople- S/O (n>2) | WikiPeople- Values (n>2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GRAN-hete** | **.413** | **.768** | **.758** | **.495** | **.361** | **.471** | **.503** | **.505** | **.713** |
| GRAN-homo | .409 | .759 | .753 | .479 | .354 | .467 | .487 | .486 | .690 |
| GRAN-complete | .409 | .725 | .705 | .478 | .353 | .415 | .489 | .480 | .665 |

- Chênh lệch lớn nhất của `GRAN-hete` so với `GRAN-complete` nằm ở nhóm dự đoán **Values (`n > 2`)**: +0.053 trên JF17K, +0.056 trên WikiPeople, +0.048 trên WikiPeople-.

#### Bảng 6 (Table 6, Appendix B, tr. 407): Cấu hình Siêu tham số tối ưu của GRAN

| Dataset | `epsilon^(e)` | `epsilon^(r)` | Dropout `rho` | Epochs `tau` |
| :--- | :---: | :---: | :---: | :---: |
| **JF17K** | .9 | .0 | .2 | 160 |
| **WikiPeople** | .2 | .2 | .1 | 200 |
| **WikiPeople-** | .2 | .1 | .1 | 160 |
| **JF17K-3** | .8 | .2 | .2 | 180 |
| **JF17K-4** | .8 | .0 | .3 | 160 |
| **WikiPeople-3** | .8 | .4 | .3 | 100 |
| **WikiPeople-4** | .8 | .4 | .3 | 100 |

#### Phần cứng & So sánh Thời gian chạy với StarE (Appendix C, tr. 407)
- Phần cứng: **1 GPU 16GB V100** (cùng dòng V100 với StarE).
- Tổng thời gian (gồm cả training + evaluation):
  - **JF17K:** ~**3 giờ** (đạt 0.617 S/O MRR) vs StarE ~**10 giờ** (đạt 0.574 MRR) -> nhanh hơn ~3.3x.
  - **WikiPeople-:** ~**10 giờ** (đạt 0.503 S/O MRR) vs StarE ~**4 ngày** (đạt 0.491 MRR) -> nhanh hơn **9-10x**.
  - **WikiPeople:** ~17 giờ; **JF17K-3:** ~1 giờ; **JF17K-4, WikiPeople-3, WikiPeople-4:** ~0.5 giờ mỗi tập.

### 3.5. Giao thức Đánh giá & Hạn chế được Ghi nhận

- **Giao thức lọc (Filtered setting, Sec. 4.4, tr. 401):** Thay phần tử cần dự đoán bằng `[MASK]`, lấy phân phối xác suất trên toàn bộ `E` (hoặc `R`), loại bỏ các ứng viên tạo thành sự kiện đã tồn tại trong **train, dev, hoặc test split**, sau đó xếp hạng giảm dần và tính **MRR, H@1, H@10**.
- **Hạn chế:**
  1. **Trong bài (Sec. 6, tr. 404):** (a) **Chưa đánh giá trên WD50K** và FB-AUTO (để dành cho future work) - điều này có nghĩa kết quả chính của GRAN chỉ báo cáo trên JF17K (vốn có 44.5% test leakage theo StarE) và WikiPeople/WikiPeople- (chỉ có 2.6% hyper-relational facts sau khi lọc literal); (b) Chưa khảo sát tác động của positional embeddings hay các dạng attentive bias khác; (c) Chưa tích hợp dữ liệu bổ sung như mô tả văn bản thực thể.
  2. **Đánh đổi kiến trúc:** Vì loại bỏ hoàn toàn GNN encoder trên toàn đồ thị, GRAN chỉ nhìn vào cấu trúc nội bộ của từng sự kiện đơn lẻ (fact-level graph) mà không tổng hợp trực tiếp lân cận đa bước (multi-hop neighborhood) từ toàn đồ thị lúc suy luận; ngoài ra vẫn là mô hình **transductive** thuần túy (phụ thuộc bảng tra cứu embedding cố định của tập thực thể `E`, không tổng quát hóa được cho thực thể chưa thấy).
