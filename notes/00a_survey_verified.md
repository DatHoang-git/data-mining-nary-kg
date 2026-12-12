# Xác minh trực tiếp Survey: Wei et al. (EMNLP 2025)

Nguồn xác minh trực tiếp:
- Văn bản trích xuất (thứ tự đọc): `/mnt/lamviec/PROJECTS/Data Mining/papers/txt/00_Survey_Wei2025_EMNLP.txt`
- Văn bản giữ bố cục bảng: `/mnt/lamviec/PROJECTS/Data Mining/papers/txt_layout/00_Survey_Wei2025_EMNLP.txt`
- Hình ảnh gốc từ PDF: `00_Survey_Wei2025_EMNLP_p2.png`, `00_Survey_Wei2025_EMNLP_p3.png`, `00_Survey_Wei2025_EMNLP_p4.png`, `00_Survey_Wei2025_EMNLP_p16.png`

---

## 1. Metadata & Phạm vi (Scope Verification)

- **Tiêu đề chính xác:** *A Survey of Link Prediction in N-ary Knowledge Graphs* (tr. 28545)
- **Tác giả:** Jiyao Wei$^{1,2}$, Saiping Guan$^{1,2*}$, Da Li$^{1,2}$, Zhongni Hou$^3$, Miao Su$^{1,2}$, Yucan Guo$^{1,2}$, Xiaolong Jin$^{1,2*}$, Jiafeng Guo$^{1,2}$, Xueqi Cheng$^{1,2}$ (*Corresponding Authors: Saiping Guan, Xiaolong Jin)
- **Đơn vị:** $^1$School of Computer Science and Technology, University of Chinese Academy of Sciences; $^2$State Key Laboratory of AI Safety, Institute of Computing Technology, Chinese Academy of Sciences; $^3$Meituan.
- **Hội nghị & Năm xuất bản:** *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP 2025)*, pages 28545-28567, November 4-9, 2025 (©2025 Association for Computational Linguistics).
- **Kho mã nguồn/tổng hợp tài liệu của survey:** `https://github.com/JiyaoWei/LP_NKGs` (footnote 1, tr. 28546).
- **Quy mô bao phủ:** Gần 50 phương pháp (`nearly 50 methods`) và hơn 10 bộ benchmark (`over 10 benchmarks`) cho bài toán link prediction trên NKG (Section 1, tr. 28546; Appendix B & Table 5, tr. 28560-28561).
- **Xác nhận sự vắng mặt của UniHR (AAAI 2026):** **XÁC NHẬN VẮNG MẶT HOÀN TOÀN.** Kết quả tìm kiếm toàn văn (`UniHR`, `2026`) trong toàn bộ nội dung và danh mục tài liệu tham khảo cho 0 kết quả. `UniHR` (AAAI 2026) là công trình hậu-survey (post-survey).

---

## 2. Thuật ngữ & Định nghĩa Hình thức (Section 2, tr. 28546-28548)

### 2.1. Định nghĩa KG, NKG, Arity và Link Prediction trong NKG (Section 2.1, tr. 28546)

- **Definition 1 (KG, tr. 28546):** Tập các sự kiện (facts), mỗi sự kiện được biểu diễn dưới dạng bộ ba $(h, r, t)$, trong đó $h$ là head entity, $t$ là tail entity, và $r$ là quan hệ (relation) giữa chúng.
  - Ví dụ trong bài: *"Biden is the president of the USA"* -> $(Biden, \text{the President of}, \text{the USA})$.
- **Definition 2 (NKG - N-ary Knowledge Graph, tr. 28546):** Tập các sự kiện, mỗi sự kiện có thể chứa nhiều hơn hai thực thể (`may contain more than two entities`), được gọi là **n-ary fact**.
- **Định nghĩa Arity (Section 2.1, tr. 28546 & Section 4.1, tr. 28552):** `Arity` là tổng số lượng thực thể ($n$) tham gia trong một n-ary fact.
  - Ví dụ trong bài (tr. 28546): *"Einstein studied physics at the University of Zurich and received his PhD."* chứa 4 thực thể (`Einstein`, `the University of Zurich`, `Physics`, `PhD`) -> gọi là **4-ary fact**.
- **Definition 3 (Link prediction in NKGs, tr. 28546):** Dự đoán các phần tử bị thiếu (`missing elements`) trong các sự kiện của NKG dựa trên các sự kiện đã tồn tại.
  - Ví dụ trong bài (tr. 28546): Dự đoán thực thể bị thiếu `the University of Zurich` trong n-ary fact *"Einstein studied physics at ? and received his PhD"*.
- **Số liệu bối cảnh (Section 1, tr. 28545):** Trong Freebase, hơn 1/3 số thực thể tham gia vào n-ary facts (Wen et al., 2016) và hơn 61% số facts là n-ary facts (Fatemi et al., 2021).
- **Lý do không dùng phân rã về bộ ba (Section 1, tr. 28545 & Appendix A, tr. 28559-28560):**
  - *Reification* (dùng thực thể ảo như CVT trong Freebase, ví dụ tách `meeting(UN, Geneva, 2023)` thành `(m1, organizer, UN)`, `(m1, location, Geneva)`, `(m1, year, 2023)`): giữ cấu trúc ngữ nghĩa nhưng tăng độ phức tạp đồ thị (thêm node và relation), tăng tham số mô hình, làm phức tạp suy luận.
  - *Star-to-Clique (S2C)* (nối trực tiếp mọi cặp thực thể, ví dụ `(UN, met_in, Geneva)`, `(UN, met_on, 2023)`, `(Geneva, hosted_in, 2023)`): không thêm thực thể ảo nhưng làm mờ ngữ cảnh ngữ nghĩa thống nhất của fact gốc và dễ gây suy luận sai.

### 2.2. Ba dạng Hình thức hóa N-ary Fact (Section 2.2, tr. 28546-28547; Figure 2, tr. 28547; Appendix D & Table 6, tr. 28560, 28562)

| Hình thức hóa (Formalization) | Ký hiệu toán học (Section 2.2) | Đặc điểm cấu trúc & Ưu điểm | Hạn chế (Cons) |
| :--- | :--- | :--- | :--- |
| **1. Hyperedge Formalization** (§2.2.1, tr. 28546; Wen et al., 2016) | $(H, e_1, \dots, e_n)$, với $e_*$ là thực thể thứ $*$ và hyperedge $H$ chỉ định vai trò (role) của từng thực thể. | - Kết nối trực tiếp nhiều thực thể trong cùng một fact.<br>- Tốt cho mô hình hóa quan hệ cấu trúc tổng thể giữa nhiều thực thể (Table 6).<br>- Khi là binary fact, tự động rút gọn về dạng bộ ba (triple) truyền thống. | - Các thực thể phải có **thứ tự cố định** và **số lượng thực thể cố định** cho từng loại hyperedge $H$; mỗi vị trí gắn cứng với một role cố định. |
| **2. Role-value Pair Formalization** (§2.2.2, tr. 28546-28547; Guan et al., 2019) | $\{r_i : v_i\}_{i=1}^{n}$, với $v_i$ là thực thể giữ vai trò $r_i$ trong fact; $n$ là tổng số thực thể. | - Các cặp role-value **không có thứ tự** (unordered) và cho phép **số lượng thực thể tùy ý**.<br>- Linh hoạt trong việc chỉ định vai trò ngữ nghĩa của từng thực thể (Table 6). | - **Không phân biệt được tầm quan trọng hoặc vai trò nổi trội khác nhau** giữa các thực thể trong cùng một fact (xem mọi cặp bình đẳng). |
| **3. Hyper-relational Formalization** (§2.2.3, tr. 28547; Rosso et al., 2020; Guan et al., 2020) | $((h, r, t), \{r_i : v_i\}_{i=1}^{n-2})$, gồm primary triple $(h, r, t)$ và tập các qualifier role-value pairs $\{r_i : v_i\}_{i=1}^{n-2}$ bổ nghĩa cho $(h, r, t)$. | - Phản ánh rõ sự khác biệt về mức độ quan trọng giữa thực thể chính (trong primary triple) và thực thể bổ trợ (qualifiers) (Table 6).<br>- Phổ biến nhất trong nghiên cứu hiện nay và tương thích tốt với bộ ba KG truyền thống (Appendix D, tr. 28560). | - **Không phù hợp** khi sự kiện không có chủ thể (`subject` / head entity) hoặc tân ngữ (`object` / tail entity) rõ ràng (§2.2.3, tr. 28547). |

### 2.3. Ví dụ cụ thể trong Survey (Section 2.2, tr. 28546-28547 & Figure 2, `p3.png`)

Survey sử dụng 2 sự kiện về Albert Einstein xuyên suốt Section 2.2 và Figure 2:

1. **Hyperedge Formalization:**
   - **Fact 1 (text §2.2.1, tr. 28546):** `(educated_with_degree_major, Einstein, Uni. Zurich, PhD, Physics)`
   - **Fact 2 (text §2.2.1, tr. 28546):** `(awarded_with_time_place, Einstein, Nobel Prize in Physics, 1921, Switzerland)`
   - *Ghi chú đối chiếu hình Figure 2 (`p3.png`):* Hyperedge labels khớp (`educated_with_degree_major`, `awarded_with_time_place`); node thời gian trong hình ghi `1921 year`.

2. **Role-value Pair Formalization:**
   - **Fact 1 (text §2.2.2, tr. 28546):** `{person : Einstein, institution : Uni. Zurich, degree : PhD, major : Physics}`
   - **Fact 2 (text §2.2.2, tr. 28547):** `{winner : Einstein, award : Nobel Prize in Physics, place : Switzerland, time : 1921}`
   - *Ghi chú đối chiếu hình Figure 2 (`p3.png`):* Khớp các role `degree`, `institution`, `major`, `person` (Fact 1) và `winner`, `award`, `time`, `place` (Fact 2); node thời gian trong hình ghi `1921 year`.

3. **Hyper-relational Formalization:**
   - **Fact 1 (text §2.2.3, tr. 28547):** `((Einstein, educated, Uni. Zurich), {major : Physics, degree : PhD})`
   - **Fact 2 (text §2.2.3, tr. 28547):** `((Einstein, won, Nobel Prize in Physics), {time : 1921, place : Switzerland})`
   - *Ghi chú đối chiếu hình Figure 2 (`p3.png`):* Trong sơ đồ Figure 2, quan hệ chính của Fact 1 ghi là `educated_in` (thay vì `educated`), quan hệ chính của Fact 2 ghi là `win prize` (thay vì `won`), và giá trị `time` ghi là `1921 year` (thay vì `1921`).

---

## 3. Cây phân loại đầy đủ (Complete Taxonomy Tree - Figure 3, tr. 28548 & Section 3, tr. 28548-28551)

### 3.1. Cây phân loại đầy đủ từ Figure 3 (`00_Survey_Wei2025_EMNLP_p4.png`) và Section 3

```text
Link Prediction in NKGs
├── 1. Spatial Mapping-based (§3.1)
│   ├── Euclidean Space-based Methods (§3.1.1)
│   │   └── m-TransH (Wen et al., 2016), RAE (Zhang et al., 2018), RETA (Rosso et al., 2021) [*]
│   ├── Hyperbolic Space-based Methods (§3.1.2)
│   │   └── HYPER2 (Yan et al., 2022a), PolygonE (Yan et al., 2022b), WPolygonE+ (Yan et al., 2022c)
│   └── Complex Space-based Methods (§3.1.3)
│       └── ShrinkE (Xiong et al., 2023), HYPERMONO (Hu et al., 2024)
│
├── 2. Tensor Decomposition-based Methods (§3.2)
│   └── HSimplE (Fatemi et al., 2021) [**], HypE (Fatemi et al., 2021), GETD (Liu et al., 2020), S2S (Di et al., 2021)
│
└── 3. Neural Network-based (§3.3)
    ├── FCN-based Methods (§3.3.1)
    │   └── NaLP (Guan et al., 2019), t-NaLP (Guan et al., 2021), NeuInfer (Guan et al., 2020)
    ├── CNN-based Methods (§3.3.2)
    │   └── [HINGE] (Rosso et al., 2020), s-HINGE (Lu et al., 2023b), RAM (Liu et al., 2021),
    │       EnhancE (Wang et al., 2023a), HyconvE (Wang et al., 2023b), HyCubE (Li et al., 2024e),
    │       HJE (Li et al., 2024d)
    ├── Transformer-based Methods (§3.3.3)
    │   └── [GRAN] (Wang et al., 2021b), HyTransformer (Yu and Yang, 2021), HyNT (Chung et al., 2023),
    │       NYLON (Yu et al., 2024), HIST (Li et al., 2024a)
    └── GNN-based Methods
        ├── General Scenario (§3.3.4)
        │   ├── [Trong Fig. 3]: [StarE] (Galkin et al., 2020), HAHE (Luo et al., 2023b),
        │   │   HyperFormer (Hu et al., 2023), QUAD (Shomer et al., 2022), MSeaKG (Di and Chen, 2023),
        │   │   DHGE (Luo et al., 2023a), HyperMLN (Chen et al., 2022), HELIOS (Lu et al., 2023a)
        │   └── [Phân nhánh nhỏ trong §3.3.4 text, tr. 28550]:
        │       ├── Fact Modeling Methods: StarE, QUAD, HAHE, HyperFormer, MSeaKG
        │       └── Schema Modeling Methods: DHKG/DHGE (Luo et al., 2023a), HELIOS (Lu et al., 2023a),
        │           HyperCL (Lu et al., 2024) [***]
        └── Special Scenario (§3.4)
            ├── Inductive (§3.4.2): QBLP (Ali et al., 2021), [MetaNIR] (Wei et al., 2025),
            │   + HART (Yin et al., 2025) [chỉ nêu trong §3.4.2 text & Table 12, không vẽ trong Fig. 3]
            ├── Few-shot (§3.4.3): HANCL (Zhang et al., 2022b), MetaRH (Wei et al., 2024)
            └── Temporal (§3.4.1): NE-NET / NE-Net (Hou et al., 2023), HypeTKG (Ding et al., 2023)
```

*Ghi chú đối chiếu chi tiết trong survey:*
- `[*]`: `RETA (Rosso et al., 2021)` xuất hiện trong Figure 3 ở nhánh Euclidean Space-based (§3.1.1), nhưng không có đoạn mô tả riêng trong văn bản §3.1 (tr. 28548).
- `[**]`: `HSimplE (Fatemi et al., 2021)` trong Figure 3 và §3.2 được ghi là `m-SimplE (Fatemi et al., 2021)` trong Table 6 (tr. 28562).
- `[***]`: `HyperCL (Lu et al., 2024)` được mô tả trong §3.3.4 (Schema Modeling) và xuất hiện trong Table 6, nhưng không có trong ô Figure 3; ngược lại `HyperMLN (Chen et al., 2022)` nằm trong ô Figure 3 (General Scenario GNN) nhưng được thảo luận chính ở §6.3 (Explainable Link Prediction, tr. 28553).

### 3.2. Vị trí chính xác của 4 mô hình trọng tâm (HINGE, StarE, GRAN, MetaNIR)

| Mô hình | Nhánh chính (Paradigm) | Nhánh phụ (Sub-branch) | Dạng hình thức hóa (Table 6, tr. 28562) | Vị trí trích dẫn trong Survey |
| :--- | :--- | :--- | :--- | :--- |
| **HINGE** (Rosso et al., 2020) | Neural Network-based (§3.3) | CNN-based Methods (§3.3.2) | Hyper-relational-based | Fig. 3 (tr. 28548), §3.3.2 (tr. 28549), Table 2 (tr. 28551), Table 4 (tr. 28553), Table 6 (tr. 28562), Table 10 (tr. 28565) |
| **StarE** (Galkin et al., 2020) | Neural Network-based (§3.3) | GNN-based -> General Scenario (§3.3.4, Fact Modeling) | Hyper-relational-based | Fig. 3 (tr. 28548), §3.3.4 (tr. 28550), Table 6 (tr. 28562), Table 11 & Table 12 (tr. 28566) |
| **GRAN** (Wang et al., 2021b) | Neural Network-based (§3.3) | Transformer-based Methods (§3.3.3) | Hyper-relational-based | Fig. 3 (tr. 28548), §3.3.3 (tr. 28549), Table 2 (tr. 28551), Table 4 (tr. 28553), Table 6 (tr. 28562), Table 11 (tr. 28566) |
| **MetaNIR** (Wei et al., 2025) | Neural Network-based (§3.3) | GNN-based -> Special Scenario (§3.4.2, Inductive) | *Không liệt kê trong Table 6* | Fig. 3 (tr. 28548), §3.4.2 (tr. 28551), Table 12 (tr. 28566) |

### 3.3. So sánh Ưu / Nhược điểm 3 hướng tiếp cận (Table 1 & Section 3.5-3.6, tr. 28551-28552)

Dữ liệu xác minh trực tiếp từ **Table 1 (tr. 28551)**, **Section 3.5 (tr. 28551)** và **Section 3.6 (tr. 28551-28552)**:

| Loại phương pháp | Tư tưởng mô hình hóa (Table 1) | Ưu điểm (Advantages) | Nhược điểm (Drawbacks) | Khuyến nghị chọn mô hình (§3.6) |
| :--- | :--- | :--- | :--- | :--- |
| **Spatial Mapping-based** | Dùng phép biến đổi không gian để mô hình hóa quan hệ giữa entities và roles, ép vector nhúng thỏa mãn ràng buộc hình học trong không gian nhúng. | - Độ phức tạp thời gian thấp, số tham số tối thiểu, huấn luyện nhanh.<br>- Xử lý tốt các tập dữ liệu lớn mà không tốn nhiều chi phí tính toán. | - **Khả năng biểu diễn hạn chế** (`limited expressive power`), không nắm bắt được tương tác phức tạp giữa entities và roles.<br>- **Kết quả dự đoán thường kém** (thấp nhất trong Table 4). | **Thường không được khuyến nghị**, trừ khi yêu cầu hiệu suất/tốc độ cực đoan. |
| **Tensor Decomposition-based** | Biểu diễn NKG như một tensor bậc cao (high-order tensor), trong đó mỗi ô (cell) biểu thị tính đúng đắn của fact tương ứng. | - **Khả năng biểu diễn mạnh về mặt lý thuyết**, nắm bắt được quan hệ và tương tác phức tạp trong NKG.<br>- Hiệu năng tương đối tốt hơn Spatial Mapping; có khả năng diễn giải cấu trúc cao (vd. S2S). | - **Độ phức tạp thời gian cao**, đặc biệt với n-ary facts có **arity lớn** (Table 1).<br>- Thường có **nhiều tham số hơn**, không thuận lợi cho NKG quy mô lớn (§3.5). (Ví dụ GETD không xử lý đồng thời facts có số thực thể khác nhau -> dễ gặp data sparsity, §3.2). | Phù hợp khi cần **structural interpretability** cao (ví dụ S2S), nhưng hiệu năng vẫn thua nhóm Neural Network (Table 4). |
| **Neural Network-based** | Dùng mạng nơ-ron (FCN, CNN, Transformer, GNN) để trích xuất đặc trưng từ n-ary facts và chấm điểm dự đoán phần tử thiếu. | - Trích xuất hiệu quả các đặc trưng phức tạp từ n-ary facts.<br>- **Độ chính xác dự đoán cao** (dẫn đầu nhất quán trên mọi benchmark trong Table 4). | - Quá trình huấn luyện thường cần **nhiều dữ liệu** và **thời gian huấn luyện lâu**.<br>- **Khả năng diễn giải kém** (`poor interpretability`). | - Cần độ chính xác cao & suy luận phức tạp: **GNN-based** (vd. HAHE).<br>- Tài nguyên hạn chế: **Neural đơn giản hơn** (vd. NeuInfer, HINGE). |

---

## 4. Thống kê Benchmark, Độ phức tạp & Bảng Kết quả (Chính xác từ Survey)

### 4.1. Độ phức tạp Thời gian & Không gian (Table 2, tr. 28551)

Ký hiệu trong Table 2: $n_e$ = số entities, $n_r$ = số roles, $n_a$ = maximum arity trong NKG, $d$ = chiều embedding. Nguồn gốc chú thích trong bài: m-TransH, RAE, HypE, HINGE, NeuInfer từ Liu et al. (2021); GETD và S2S từ Di et al. (2021). *(Lưu ý: GETD được nhắc trong chú thích Table 2 nhưng không có dòng dữ liệu trong bảng; năm của HypE trong bảng in là 2016 dù bài gốc Fatemi et al. là 2021).*

| Methods | Years (như in trong bảng) | Space Complexity | Time Complexity |
| :--- | :---: | :--- | :--- |
| m-TransH | 2016 | $O(n_e d + 2 n_r d)$ | $O(d)$ |
| HypE | 2016 | $O(n_e d + n_r d)$ | $O(d^2)$ |
| RAE | 2018 | $O(n_e d + 2 n_r d)$ | $O(d^2)$ |
| HINGE | 2020 | $O(n_e d + n_r n_a d)$ | $O(d^2)$ |
| NeuInfer | 2020 | $O(n_e d + n_r n_a d)$ | $O(d^2)$ |
| S2S | 2021 | $O(n_e d + n_r d)$ | $O(d)$ |
| GRAN | 2021 | $O(n_e d + n_r n_a d)$ | $O(d^2)$ |
| HAHE | 2023 | $O(n_e d + n_r n_a d)$ | $O(d^2)$ |

### 4.2. Thống kê các Bộ dữ liệu Benchmark (General & Special Scenarios)

#### A. General Scenarios (Table 3, Section 4.1, tr. 28552)
Nguồn: JF17K từ Freebase (Wen et al., 2016); WikiPeople (Guan et al., 2019) và WD50K (Galkin et al., 2020) từ Wikidata.
*(Lưu ý: Survey chỉ báo cáo tổng `#Facts`, không tách cột `#Train / #Valid / #Test` cho Table 3 - phần tách train/valid/test của General Scenarios là `NOT VERIFIED` từ survey này).*

| Dataset | `#E` (Entities) | `#R` (Roles) | `Arity` | `N` (Tỷ lệ n-ary facts) | `#Facts` |
| :--- | ---: | ---: | :---: | ---: | ---: |
| **JF17K** | 28,645 | 501 | 2-6 | 45.9% | 100,947 |
| **WikiPeople** | 47,765 | 193 | 2-9 | 11.6% | 382,229 |
| **WD50K** | 47,155 | 531 | 2-67 | 13.6% | 236,507 |

#### B. Temporal Scenarios (Table 7, Appendix F.1.1, tr. 28564)

| Dataset | `#Entities` | `#Timestamps` | Time Interval | `N (%)` | `#Train` | `#Valid` | `#Test` |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **NWIKI** | 17,481 | 205 | 1 year | 81.9% | 108,397 | 14,370 | 15,591 |
| **NICE** | 10,860 | 4,017 | 24 hours | 97.5% | 368,868 | 5,268 | 46,159 |
| **Wiki-hy** | 11,140 | 507 | 1 year | 9.5% | 111,252 | 13,900 | 13,926 |
| **YAGO-hy** | 10,026 | 188 | 1 year | 6.9% | 51,193 | 10,973 | 10,977 |

#### C. Few-shot Scenarios (Table 8, Appendix F.1.2, tr. 28564)
(`E-q`, `R-q`: số entities và roles trong qualifier role-value pairs; `Tasks`: số lượng tác vụ few-shot relation link prediction.)

| Dataset | `#Entities` | `#Relations` | `#E-q` | `#R-q` | `N (%)` | `#Tasks` | `#Facts` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **WikiAnimals** | 2,925,278 | 167 | 396,739 | 48 | 49.7% | 49 | 5,964,839 |
| **WikiCompanies** | 30,781 | 164 | 27,511 | 127 | 18.1% | 125 | 1,128,040 |
| **WD50K-Few** | 47,156 | 532 | 5,460 | 45 | 13.6% | 126 | 236,507 |
| **F-WikiPeople** | 40,529 | 237 | 4,663 | 75 | 9.0% | 30 | 319,140 |
| **F-JF17K** | 19,721 | 480 | 4,928 | 127 | 47.6% | 52 | 91,572 |
| **F-WD50K** | 43,802 | 697 | 10,242 | 85 | 13.1% | 118 | 379,653 |

#### D. Inductive Scenarios (Table 9, Appendix F.1.3, tr. 28565)
(`Inference`: đồ thị suy luận chứa các thực thể mới trong pha kiểm thử.)

| Dataset | Train `#Facts` | Train `N` | Valid `#Facts` | Valid `N` | Test `#Facts` | Test `N` | Inference `#Facts` | Inference `N` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **WD20K(25)** | 39,819 | 30.0% | 4,252 | 25.0% | 3,453 | 22.0% | 0 | 0 |
| **WD20K(100) V1** | 7,785 | 100.0% | 295 | 100.0% | 364 | 100.0% | 2,667 | 100.0% |
| **WD20K(100) V2** | 4,146 | 100.0% | 538 | 100.0% | 678 | 100.0% | 4,274 | 100.0% |
| **JF-Ext** | 3,305 | 54.0% | 1,061 | 30.0% | 1,283 | 21.0% | 5,012 | 28.1% |
| **WIKI-Ext** | 3,905 | 2.1% | 6,480 | 2.5% | 4,733 | 2.9% | 4,880 | 6.6% |
| **WD-Ext** | 5,112 | 1.0% | 2,610 | 3.6% | 3,053 | 2.0% | 3,382 | 6.1% |

### 4.3. Bảng Kết quả Thực nghiệm (Benchmark Results)

#### A. General Scenarios (Table 4, Section 4.3, tr. 28553)
Nguồn chú thích trong bảng: HypE và S2S lấy từ Di et al. (2021); các phương pháp khác từ Luo et al. (2023b). Dấu `-` nghĩa là bài gốc không đánh giá trên tập đó.

| Type | Method | JF17K MRR | JF17K Hits@1 | WikiPeople MRR | WikiPeople Hits@1 | WD50K MRR | WD50K Hits@1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Spatial mapping-based | m-TransH | 0.102 | 0.069 | - | - | - | - |
| Spatial mapping-based | RAE | 0.310 | 0.219 | 0.172 | 0.102 | - | - |
| Tensor Decomposition-based | HypE | 0.494 | 0.408 | 0.292 | 0.162 | - | - |
| Tensor Decomposition-based | S2S | 0.528 | 0.457 | 0.372 | 0.277 | - | - |
| Neural Network-based | HINGE | 0.473 | 0.397 | 0.333 | 0.259 | - | - |
| Neural Network-based | NeuInfer | 0.517 | 0.436 | 0.350 | 0.282 | 0.232 | 0.164 |
| Neural Network-based | GRAN | 0.656 | 0.582 | 0.479 | 0.410 | 0.309 | 0.240 |
| Neural Network-based | **HAHE** | **0.668** | **0.597** | **0.495** | **0.420** | **0.402** | **0.327** |

#### B. Temporal Scenarios (Table 10, Appendix F.3.1, tr. 28565)
Nguồn: NWIKI từ Hou et al. (2023); Wiki-hy từ Ding et al. (2023).

| Method | NWIKI MRR | NWIKI Hits@1 | NWIKI Hits@10 | Wiki-hy MRR | Wiki-hy Hits@1 | Wiki-hy Hits@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HINGE | 0.217 | 0.191 | 0.259 | 0.543 | 0.497 | 0.694 |
| HypE | 0.252 | 0.249 | 0.257 | 0.624 | 0.604 | 0.658 |
| CEN | 0.406 | 0.302 | 0.610 | - | - | - |
| DE-SimplE | 0.138 | 0.108 | 0.191 | 0.351 | 0.218 | 0.640 |
| TiGRN | 0.611 | 0.506 | 0.811 | - | - | - |
| NE-Net | 0.720 | 0.668 | 0.802 | - | - | - |
| HypeTKG | - | - | - | 0.693 | 0.642 | 0.792 |

#### C. Few-shot Scenarios (Table 11, Appendix F.3.2, tr. 28566)
Nguồn: WikiAnimals từ Zhang et al. (2022b); F-WD50K từ Wei et al. (2024). *(Cảnh báo bất thường số liệu gốc trong PDF: trên cột WikiAnimals, giá trị Hits@1 của StarE là `0.233` > Hits@10 `0.215`, và HANCL có Hits@1 `0.288` > Hits@10 `0.258`. Các con số dưới đây chép nguyên văn từ Table 11 của survey).*

| Method | WikiAnimals MRR | WikiAnimals Hits@1 | WikiAnimals Hits@10 | F-WD50K MRR | F-WD50K Hits@1 | F-WD50K Hits@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| StarE | 0.265 | 0.233 | 0.215 | 0.102 | 0.057 | 0.177 |
| GRAN | 0.253 | 0.199 | 0.221 | 0.126 | 0.077 | 0.222 |
| FSRL | 0.236 | 0.201 | 0.230 | - | - | - |
| FAAN | 0.270 | 0.225 | 0.246 | 0.116 | 0.059 | 0.226 |
| MetaR | - | - | - | 0.108 | 0.064 | 0.183 |
| HANCL | 0.318 | 0.288 | 0.258 | - | - | - |
| MetaRH | - | - | - | 0.192 | 0.109 | 0.340 |

#### D. Inductive Scenarios (Table 12, Appendix F.3.3, tr. 28566)
Nguồn: WD20K(100) V1 và V2 từ Yin et al. (2025); WD-Ext từ Wei et al. (2025).

| Method | WD20K(100) V1 MRR | V1 Hits@1 | V1 Hits@10 | WD20K(100) V2 MRR | V2 Hits@1 | V2 Hits@10 | WD-Ext MRR | WD-Ext Hits@1 | WD-Ext Hits@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BLP | 0.057 | 0.019 | 0.123 | 0.039 | 0.014 | 0.092 | - | - | - |
| CompGCN | 0.104 | 0.057 | 0.183 | 0.025 | 0.007 | 0.053 | - | - | - |
| StarE | 0.112 | 0.061 | 0.212 | 0.049 | 0.019 | 0.110 | 0.079 | 0.021 | 0.131 |
| QBLP | 0.107 | 0.039 | 0.245 | 0.066 | 0.034 | 0.120 | - | - | - |
| HART | 0.385 | 0.294 | 0.522 | 0.258 | 0.176 | 0.468 | - | - | - |
| **MetaNIR** | - | - | - | - | - | - | **0.582** | **0.433** | **0.901** |

---

## 5. Quy trình Đánh giá & Thách thức Mở (Sections 4-6, tr. 28552-28554; Appendix F.2, tr. 28563-28564)

### 5.1. Độ đo Đánh giá (Section 4.2, tr. 28552 & Appendix F.2, tr. 28563-28564)

Mô hình chấm điểm toàn bộ các ứng viên (`candidate answers`) và xếp hạng sao cho đáp án đúng có thứ hạng cao nhất. Hai độ đo được định nghĩa chính thức trong survey:

1. **Mean Reciprocal Rank (MRR) - Equation (1), tr. 28564:**
   $$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}$$
   Trong đó $Q$ là tập các truy vấn (`set of queries`), $\text{rank}_q$ là thứ hạng của đáp án đúng trong danh sách đã sắp xếp cho truy vấn $q$. Miền giá trị $[0, 1]$, càng cao càng tốt.

2. **Hits@K - Equation (2), tr. 28564:**
   $$\text{Hits@K} = \frac{|\{q \in Q : \text{rank}_q \le K\}|}{|Q|}$$
   Tỷ lệ truy vấn có đáp án đúng nằm trong top $K$, thường dùng $K \in \{1, 3, 5, 10\}$. Miền giá trị $[0, 1]$, càng cao càng tốt.

3. **Mean Rank (MR) và Quy ước Filtered / Raw Ranking:**
   - **Mean Rank (MR):** `NOT VERIFIED / ABSENT` - Survey **không** định nghĩa và không báo cáo Mean Rank ở bất kỳ phần nào.
   - **Filtered vs. Raw ranking convention:** `NOT VERIFIED / ABSENT` - Survey **không** thảo luận quy ước lọc (`filtered setting` / `raw setting`) khi tính thứ hạng trong Section 4.2 hay Appendix F.2. (Cần đối chiếu trực tiếp từ từng bài báo gốc của HINGE, StarE, GRAN, MetaNIR, UniHR).

### 5.2. Hướng nghiên cứu tương lai & Khoảng trống mở (Section 6, tr. 28552-28553 & Limitations, tr. 28554)

1. **Link Prediction in NKGs with LLMs (Section 6.1, tr. 28552-28553):**
   - Trong KG nhị phân truyền thống đã có nhiều hướng dùng LLM (KG-LLaMA, KICGPT, CTLP, KoPA, MuKDC), nhưng theo survey, **LLM vẫn chưa được áp dụng cho link prediction trên NKG**.
   - Hai rào cản chính được chỉ ra:
     1. Chuyển đổi các n-ary facts có cấu trúc phức tạp sang định dạng tương thích với LLM.
     2. Vượt qua giới hạn độ dài đầu vào (`input length limitations`) cản trở việc xử lý đồng thời toàn bộ tập thực thể ứng viên.
2. **Link Prediction in NKGs in Special Scenarios & Growing/Dynamic NKGs (Section 6.2, tr. 28553):**
   - Các kịch bản đặc biệt (temporal, inductive, few-shot) mới ở giai đoạn sơ khai:
     - Nhóm temporal (vd. Hou et al., 2023) bỏ qua cấu trúc cục bộ (`local structure`) của n-ary facts.
     - Nhóm few-shot (vd. Zhang et al., 2022b; Wei et al., 2024) đòi hỏi lượng lớn few-shot tasks để huấn luyện, khó xây dựng trong thực tế.
   - **Growing / Dynamic NKGs (Continual learning):** NKG thực tế liên tục phát sinh sự kiện mới; cần các phương pháp học thích nghi từ facts mới mà vẫn giữ lại tri thức đã học trước đó (`adaptively learn from new facts while retaining previously acquired knowledge`).
3. **Explainable Link Prediction in NKGs (Section 6.3, tr. 28553 - tiêu đề gốc in lỗi `Expainable`):**
   - Theo survey, **HyperMLN** (Chen et al., 2022) là phương pháp duy nhất hiện tại xử lý tường minh tính diễn giải trong NKG (dùng random field và trích xuất first-order logic rules định nghĩa trước như self-inverse, symmetric, subrelation).
   - Hạn chế: phụ thuộc vào tập luật định nghĩa trước nên không giải thích được các tổ hợp quan hệ phức tạp trong n-ary facts.
   - Hướng mở: mở rộng vượt ra ngoài trích xuất luật sang suy luận diễn giải rộng hơn như **causal attribution** (Jaimini et al., 2024) và **counterfactual analysis** (Zhao et al., 2022).
4. **Các hạn chế thực tiễn được nêu trong mục Limitations (tr. 28554):**
   - Cần đánh giá sâu hơn về hiệu suất tính toán (`computational efficiency`), khả năng mở rộng cho NKG quy mô lớn (`scalability`), độ bền vững trước nhiễu (`robustness to noise`), khả năng tổng quát hóa ngoài phân phối (`out-of-distribution generalization`), và xây dựng benchmark sát thực tế hơn.
