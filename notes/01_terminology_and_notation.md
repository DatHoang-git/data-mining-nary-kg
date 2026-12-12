# Hệ thống Thuật ngữ, Ký hiệu Toán học và Ví dụ Xuyên suốt (Terminology, Notation & Unified Running Example)

Tài liệu này chuẩn hóa toàn bộ thuật ngữ tiếng Việt - tiếng Anh, giải quyết xung đột ký hiệu giữa 6 bài báo gốc (1 bài Survey + 5 bài kỹ thuật trọng tâm), và xây dựng một **ví dụ xuyên suốt thống nhất (Albert Einstein Running Example)** được truy vết qua cả 3 dạng hình thức hóa và cấu trúc đầu vào chính xác của cả 5 mô hình.

Nguồn xác minh: [00a_survey_verified.md](/mnt/lamviec/PROJECTS/Data%20Mining/notes/00a_survey_verified.md), [00b_transductive_verified.md](/mnt/lamviec/PROJECTS/Data%20Mining/notes/00b_transductive_verified.md), [00c_sota_verified.md](/mnt/lamviec/PROJECTS/Data%20Mining/notes/00c_sota_verified.md).

---

## 1. Giải quyết Xung đột Thuật ngữ `NKG` và Hệ thống Từ điển Chuẩn

### 1.1. Cảnh báo xung đột ký hiệu `NKG` giữa các bài báo gốc

Trong tài liệu nghiên cứu gốc, viết tắt **`NKG`** mang hai nghĩa hoàn toàn khác nhau giữa hai nhóm tác giả:
- **Wei et al. (EMNLP 2025 Survey) & Wei et al. (COLING 2025, MetaNIR):** dùng `NKG` để chỉ **N-ary Knowledge Graph** (Đồ thị tri thức đa nguyên, nơi mỗi sự kiện có thể chứa nhiều hơn 2 thực thể).
- **Liu et al. (AAAI 2026, UniHR):** dùng `NKG` để chỉ **Nested Factual Knowledge Graph** (Đồ thị tri thức sự kiện lồng nhau hai tầng, nơi các quan hệ bậc cao kết nối trực tiếp hai sự kiện nguyên tử với nhau), trong khi gọi đồ thị tri thức siêu quan hệ (hyper-relational) là **`HKG`**.

**Quy ước bắt buộc xuyên suốt báo cáo và slide (xóa bỏ hoàn toàn tính mơ hồ của `NKG`):**
Không bao giờ dùng viết tắt trần `NKG` đứng một mình. Luôn phân biệt tường minh 5 loại đồ thị tri thức như bảng sau:

| Ký hiệu chuẩn dùng trong báo cáo | Tên tiếng Anh đầy đủ | Thuật ngữ tiếng Việt chuẩn | Dạng sự kiện điển hình | Bài báo liên quan |
| :--- | :--- | :--- | :--- | :--- |
| **Triple KG** (hoặc **Binary KG**) | Triple-based / Binary Knowledge Graph | Đồ thị tri thức nhị phân (dạng bộ ba) | $(h, r, t)$ | Tất cả 6 bài (làm nền tảng đối chiếu) |
| **N-ary KG** | N-ary Knowledge Graph | Đồ thị tri thức đa nguyên (bậc $n$) | Sự kiện chứa $n \ge 2$ thực thể (bao trùm Hyperedge, Role-Value và HKG) | Survey (2025), GRAN (2021), MetaNIR (2025) |
| **HKG** | Hyper-Relational Knowledge Graph | Đồ thị tri thức siêu quan hệ | $((s, r, o), \mathcal{Q})$ với tập qualifier $\mathcal{Q}$ bổ nghĩa cho bộ ba chính | HINGE (2020), StarE (2020), GRAN (2021), UniHR (2026) |
| **TKG** | Temporal Knowledge Graph | Đồ thị tri thức theo thời gian | $(h, r, t, [\tau_b, \tau_e])$ gắn mốc/khoảng thời gian | Survey (§3.4.1), UniHR (2026) |
| **Nested KG** | Nested Factual Knowledge Graph | Đồ thị tri thức sự kiện lồng nhau | Atomic facts $\mathcal{F} = \{(h, r, t)\}$ và nested facts $\hat{\mathcal{F}} = \{(F_i, \hat{r}, F_j)\}$ | UniHR (2026) |
| **HTKG** | Hyper-Relational Temporal KG | Đồ thị tri thức siêu quan hệ có thời gian | Kết hợp đồng thời qualifiers của HKG và timestamps của TKG (vd. WiKi-hy, YAGO-hy) | Survey (§3.4.1), UniHR (2026) |

### 1.2. Từ điển Thuật ngữ Chuyên ngành Việt - Anh Thống nhất

| Thuật ngữ tiếng Anh | Dịch/Diễn đạt tiếng Việt chuẩn | Ghi chú sử dụng & Tránh dịch ngang |
| :--- | :--- | :--- |
| Link Prediction (LP) | Dự đoán liên kết | Dự đoán thành phần bị khuyết (thực thể, quan hệ hoặc giá trị bổ nghĩa) trong sự kiện. |
| N-ary fact / Higher-arity fact | Sự kiện đa nguyên / Sự kiện bậc cao ($n > 2$) | Không dịch là "sự thật n-ngôi". |
| Arity ($n$) | Bậc của sự kiện (tổng số thực thể tham gia) | Binary fact có $n = 2$; sự kiện có $m$ cặp qualifier có $n = m + 2$. |
| Primary triple / Base triplet / Main triple | Bộ ba chính | Gồm chủ thể, quan hệ chính, tân ngữ: $(s, r, o)$ hay $(h, r, t)$. |
| Qualifier / Auxiliary key-value pair | Cặp thuộc tính bổ nghĩa (hoặc giữ nguyên *qualifier*) | Gắn kèm bộ ba chính để giới hạn ngữ cảnh (thời gian, bằng cấp, chuyên ngành...). |
| Reification (CVT / Virtual entity) | Biểu diễn hóa đỉnh (thêm đỉnh sự kiện ảo) | Ví dụ Compound Value Type (CVT) trong Freebase; HiDR của UniHR là biến thể phân tầng không mất mát. |
| Star-to-Clique (S2C) | Chuyển đổi sao sang đầy đủ (nối mọi cặp thực thể) | Phá vỡ ngữ cảnh thống nhất của sự kiện gốc. |
| Transductive setting | Thiết lập khép kín (thế giới đóng) | Mọi thực thể và quan hệ khi kiểm thử đều đã xuất hiện trong tập huấn luyện. |
| Inductive setting (ILPN) | Thiết lập quy nạp (thế giới mở) | Xuất hiện thực thể chưa thấy (*unseen entities*) và/hoặc vai trò chưa thấy (*unseen roles*) khi kiểm thử. |
| Episodic Meta-learning | Học siêu cấp theo từng tập kịch bản (episodic meta-learning) | Chia tập huấn luyện thành các episode mô phỏng cặp support - query. |
| Message Passing (MP) | Lan truyền thông điệp trên đồ thị | Gồm *intra-fact MP* (trong nội bộ sự kiện) và *inter-fact MP* (giữa các sự kiện trên toàn đồ thị). |
| Edge-biased Attention | Cơ chế chú ý có độ lệch theo loại cạnh | Cơ chế cốt lõi của GRAN mã hóa cấu trúc 4 loại cạnh ngay trong phép tính attention. |
| Filtered Ranking / Strict Context-Aware Filtering | Xếp hạng có lọc / Lọc nghiêm ngặt theo toàn bộ ngữ cảnh | Lọc các ứng viên đúng đã tồn tại; cần phân biệt lọc chỉ theo $(h, r, ?)$ với lọc theo đủ qualifiers/timestamps. |
| 1-1 Scoring vs. 1-N Scoring | Chấm điểm theo cặp (1-1) vs. Chấm điểm toàn tập ứng viên (1-N) | HINGE dùng 1-1 scoring (chậm); StarE, GRAN, UniHR dùng 1-N scoring qua phép nhân ma trận. |

---

## 2. Bảng Chuẩn hóa Ký hiệu Toán học Xuyên suốt 6 Bài báo

### 2.1. Quy ước Ký hiệu Chung và Ánh xạ sang Từng Bài báo

Để người đọc theo dõi mượt mà khi chuyển từ bài báo này sang bài báo khác, báo cáo dùng bộ ký hiệu thống nhất ở cột đầu tiên và chỉ rõ ký hiệu tương đương của từng bài gốc:

| Khái niệm | Ký hiệu thống nhất | Survey (2025) | HINGE (2020) | StarE (2020) | GRAN (2021) | MetaNIR (2025) | UniHR (2026) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bộ ba chính (Primary triple) | $(h, r, t)$ hoặc $(s, r, o)$ | $(h, r, t)$ | $(h, r, t)$ | $(s, r, o)$ | $(s, r, o)$ | $((r_s:e_s), (r_o:e_o))$ | $(h, r, t)$ |
| Chủ thể / Đỉnh đầu | $s$ (hoặc $h$) | $h$ | $h$ | $s$ | $s$ | $e_s$ (vai trò $r_s$) | $h$ |
| Quan hệ chính | $r$ | $r$ | $r$ | $r$ | $r$ | tách thành $(r_s, r_o)$ | $r$ |
| Tân ngữ / Đỉnh cuối | $o$ (hoặc $t$) | $t$ | $t$ | $o$ | $o$ | $e_o$ (vai trò $r_o$) | $t$ |
| Tập cặp bổ nghĩa (Qualifiers) | $\mathcal{Q} = \{(q_i, v_i)\}_{i=1}^{m}$ | $\{r_i : v_i\}_{i=1}^{n-2}$ | $\{(k_i, v_i)\}_{i=1}^{n}$ | $Q = \{(qr_i, qv_i)\}$ | $\{(a_i : v_i)\}_{i=1}^{m}$ | $\{(r_i : e_i)\}_{i=1}^{n-2}$ | $\{(k_i : v_i)\}_{i=1}^{m}$ |
| Số cặp bổ nghĩa & Bậc sự kiện | $m = |\mathcal{Q}|$, bậc $n = m + 2$ | $n$ (arity) | $n$ (số cặp $(k, v)$)* | $\|Q\|$ | $m$ cặp, $n = m + 2$ | $n$ thực thể ($n-2$ phụ) | $m$ cặp, arity $n = m + 2$ |
| Token che khuyết (Mask) | $\texttt{[MASK]}$ | `?` | làm nhiễu vị trí cần dự đoán | `[MASK]` (ở MskTrf) | `[MASK]` / `?` | che 1 phần tử qua GRAN | `[M]` |
| Vector nhúng thực thể / quan hệ | $\mathbf{h}_e, \mathbf{h}_r \in \mathbb{R}^d$ | $d$ | $\mathbf{h}, \mathbf{r}, \mathbf{t} \in \mathbb{R}^K$ | $\mathbf{h}_v, \mathbf{h}_r \in \mathbb{R}^d$ | $\mathbf{x}_i \in \mathbb{R}^d$ | $\mathbf{e}^l, \mathbf{r}^l$ | $\mathbf{h}_i^l, \mathbf{e}_r^l \in \mathbb{R}^d$ |

*\*Lưu ý quan trọng tránh nhầm lẫn:* Trong **HINGE**, ký hiệu $n$ chỉ **số lượng cặp key-value** $(k_i, v_i)$ đi kèm bộ ba chính (nên triple fact có $n = 0$); trong **Survey**, **GRAN** và **MetaNIR**, ký hiệu $n$ chỉ **arity** (tổng số thực thể trong sự kiện, nên binary fact có $n = 2$). Trong toàn bộ báo cáo, ta cố định dùng **$n$ cho arity** và **$m$ cho số lượng cặp qualifier** ($n = m + 2$).

### 2.2. Ký hiệu Chuyên biệt cho Hai Hướng SOTA (MetaNIR & UniHR)

1. **Thiết lập Quy nạp theo Episode (MetaNIR - COLING 2025):**
   - Episode (tác vụ) thứ $i$:
     $$\mathcal{S}_i = \big(\mathcal{E}^i = (\hat{\mathcal{E}}^i, \tilde{\mathcal{E}}^i),\ \mathcal{R}^i = (\hat{\mathcal{R}}^i, \tilde{\mathcal{R}}^i),\ \mathcal{T}_{sup}^i,\ \mathcal{T}_{que}^i\big)$$
     trong đó $\hat{\mathcal{E}}^i, \hat{\mathcal{R}}^i$ là các thực thể và vai trò đã thấy (*seen*); $\tilde{\mathcal{E}}^i, \tilde{\mathcal{R}}^i$ là các thực thể và vai trò chưa thấy (*unseen*); $\mathcal{T}_{sup}^i$ là tập sự kiện hỗ trợ (*support facts*); $\mathcal{T}_{que}^i$ là tập sự kiện truy vấn (*query facts*), với $\mathcal{T}_{sup}^i \cap \mathcal{T}_{que}^i = \emptyset$.
   - Tập 16 mẫu vị trí tương đối (*position patterns*) trên **Role Graph**: $M = \{m_k^j\}$, gồm:
     - $j = z$ (cùng một sự kiện): **7 mẫu** ($m_{s-o}^z, m_{o-s}^z, m_{s-v}^z, m_{v-s}^z, m_{o-v}^z, m_{v-o}^z, m_{v-v}^z$).
     - $j = w$ (giữa hai sự kiện khác nhau có chung thực thể): **9 mẫu** ($m_{s-o}^w, m_{o-s}^w, m_{s-s}^w, m_{o-o}^w, m_{v-v}^w, m_{s-v}^w, m_{o-v}^w, m_{v-s}^w, m_{v-o}^w$).
2. **Biểu diễn Dữ liệu Phân tầng HiDR (UniHR - AAAI 2026):**
   - Đồ thị chuẩn hóa không mất mát: $\mathcal{G}^{\text{HiDR}} = \{\mathcal{V}^{\text{HiDR}}, \mathcal{R}^{\text{HiDR}}, \mathcal{F}^{\text{HiDR}}\}$.
   - **3 lớp đỉnh:** $\mathcal{V}^{\text{HiDR}} = \mathcal{V}_a \cup \mathcal{V}_r \cup \mathcal{V}_f$:
     - $\mathcal{V}_a$: đỉnh nguyên tử (*atomic nodes*, bao gồm thực thể thường và mốc thời gian dạng số $\tau$).
     - $\mathcal{V}_r$: đỉnh quan hệ tường minh (*explicit relation nodes*, mỗi quan hệ $r$ tạo đỉnh $e_r$).
     - $\mathcal{V}_f$: đỉnh sự kiện trừu tượng (*abstract fact nodes*, mỗi sự kiện tạo một đỉnh $f$).
   - **3 lớp quan hệ:** $\mathcal{R}^{\text{HiDR}} = \mathcal{R}_a \cup \mathcal{R}_n \cup \mathcal{R}_c$, với tập 3 quan hệ kết nối cố định:
     $$\mathcal{R}_c = \{\text{has\_relation},\ \text{has\_head\_entity},\ \text{has\_tail\_entity}\}$$
     (và với TKG bổ sung hai quan hệ thời gian `begin`, `end`).
   - **3 lớp cạnh (sự kiện bộ ba chuẩn hóa):** $\mathcal{F}^{\text{HiDR}} = \mathcal{F}_a \cup \mathcal{F}_c \cup \mathcal{F}_n$:
     - $\mathcal{F}_a$ (*atomic facts*): giữ nguyên vẹn bộ ba chính $(h, r, t)$.
     - $\mathcal{F}_c$ (*connected facts*): nối đỉnh sự kiện $f$ với các thành phần cấu thành nó và các cặp qualifier/timestamp.
     - $\mathcal{F}_n$ (*nested facts*): nối trực tiếp hai đỉnh sự kiện $(f_1, \hat{r}, f_2)$ trong Nested KG.
3. **Độ đo Đánh giá Chuẩn (Survey §4.2, Appendix F.2 & UniHR):**
   - **MRR (Mean Reciprocal Rank):** $\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q} \in [0, 1]$ (càng cao càng tốt).
   - **Hits@K:** $\text{Hits@K} = \frac{|\{q \in Q : \text{rank}_q \le K\}|}{|Q|} \in [0, 1]$ (hoặc `%`), thường dùng $K \in \{1, 3, 5, 10\}$ (càng cao càng tốt).
   - **MR (Mean Rank):** chỉ được báo cáo thêm trong UniHR (Nested KG Triple Prediction và `wikimix`), càng thấp càng tốt.

---

## 3. Ví dụ Xuyên suốt Thống nhất: Chuỗi Sự kiện về Albert Einstein

Để không làm người nghe bị phân tán bởi 6 ví dụ khác nhau ở 6 bài báo gốc (Biden/Einstein ở Survey, Marie Curie ở HINGE & GRAN, Einstein ở StarE, Christopher Nolan/Matt Damon ở MetaNIR, Oppenheimer ở UniHR), toàn bộ bài trình bày và báo cáo dùng **một chuỗi sự kiện thống nhất về Albert Einstein**, bắt nguồn trực tiếp từ các sự kiện đã xác minh trong **Survey (EMNLP 2025, §2.2 & Fig. 2)** và **StarE (EMNLP 2020, Fig. 1)**.

### 3.1. Bộ sự kiện lõi đã xác minh

- **Sự kiện cốt lõi $F_1$ (4-ary, nguồn Survey §2.2 & StarE Fig. 1):**
  > *"Albert Einstein theo học tại Đại học Zurich (University of Zurich) với chuyên ngành Vật lý (Physics) và nhận bằng Tiến sĩ (PhD)."*
  - Thực thể tham gia ($n = 4$): `Einstein`, `Uni. Zurich`, `PhD`, `Physics`.
  - *(Đối chiếu nhãn gốc: Survey §2.2.3 dùng `educated` / Fig. 2 dùng `educated_in`; StarE Fig. 1 dùng Wikidata IDs `Albert Einstein [Q937]`, `educated at [P69]`, `University of Zurich [Q206702]`, `Academic degree [P512]: Doctorate [Q849697]`, `Academic major [P812]: Physics [Q413]`.)*
- **Sự kiện đối chiếu $F_1'$ (4-ary, nguồn StarE Fig. 1 - minh họa nhập nhằng của Triple KG):**
  > *"Albert Einstein theo học tại ETH Zurich với chuyên ngành Toán học (Mathematics) và nhận bằng Cử nhân (Bachelor)."*
  - *Tại sao cần $F_1'$?* Nếu chỉ lưu hai bộ ba nhị phân `(Einstein, educated_at, Uni. Zurich)` và `(Einstein, educated_at, ETH Zurich)`, hệ thống hoàn toàn mất khả năng phân biệt ông lấy bằng Tiến sĩ Vật lý ở trường nào và bằng Cử nhân Toán học ở trường nào.
- **Sự kiện đồng hành $F_2$ (4-ary, nguồn Survey §2.2 & Fig. 2 - minh họa đa sự kiện, thời gian và quy nạp):**
  > *"Albert Einstein giành giải Nobel Vật lý (Nobel Prize in Physics) năm 1921 tại Thụy Sĩ (Switzerland)."*
  - Thực thể tham gia ($n = 4$): `Einstein`, `Nobel Prize in Physics`, `1921`, `Switzerland`.

---

### 3.2. Truy vết $F_1$ và $F_2$ qua 3 Dạng Hình thức hóa (Survey §2.2 & Fig. 2)

| Dạng hình thức hóa | Biểu diễn chính xác của $F_1$ | Biểu diễn chính xác của $F_2$ | Nhận xét cấu trúc |
| :--- | :--- | :--- | :--- |
| **1. Hyperedge** $(H, e_1, \dots, e_n)$ | `(educated_with_degree_major, Einstein, Uni. Zurich, PhD, Physics)` | `(awarded_with_time_place, Einstein, Nobel Prize in Physics, 1921, Switzerland)` | Thứ tự và số lượng thực thể bị khóa cứng theo nhãn $H$; thêm một thuộc tính mới (vd. năm tốt nghiệp) buộc phải định nghĩa hyperedge $H'$ mới. |
| **2. Role-Value Pair** $\{r_i : v_i\}_{i=1}^n$ | `{person: Einstein, institution: Uni. Zurich, degree: PhD, major: Physics}` | `{winner: Einstein, award: Nobel Prize in Physics, time: 1921, place: Switzerland}` | Không phụ thuộc thứ tự, số lượng cặp tùy ý; nhưng coi mọi cặp bình đẳng, làm mất cấu trúc chủ thể - tân ngữ cốt lõi. |
| **3. Hyper-Relational** $((h, r, t), \{q_i : v_i\}_{i=1}^{m})$ | `((Einstein, educated_at, Uni. Zurich), {degree: PhD, major: Physics})` | `((Einstein, won, Nobel Prize in Physics), {time: 1921, place: Switzerland})` | Bảo toàn bộ ba chính $(h, r, t)$ làm xương sống và gắn tập qualifier tùy biến; tương thích trực tiếp với KG hiện đại (Wikidata). |

---

### 3.3. Truy vết Đầu vào Chính xác qua 5 Mô hình Trọng tâm

Dưới đây là cách cùng một sự kiện $F_1$ (và mở rộng với $F_2$) được chuyển đổi thành cấu trúc đầu vào chính xác trong từng mô hình. Xét bài toán dự đoán thực thể khuyết: *"Einstein nhận bằng PhD ngành Physics tại đâu?"* (`Uni. Zurich` bị che khuyết).

#### 1. HINGE (WWW 2020) - Tách thành Bộ ba gốc + Các Bộ năm độc lập
- **Cấu trúc đầu vào cho $F_1$ ($m = 2$ cặp key-value):**
  - **Nhánh 1 (Base triplet - 1 ma trận $3 \times K$):**
    $$\mathbf{T} = [\mathbf{h}_{\text{Einstein}};\ \mathbf{h}_{\text{educated\_at}};\ \mathbf{h}_{\text{Uni. Zurich}}] \in \mathbb{R}^{3 \times K}$$
    qua 2D CNN ($n_f$ bộ lọc $3 \times 3$) $\rightarrow$ vector tương quan bộ ba $\boldsymbol{\phi}$.
  - **Nhánh 2 (Các bộ năm quintuples - 2 ma trận $5 \times K$ độc lập):**
    $$\mathbf{H}_1 = [\mathbf{h}_{\text{Einstein}};\ \mathbf{h}_{\text{educated\_at}};\ \mathbf{h}_{\text{Uni. Zurich}};\ \mathbf{h}_{\text{degree}};\ \mathbf{h}_{\text{PhD}}] \in \mathbb{R}^{5 \times K} \xrightarrow{\text{CNN } 5 \times 3} \boldsymbol{\psi}_1$$
    $$\mathbf{H}_2 = [\mathbf{h}_{\text{Einstein}};\ \mathbf{h}_{\text{educated\_at}};\ \mathbf{h}_{\text{Uni. Zurich}};\ \mathbf{h}_{\text{major}};\ \mathbf{h}_{\text{Physics}}] \in \mathbb{R}^{5 \times K} \xrightarrow{\text{CNN } 5 \times 3} \boldsymbol{\psi}_2$$
  - **Nhánh 3 (Gộp đặc trưng):** Xếp chồng $[\boldsymbol{\phi}; \boldsymbol{\psi}_1; \boldsymbol{\psi}_2] \in \mathbb{R}^{3 \times n_f(K-2)}$, lấy cực tiểu theo từng cột (`element-wise min`) rồi chiếu FC ra điểm $\sigma(\omega)$.
- **Điểm cốt lõi cần chỉ ra:** Cặp `(degree, PhD)` và `(major, Physics)` **không bao giờ tương tác trực tiếp với nhau** trước phép lấy `min`, và HINGE không lan truyền thông tin từ $F_2$ sang $F_1$ trên đồ thị.

#### 2. StarE (EMNLP 2020) - Cạnh Siêu quan hệ kèm Nghịch đảo, Self-loop & Qualifier Pool
- **Cấu trúc đầu vào đồ thị cho $F_1$:**
  - Cạnh thuận: `e_1 = (Einstein, educated_at, Uni. Zurich, Q_1)` với `Q_1 = {(degree, PhD), (major, Physics)}`.
  - Cạnh nghịch đảo (giữ nguyên `Q_1`): `e_1^{-1} = (Uni. Zurich, educated_at^{-1}, Einstein, Q_1)`.
  - Các cạnh tự vòng (*self-loop*): `(Einstein, r_self, Einstein)`, `(Uni. Zurich, r_self, Uni. Zurich)`, ...
  - Lưu trữ bằng 2 ma trận COO thưa nối qua chỉ số sự kiện $k = 1$: bảng chính `(Einstein, Uni. Zurich, educated_at, index=1)` và bảng qualifier `(index=1, degree, PhD)`, `(index=1, major, Physics)`.
- **Cơ chế mã hóa & giải mã:**
  - **StarE Encoder:** Gộp toàn bộ `Q_1` thành một vector duy nhất $\mathbf{h}_{q_1} = \mathbf{W}_q \big(\phi_q(\mathbf{h}_{\text{degree}}, \mathbf{h}_{\text{PhD}}) + \phi_q(\mathbf{h}_{\text{major}}, \mathbf{h}_{\text{Physics}})\big)$, trộn vào quan hệ chính $\gamma(\mathbf{h}_{\text{educated\_at}}, \mathbf{h}_{q_1}) = \alpha \mathbf{h}_{\text{educated\_at}} + (1 - \alpha)\mathbf{h}_{q_1}$, rồi lan truyền thông điệp trên toàn KG (đồng thời tổng hợp ngữ cảnh từ $F_2$ qua nút chung `Einstein`).
  - **Transformer Decoder:** Truy vấn dự đoán `Uni. Zurich` được tuyến tính hóa thành chuỗi phẳng:
    `[Einstein, educated_at, degree, PhD, major, Physics, PAD, ...]`
    qua Transformer 2 tầng -> Mean Pooling -> FC -> nhân vô hướng với $\bar{\mathbf{V}}$ để chấm điểm toàn bộ thực thể (1-N scoring).
- **Điểm cốt lõi cần chỉ ra:** Đã có ngữ cảnh toàn đồ thị, nhưng GNN encoder rất nặng và bộ giải mã tuyến tính hóa chuỗi làm mất cấu trúc cục bộ rõ ràng giữa từng `key` với `value` tương ứng.

#### 3. GRAN (ACL-IJCNLP Findings 2021) - Đồ thị Sự kiện Không đồng nhất 4 Loại cạnh
- **Cấu trúc đầu vào cho riêng $F_1$ ($m = 2 \Rightarrow 2m + 3 = 7$ đỉnh, $2m + 2 = 6$ cạnh vô hướng):**
  - **Tập đỉnh $\mathcal{V}$ (2 loại đỉnh):**
    - Đỉnh quan hệ/thuộc tính: `r = educated_at`, `a_1 = degree`, `a_2 = major`.
    - Đỉnh thực thể/giá trị: `s = Einstein`, `o = [MASK]` (che `Uni. Zurich`), `v_1 = PhD`, `v_2 = Physics`.
  - **Tập cạnh $\mathcal{L}$ (đúng 4 loại cạnh có độ lệch chú ý $(\mathbf{e}_c^K, \mathbf{e}_c^V)$ riêng):**
    1. `subject-relation` ($c=1$): `(Einstein, educated_at)`
    2. `object-relation` ($c=2$): `([MASK], educated_at)`
    3. `relation-attribute` ($c=3$): `(educated_at, degree)` và `(educated_at, major)`
    4. `attribute-value` ($c=4$): `(degree, PhD)` và `(major, Physics)`
    *(Mọi cặp đỉnh không nối trực tiếp, vd. `(PhD, Physics)`, nhận bias `(0, 0)` nhưng vẫn tham gia fully-connected attention nên tương tác trực tiếp được với nhau.)*
- **Cơ chế suy luận:** Đưa ma trận $7 \times 7$ edge-biased attention qua $L = 12$ tầng, lấy duy nhất trạng thái ẩn $\mathbf{h}$ của `[MASK]` để dự đoán qua Softmax (hỗ trợ che và dự đoán **bất kỳ** đỉnh nào trong 7 đỉnh: `s`, `o`, `r`, `a_i` hoặc `v_i`).
- **Điểm cốt lõi cần chỉ ra:** Bỏ GNN encoder nặng nên nhanh hơn StarE 9-10 lần, bắt trọn tương quan cục bộ giữa mọi cặp qualifier, nhưng chỉ nhìn nội bộ sự kiện $F_1$ và vẫn bị trói vào tập thực thể/quan hệ cố định (*transductive*).

#### 4. MetaNIR (COLING 2025) - Kịch bản Quy nạp (Support / Query) & Role Graph 16 Mẫu vị trí
*(Ghi chú sư phạm: Kịch bản chia seen/unseen dưới đây được xây dựng trên chính cặp sự kiện Einstein đã xác minh từ Survey & StarE theo đúng quy trình định nghĩa ở MetaNIR §4.1-4.2, tương đương về mặt cấu trúc với ví dụ Matt Damon / Sean Penn trong Fig. 1 của MetaNIR.)*
- **Định dạng sự kiện cặp vai trò - thực thể:**
  - $F_1 = \big((\text{person}: \text{Einstein}),\ (\text{institution}: \text{Uni. Zurich}),\ \{(\text{degree}: \text{PhD}),\ (\text{major}: \text{Physics})\}\big)$
  - $F_2 = \big((\text{winner}: \text{Einstein}),\ (\text{award}: \text{Nobel Prize in Physics}),\ \{(\text{time}: \text{1921}),\ (\text{place}: \text{Switzerland})\}\big)$
- **Thiết lập lát cắt quy nạp (Inductive Slice):**
  - *Existing (Training) N-ary KG:* chứa $F_1$ (mọi thực thể/vai trò trong $F_1$ là **seen**).
  - *Emerging (Testing) N-ary KG:* xuất hiện sự kiện hỗ trợ trong $\mathcal{T}_{sup}$ chứa thực thể **unseen** (vd. `Nobel Prize in Physics`, `Switzerland`) và vai trò **unseen** (vd. `winner`, `award`, `place`), liên kết qua thực thể cầu nối `Einstein` (hoặc một sự kiện hỗ trợ khác); truy vấn $\mathcal{T}_{que}$ yêu cầu dự đoán thực thể/vai trò bị che trong $F_2$.
- **Trích xuất Role Graph từ $\mathcal{T}_{sup}$ (Role Graph Export Module):**
  - **Trong cùng sự kiện $F_2$ ($m^z$):** cạnh `(winner -> award)` mang nhãn $m_{s-o}^z$; `(winner -> place)` mang nhãn $m_{s-v}^z$; `(award -> place)` mang nhãn $m_{o-v}^z$; `(time -> place)` mang nhãn $m_{v-v}^z$.
  - **Giữa hai sự kiện $F_1$ và $F_2$ qua thực thể chung `Einstein` ($m^w$):** vì `Einstein` đều ở vị trí subject ở cả $F_1$ (`person`) và $F_2$ (`winner`), cạnh `(person -> winner)` mang nhãn $m_{s-s}^w$.
- **Chuỗi tính toán:** Khởi tạo vector cho unseen role (vd. `winner`) bằng trung bình vector các mẫu vị trí đi vào nó (Eq. 3) $\rightarrow$ khởi tạo unseen entity (vd. `Nobel Prize in Physics`) bằng trung bình các vai trò nó tham gia (Eq. 4) $\rightarrow$ cập nhật bằng GNN phân tầng 2 bước (Fact Generation -> Entity/Role Update, Eq. 5-7) $\rightarrow$ **kế thừa trực tiếp GRAN** làm bộ chấm điểm query fact.

#### 5. UniHR (AAAI 2026) - Đồ thị Phân tầng Không mất mát HiDR (Thống nhất HKG + TKG + Nested KG)
*(Ghi chú sư phạm: Phần HKG và TKG dùng trực tiếp $F_1$ và $F_2$ của Einstein; phần Nested KG minh họa thêm quan hệ `imply` giữa hai sự kiện theo đúng định nghĩa $\mathcal{F}_n$ và ví dụ Oppenheimer trong UniHR Fig. 1 & Fig. 2.)*
- **Chuyển đổi $F_1$ (HKG) sang $\mathcal{G}^{\text{HiDR}}$ (giữ nguyên bộ ba gốc):**
  - **Đỉnh mới tạo:** đỉnh sự kiện trừu tượng $f_1 \in \mathcal{V}_f$ (khởi tạo qua MLP 1 lớp từ $[\mathbf{h}_{\text{Einstein}}; \mathbf{h}_{\text{educated\_at}}; \mathbf{h}_{\text{Uni. Zurich}}]$, không tốn bảng embedding riêng); đỉnh quan hệ tường minh $e_{\text{educated\_at}} \in \mathcal{V}_r$ (suy từ $\mathbf{e}_{\text{educated\_at}} \cdot \mathbf{W}_r$).
  - **3 lớp cạnh của $F_1$:**
    - $\mathcal{F}_a$ (*atomic*): giữ nguyên `(Einstein, educated_at, Uni. Zurich)`.
    - $\mathcal{F}_c$ (*connected*): `(f_1, has_head_entity, Einstein)`, `(f_1, has_relation, e_{educated_at})`, `(f_1, has_tail_entity, Uni. Zurich)`, `(f_1, degree, PhD)`, `(f_1, major, Physics)`.
    - $\mathcal{F}_n$ (*nested*): $\emptyset$ (nếu xét đơn lẻ HKG).
- **Mở rộng tự nhiên sang TKG / HTKG trên $F_2$ (không đổi kiến trúc):**
  - Giữ atomic fact `(Einstein, won, Nobel Prize in Physics)` trong $\mathcal{F}_a$; gắn mốc thời gian số `1921` (mã hóa bằng **Time2Vec**) vào $\mathcal{F}_c$ qua `(f_2, begin, 1921)`, `(f_2, end, 1921)` cùng qualifier `(f_2, place, Switzerland)`.
- **Mở rộng tự nhiên sang Nested KG:**
  - Nếu có thêm sự kiện nguyên tử $f_3 = (\text{Einstein}, \text{has\_degree}, \text{PhD})$, quan hệ suy luận giữa hai sự kiện chỉ là một cạnh thuộc lớp $\mathcal{F}_n$: `(f_1, imply, f_3)`.
- **Cơ chế học hai tầng HiSL:**
  - **Intra-fact MP (GAT):** cập nhật trong đồ thị con 1-hop quanh $f_1$ (bắt tương tác cục bộ giữa `Einstein`, `educated_at`, `Uni. Zurich`, `PhD`, `Physics`).
  - **Inter-fact MP (Circular-correlation GNN):** lan truyền trên toàn $\mathcal{G}^{\text{HiDR}}$ phân biệt cả hướng cạnh $\mathbf{W}_{\lambda(r)}$ và 3 loại cạnh $\omega_{\tau(r)}$ (`atomic`, `connected`, `nested`) $\rightarrow$ tuần tự hóa với token `[M]` vào Masked Transformer Decoder (hoặc ConvE Decoder).

---

### 3.4. Bảng Tóm tắt Đối chiếu Đầu vào của 5 Mô hình trên Cùng Sự kiện $F_1$

| Mô hình | Đơn vị biểu diễn đầu vào cho $F_1$ | Tương tác giữa 2 qualifiers (`PhD` <-> `Physics`) | Lan truyền ngữ cảnh từ $F_2$ (toàn đồ thị) | Hỗ trợ Unseen Entity/Role | Hỗ trợ TKG / Nested KG |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HINGE (2020)** | 1 ma trận $3 \times K$ + 2 ma trận $5 \times K$ rời rạc | Không (chỉ gộp `min` ở cuối) | Không | Không | Không |
| **StarE (2020)** | Cạnh siêu quan hệ + cạnh đảo + self-loop (2 bảng COO) | Gián tiếp (cộng tổng vào $\mathbf{h}_q$, chuỗi phẳng ở Decoder) | Có (GNN toàn đồ thị) | Không | Không |
| **GRAN (2021)** | Đồ thị sự kiện 7 đỉnh, 6 cạnh (4 loại edge bias) | Trực tiếp (fully-connected attention $7 \times 7$) | Không (bỏ GNN toàn đồ thị) | Không | Không |
| **MetaNIR (2025)** | Episode $(\mathcal{T}_{sup}, \mathcal{T}_{que})$ + Role Graph 16 mẫu vị trí | Trực tiếp (tái sử dụng GRAN làm scorer) | Có (GNN phân tầng trên support graph) | **Có (cả entity & role)** | Không |
| **UniHR (2026)** | HiDR: 3 lớp đỉnh ($\mathcal{V}_a, \mathcal{V}_r, \mathcal{V}_f$) + 3 lớp cạnh ($\mathcal{F}_a, \mathcal{F}_c, \mathcal{F}_n$) | Trực tiếp (Intra-fact GAT + Masked Transformer) | Có (Inter-fact circular-correlation GNN) | Không (transductive) | **Có (HKG + TKG + Nested KG + HTKG)** |
