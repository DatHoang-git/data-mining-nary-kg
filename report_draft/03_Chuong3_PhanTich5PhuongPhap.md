# Chương 3. Phân tích và So sánh Cơ chế 5 Phương pháp Trọng tâm

Thay vì tóm tắt rời rạc từng bài báo, chương này phân tích năm mô hình dọc theo ba trục thiết kế đã định vị ở Chương 2. Ở mỗi phương pháp, phân tích tập trung vào lỗ hổng của thế hệ trước, cơ chế xử lý đầu vào cùng hệ phương trình lõi trên chuỗi sự kiện Albert Einstein ($F_1, F_2$), và đánh đổi phát sinh.

## 3.1. Trục 1: Ngữ cảnh Cục bộ so với Toàn đồ thị trên HKG Thế giới đóng

Trong chế độ thế giới đóng trên `HKG`, bộ mã hóa phải giải đồng thời hai bài toán: tiếp nhận số lượng thuộc tính bổ nghĩa $m$ biến thiên mà giữ nguyên bộ ba chính, và cân bằng tương quan nội bộ sự kiện (*Local / intra-fact*) với lân cận đa bước từ các sự kiện khác (*Global / inter-fact*). Ba mô hình **HINGE**, **StarE** và **GRAN** thể hiện ba phương án đánh đổi khác nhau.

### 3.1.1. HINGE (WWW 2020): Bảo toàn bộ ba chính bằng mạng tích chập cục bộ

**Lỗ hổng giải quyết:** Trước năm 2020, hạ cấp sự kiện về bộ ba gây mất ngữ cảnh, còn biểu diễn đa nguyên phẳng (`m-TransH`, `RAE`, `NaLP`) xóa mất bộ ba chính $(h, r, t)$ [2]. Ngoài ra, `HINGE` chỉ ra lỗi lấy mẫu âm của `NaLP` khi làm nhiễu khóa chủ thể $r_h$ nhưng giữ nguyên $r_t$ (tạo mẫu âm phi thực tế) và sửa thành `NaLP-Fix`.

**Kiến trúc ba mô-đun trên $F_1$ ($m = 2$):** `HINGE` không dựng đồ thị mà tách $F_1$ thành một ma trận bộ ba chính và $m$ ma trận bộ năm độc lập (Hình 3.1):
1. *Nhánh bộ ba chính:* Xếp $[\mathbf{h}; \mathbf{r}; \mathbf{t}] \in \mathbb{R}^{3 \times d}$ qua 2D CNN ($n_f$ bộ lọc $3 \times 3$), BatchNorm, ReLU và trải phẳng thành $\boldsymbol{\phi} \in \mathbb{R}^{n_f(d - 2)}$.
2. *Nhánh bộ năm độc lập:* Với từng cặp $(q_i, v_i)$ (`degree: PhD` và `major: Physics`), xếp $[\mathbf{h}; \mathbf{r}; \mathbf{t}; \mathbf{q}_i; \mathbf{v}_i] \in \mathbb{R}^{5 \times d}$ qua 2D CNN ($n_f$ bộ lọc $5 \times 3$), BatchNorm, ReLU và trải phẳng thành $\boldsymbol{\psi}_i \in \mathbb{R}^{n_f(d - 2)}$ (không chạy khi $m = 0$).
3. *Gộp cực tiểu và chấm điểm:* Xếp $[\boldsymbol{\phi}; \boldsymbol{\psi}_1; \dots; \boldsymbol{\psi}_m]$ thành ma trận $(m+1) \times n_f(d-2)$, lấy **cực tiểu theo từng cột** (`element-wise min`) rồi chiếu qua lớp FC ra điểm $\sigma(\omega)$. Phép `min` phản ánh điều kiện hội logic: chỉ cần một cặp bổ nghĩa mâu thuẫn, điểm tổng thể sẽ bị kéo xuống.

![Hình 3.1: Kiến trúc tổng thể ba mô-đun của HINGE (nguồn: Rosso et al., WWW 2020, Hình 2).](../figures/raw/01_HINGE_Rosso2020_WWW_p5.png)
*Hình 3.1: Kiến trúc HINGE gồm nhánh 2D CNN $3 \times 3$ trên bộ ba chính, nhánh $5 \times 3$ lặp qua từng bộ năm và phép gộp `element-wise min` [2, Hình 2].*

Mô hình huấn luyện theo **1-1 scoring** bằng hàm mất mát *Softplus* (làm nhiễu ngẫu nhiên $1$ thực thể hoặc $1$ quan hệ thành $\omega'$), hỗ trợ dự đoán cả `S/O`, quan hệ chính, khóa và giá trị bổ nghĩa:
$$\mathcal{L}_{\text{HINGE}} = \sum_{\omega \in \Omega} \Big( \log\big(1 + e^{-\sigma(\omega)}\big) + \log\big(1 + e^{\sigma(\omega')}\big) \Big) \tag{3.1}$$

**Lỗ hổng để lại:** (i) các cặp `(degree: PhD)` và `(major: Physics)` bị nén độc lập thành $\boldsymbol{\psi}_1, \boldsymbol{\psi}_2$ nên không tương tác trực tiếp trước phép `min`; (ii) chấm cô lập từng sự kiện nên bỏ qua ngữ cảnh từ $F_2$; (iii) chấm điểm 1-1 và lịch học *curriculum learning* tốn kém trên đồ thị lớn [3, 4].

---

### 3.1.2. StarE (EMNLP 2020): Đưa lan truyền thông điệp toàn đồ thị vào HKG

**Lỗ hổng giải quyết:** `StarE` [3] bổ sung ngữ cảnh toàn đồ thị và chấm điểm 1-N thay cho `HINGE`, đồng thời mở rộng `CompGCN` sang cạnh mang tập qualifier biến thiên. Bài báo cũng phát hiện $44{,}5\%$ rò rỉ bộ ba chính trên `JF17K` và xây dựng bộ chuẩn sạch **WD50K** cùng các biến thể $33/66/100$.

**Kiến trúc Encoder - Decoder trên đồ thị:** `StarE` biểu diễn KG thành $\mathcal{G} = (\mathcal{V}, \mathcal{R}, \mathcal{F})$ với cạnh $e_j = (s, r, o, \mathcal{Q}) \in \mathcal{F}$, thêm cạnh đảo $(o, r^{-1}, s, \mathcal{Q})$ và tự vòng $(v, r_{\text{self}}, v)$, lưu bằng hai ma trận COO thưa với bộ nhớ $O(|\mathcal{F}| + |\mathcal{Q}|)$ (Hình 3.2).

![Hình 3.2: Cơ chế lan truyền thông điệp cạnh siêu quan hệ và tổng thể kiến trúc Encoder-Decoder của StarE (nguồn: Galkin et al., EMNLP 2020, Hình 2-3).](../figures/raw/02_StarE_Galkin2020_EMNLP_p4.png)
*Hình 3.2: (Trái) Cơ chế tổng hợp $\mathbf{h}_q$, trộn qua $\gamma$ và lan truyền cập nhật đỉnh trong StarE Encoder; (Phải) Pipeline 1-N với Transformer Decoder [3, Hình 2-3].*

- **StarE Encoder:** Trên mỗi cạnh, hợp thành từng cặp $(q_i, v_i)$ bằng $\phi_q$ (`RotatE`) và cộng tổng thành $\mathbf{h}_q$; trộn vào quan hệ chính $\mathbf{h}_r$ qua $\gamma$ ($\alpha = 0{,}8$ ưu tiên bộ ba chính); rồi cập nhật đỉnh phân biệt hướng cạnh (`in/out/self`) và cập nhật quan hệ qua $L = 2$ tầng:
  $$\mathbf{h}_q = \mathbf{W}_q \sum_{(q_i, v_i) \in \mathcal{Q}_{vu}} \phi_q(\mathbf{h}_{q_i}, \mathbf{h}_{v_i}), \qquad \gamma(\mathbf{h}_r, \mathbf{h}_q) = \alpha \odot \mathbf{h}_r + (1 - \alpha) \odot \mathbf{h}_q \tag{3.2-3.3}$$
  $$\mathbf{h}_v^{l+1} = f\!\left(\sum_{(u, r) \in \mathcal{N}(v)} \mathbf{W}_{\lambda(r)}^l\, \phi_r\Big(\mathbf{h}_u^l,\ \gamma(\mathbf{h}_r^l, \mathbf{h}_q^l)_{vu}\Big)\right), \qquad \mathbf{h}_r^{l+1} = \mathbf{W}_{\text{rel}}^l \mathbf{h}_r^l \tag{3.4}$$
  Nhờ đó, vector cập nhật $\bar{\mathbf{h}}_{\text{Einstein}}$ (thuộc $(\bar{\mathbf{V}}, \bar{\mathbf{R}})$) khi giải mã $F_1$ đã tích hợp ngữ cảnh từ $F_2$.
- **Transformer Decoder (1-N scoring):** Tuyến tính hóa truy vấn thành chuỗi phẳng `[Einstein, educated_at, degree, PhD, major, Physics, PAD, ...]` qua $2$ tầng Transformer, Mean Pooling, lớp FC thành vector truy vấn $\mathbf{q}$, rồi tính $\text{sigmoid}(\mathbf{q} \cdot \bar{\mathbf{V}})$ tối ưu bằng BCE + label smoothing $0{,}1$ (`StarE + Trf` ổn định hơn `ConvE`, `ConvKB`, `MskTrf` [3, Bảng 6]).

**Đánh đổi phát sinh:** (i) GNN toàn đồ thị rất nặng (~2 ngày V100 trên `WD50K`, ~4 ngày trên `WikiPeople` [3, Phụ lục C]); (ii) nén toàn bộ $\mathcal{Q}$ vào một vector $\mathbf{h}_q$ gây bão hòa sau $2$ qualifiers [3, Hình 4]; (iii) bộ giải mã chuỗi phẳng làm mờ liên kết cặp `(q_i, v_i)` và chỉ dự đoán `S/O`.

---

### 3.1.3. GRAN (ACL-IJCNLP Findings 2021): Đồ thị sự kiện 4 loại cạnh và Edge-biased Attention

**Lỗ hổng giải quyết:** `GRAN` [4] đảo ngược đánh đổi của `StarE`: cắt bỏ hoàn toàn GNN toàn đồ thị nặng nề và tập trung xây dựng bộ mã hóa cục bộ sâu giữ nguyên cấu trúc liên kết từng cặp bổ nghĩa.

**Đồ thị sự kiện và Edge-biased Fully-Connected Attention:** `GRAN` chuyển riêng sự kiện $F_1$ ($m = 2$) thành đồ thị không đồng nhất $\mathcal{G}_F = (\mathcal{V}_F, \mathcal{L}_F)$ gồm $2m + 3 = 7$ đỉnh và $2m + 2 = 6$ cạnh vô hướng thuộc **đúng $4$ loại cạnh**: `subject-relation`, `object-relation`, `relation-attribute`, `attribute-value` (Hình 3.3). Qua $L = 12$ tầng chú ý có thiên kiến cạnh $(\mathbf{e}_{ij}^K, \mathbf{e}_{ij}^V) \in \mathbb{R}^{d_z}$ chia sẻ trên mọi tầng/head:
$$\alpha_{ij} = \frac{(\mathbf{W}^Q \mathbf{x}_i)^\top \big(\mathbf{W}^K \mathbf{x}_j + \mathbf{e}_{ij}^K\big)}{\sqrt{d_z}}, \qquad \mathbf{z}_i = \sum_{j=1}^{|\mathcal{V}_F|} \frac{\exp(\alpha_{ij})}{\sum_{k=1}^{|\mathcal{V}_F|} \exp(\alpha_{ik})} \big(\mathbf{W}^V \mathbf{x}_j + \mathbf{e}_{ij}^V\big) \tag{3.5-3.6}$$
$$(\mathbf{e}_{ij}^K, \mathbf{e}_{ij}^V) = \begin{cases} (\mathbf{0}, \mathbf{0}), & \text{nếu } (i, j) \notin \mathcal{L}_F \\ (\mathbf{e}_c^K, \mathbf{e}_c^V), & \text{nếu } (i, j) \in \mathcal{L}_F \text{ thuộc loại cạnh } c \in \{1, 2, 3, 4\} \end{cases} \tag{3.7}$$

![Hình 3.3: Cơ chế Edge-biased Fully-Connected Attention và ma trận thiên kiến 4 loại cạnh của GRAN (nguồn: Wang et al., ACL-IJCNLP Findings 2021, Hình 2).](../figures/raw/03_GRAN_Wang2021_ACLFindings_p3.png)
*Hình 3.3: Pipeline $L = 12$ tầng Graph Attention của GRAN và ma trận chú ý với $4$ mẫu họa tiết cho $4$ loại cạnh thực cùng vùng trắng biểu thị chú ý tiêu chuẩn không gắn vector thiên kiến cạnh [4, Hình 2].*

Các cặp không nối trực tiếp như `(PhD, Physics)` nhận bias $(\mathbf{0}, \mathbf{0})$ thay vì mặt nạ $-\infty$, nên vẫn tương tác trực tiếp ở cả $12$ tầng (khắc phục `HINGE`), đồng thời $4$ loại bias giữ chặt liên kết cục bộ (khắc phục chuỗi phẳng của `StarE`). Ba biến thể ablation là **`GRAN-hete`** ($4$ loại cạnh), **`GRAN-homo`** ($1$ cặp bias chung) và **`GRAN-complete`** (vanilla Transformer). Mỗi sự kiện sinh $2m + 3$ mẫu che `[MASK]`, dự đoán mọi đỉnh qua ma trận $\mathbf{W}_2$ chia sẻ với bảng nhúng và Cross-Entropy có label smoothing tách biệt $\epsilon^{(e)}, \epsilon^{(r)}$:
$$\mathbf{p} = \text{Softmax}\big(\mathbf{W}_2^\top (\mathbf{W}_1 \mathbf{h} + \mathbf{b}_1) + \mathbf{b}_2\big), \qquad \mathcal{L}_{\text{GRAN}} = -\sum_{t} y_t \log p_t \tag{3.8}$$

Nhờ bỏ GNN toàn cục, `GRAN` **nhanh hơn `StarE` $9$-$10$ lần** trên `WikiPeople-` ($10$ giờ so với $4$ ngày trên V100) [4, Phụ lục C].

**Tổng kết Trục 1:** `HINGE` giữ bộ ba chính nhưng thiếu tương tác liên-qualifier và toàn cục; `StarE` thêm toàn cục nhưng nặng và bão hòa sau $2$ qualifiers; `GRAN` tối ưu cục bộ và tốc độ nhưng mất ngữ cảnh liên sự kiện (từ $F_2$ sang $F_1$). Cả ba đều bị khóa trong thế giới đóng, mở đường sang Trục 2 và Trục 3.

---

## 3.2. Trục 2: Mở rộng sang Thế giới mở bằng Học Quy nạp (*MetaNIR*, COLING 2025)

**Lỗ hổng giải quyết:** `MetaNIR` [5] giải bài toán dự đoán liên kết quy nạp trên N-ary KG (`ILPN`): xử lý đồng thời **thực thể chưa thấy ($\tilde{\mathcal{E}}$)** và **vai trò chưa thấy ($\tilde{\mathcal{R}}$)** tại mọi vị trí, chỉ dựa vào cấu trúc tập sự kiện hỗ trợ $\mathcal{T}_{sup}$ mà **không cần văn bản mô tả** (vượt giới hạn của `QBLP`). Mô hình dùng biểu diễn cặp vai trò - giá trị có đánh dấu vị trí $t = \big((r_s : e_s), (r_o : e_o), \{(r_i : e_i)\}_{i=1}^{n-2}\big)$. Trên ví dụ Einstein, $F_1$ nằm ở đồ thị cũ đã thấy, còn $F_2$ mang vai trò mới (`winner`, `award`, `place`) và thực thể mới (`Nobel Prize in Physics`, `Switzerland`) liên kết qua cầu `Einstein`.

![Hình 3.4: Kiến trúc tổng thể ba mô-đun học biểu diễn quy nạp của MetaNIR trước khi nối sang bộ chấm điểm GRAN (nguồn: Wei et al., COLING 2025, Hình 2).](../figures/raw/04_MetaNIR_Wei2025_COLING_p4.png)
*Hình 3.4: Luồng xử lý của MetaNIR: Xuất Đồ thị Vai trò ($7$ mẫu $m^z$, $9$ mẫu $m^w$) -> Khởi tạo phân tầng Vai trò sang Thực thể -> GNN phân tầng hai bước [5, Hình 2].*

Bốn thành phần phối hợp trong `MetaNIR` (Hình 3.4):
1. **Học meta theo tập tác vụ (*Episodic Meta-learning*):** Lấy mẫu $10.000$ tác vụ $\mathcal{S}_i$ từ đồ thị huấn luyện, che $30\%$-$80\%$ thực thể/vai trò thành chưa thấy với $\mathcal{T}_{sup}^i \cap \mathcal{T}_{que}^i = \emptyset$, tối ưu kỳ vọng để học quy tắc tổng quát hóa thay vì ghi nhớ định danh:
   $$\mathcal{S}_i = \Big((\hat{\mathcal{E}}^i, \tilde{\mathcal{E}}^i),\ (\hat{\mathcal{R}}^i, \tilde{\mathcal{R}}^i),\ \mathcal{T}_{sup}^i,\ \mathcal{T}_{que}^i\Big), \qquad \max_{\theta}\ \mathbb{E}_{\mathcal{S}_i} \left[ \frac{1}{|\mathcal{T}_{que}^i|} \sum_{t \in \mathcal{T}_{que}^i} \mathcal{M}_\theta\big(t \mid \mathcal{T}_{sup}^i\big) \right] \tag{3.9-3.10}$$
2. **Đồ thị Vai trò $16$ mẫu vị trí phổ quát (*Role Graph*):** Khai thác **16 mẫu vị trí bất biến** giữa các cặp vai trò trong $\mathcal{T}_{sup}^i$: **7 mẫu nội sự kiện ($m^z$, Local)** ($m_{s-o}^z, m_{o-s}^z, m_{s-v}^z, m_{v-s}^z, m_{o-v}^z, m_{v-o}^z, m_{v-v}^z$; không có $s\text{-}s, o\text{-}o$) và **9 mẫu liên sự kiện ($m^w$, Global)** nối hai sự kiện chung thực thể (vd. cạnh $m_{s-s}^w$ từ `person` ở $F_1$ sang `winner` ở $F_2$ qua `Einstein`). Vector nhúng $\mathbf{m}$ của $16$ mẫu này được học chung và chuyển thẳng sang đồ thị mới.
3. **Khởi tạo phân tầng Vai trò -> Thực thể:** Khởi tạo vai trò chưa thấy $r$ bằng trung bình các mẫu vị trí đi vào $r$, sau đó khởi tạo thực thể chưa thấy $e$ bằng trung bình các vai trò $N_r(e)$ mà $e$ tham gia:
   $$\mathbf{r} = \frac{1}{|N_p(r)|} \sum_{m \in N_p(r)} \mathbf{m}, \qquad \mathbf{e} = \frac{1}{|N_r(e)|} \sum_{r \in N_r(e)} \mathbf{r} \tag{3.11-3.12}$$
4. **GNN phân tầng 2 bước và kế thừa bộ chấm điểm `GRAN`:** Ký hiệu $f$ là sự kiện, $E(f)$ là tập cặp $\{r, e\}$ trong $f$, $F(e)$ là tập cặp $\{f, r\}$ chứa $e$, $\sigma$ là kích hoạt phi tuyến và $\phi(\mathbf{a}, \mathbf{b}) = \mathbf{a} - \mathbf{b}$. Qua $2$ tầng GNN [5, Hình 4]:
   $$\mathbf{h}_f^l = \sigma\!\left(\frac{1}{|E(f)|} \sum_{\{r, e\} \in E(f)} \mathbf{W}_h^l\, \phi(\mathbf{r}^l, \mathbf{e}^l)\right) \tag{3.13}$$
   $$\mathbf{e}^{l+1} = \sigma\!\left(\frac{1}{|F(e)|} \sum_{\{f, r\} \in F(e)} \mathbf{W}_e^l\, \phi(\mathbf{h}_f^l, \mathbf{r}^l) + \mathbf{W}_{\text{self}}^l \mathbf{e}^l\right), \qquad \mathbf{r}^{l+1} = \sigma\!\big(\mathbf{W}_r^l \mathbf{r}^l\big) \tag{3.14}$$
   Sau đó, `MetaNIR` dùng trực tiếp `GRAN` ($f_{\text{GRAN}}$) sinh vector dự đoán $\hat{\mathbf{X}}_p = f_{\text{GRAN}}(t_{que})$ tại vị trí che khuyết và chấm trên tập ứng viên $\mathbf{C}$ ($51$ ứng viên trong bài gốc):
   $$\mathbf{P} = \text{Softmax}\big(\hat{\mathbf{X}}_p \mathbf{C}^\top\big), \qquad \mathcal{L}_{\text{MetaNIR}} = -\sum_{c=1}^{|\mathbf{C}|} y_c \log P_c \tag{3.15}$$

**Đánh đổi phát sinh:** Nhóm chỉ mới vai trò (`u_rel`) vẫn khó nhất (`0,283` so với `u_ent` `0,633` trên `WD-Ext` [5, Bảng 3]); trộn đồng loạt $m^z$ và $m^w$ không theo mật độ đa nguyên tạo nguy cơ nhiễu cạnh $m^w$; chưa xử lý xóa sự kiện sai lệch và đa lược đồ [5, Mục 8].

---

## 3.3. Trục 3: Biểu diễn Phân tầng Thống nhất Đa lược đồ (*UniHR*, AAAI 2026)

**Lỗ hổng giải quyết:** `UniHR` [6] giải quyết hai giới hạn sau khảo sát EMNLP 2025: chấm dứt phân mảnh kiến trúc giữa `Triple`, `HKG`, `TKG`, `HTKG`, `Nested KG`, đồng thời khôi phục cân bằng `Local + Global` mà tránh nhược điểm của Reification cũ (Hình 3.5).

![Hình 3.5: Tổng quan kiến trúc ba giai đoạn của UniHR gồm biểu diễn HiDR, học cấu trúc hai tầng HiSL và bộ giải mã Transformer (nguồn: Liu et al., AAAI 2026, Hình 3).](../figures/raw/05_UniHR_Liu2026_AAAI_p4.png)
*Hình 3.5: Pipeline ba giai đoạn của UniHR: đồ thị đa dạng -> biểu diễn hai tầng HiDR -> khởi tạo suy động -> học cấu trúc hai tầng HiSL -> bộ giải mã `[M]` [6, Hình 3].*

1. **Biểu diễn phân tầng không mất mát (`HiDR`):** Chuẩn hóa mọi hình thái về $\mathcal{G}^{\text{HiDR}} = (\mathcal{V}^{\text{HiDR}}, \mathcal{R}^{\text{HiDR}}, \mathcal{F}^{\text{HiDR}})$ với $3$ lớp đỉnh ($\mathcal{V}_a$ gồm thực thể và mốc thời gian số $\tau$, $\mathcal{V}_r$ đỉnh quan hệ $e_r$, $\mathcal{V}_f$ đỉnh sự kiện $f$), $3$ quan hệ kết nối cố định $\mathcal{R}_c = \{\text{has\_head\_entity}, \text{has\_tail\_entity}, \text{has\_relation}\}$ (thêm `begin`, `end` cho thời gian) và $3$ lớp cạnh ($\mathcal{F}_a$ nguyên tử, $\mathcal{F}_c$ kết nối bổ nghĩa/thời gian, $\mathcal{F}_n$ lồng nhau). Trên chuỗi Einstein: $F_1$ giữ nguyên `(Einstein, educated_at, Uni. Zurich)` trong $\mathcal{F}_a$ và nối `PhD`, `Physics` vào $f_1$ trong $\mathcal{F}_c$; $F_2$ gắn thêm năm `1921` qua `begin/end`; quan hệ lồng như `(f_1, imply, f_3)` nằm ở $\mathcal{F}_n$. Khác Reification cũ, `HiDR` **giữ nguyên bộ ba gốc trong $\mathcal{F}_a$** và **không cấp bảng nhúng độc lập cho $\mathcal{V}_f, \mathcal{V}_r$**, mà suy động $\mathbf{H}_r = \mathbf{E}_a \mathbf{W}_r$, $\mathbf{h}_f$ qua MLP và mã hóa $\tau$ bằng **Time2Vec** [16]:
   $$\mathbf{h}_f = f_m\big([\mathbf{h}_h;\ \mathbf{h}_r;\ \mathbf{h}_t]\big), \qquad \mathbf{h}_\tau = \omega_p \sin\big(f_p(\tau)\big) + f_{np}(\tau) \tag{3.16}$$
2. **Học cấu trúc hai tầng (`HiSL`):**
   - *Intra-fact MP (Local):* Trên đồ thị con $1$ bước $\mathcal{G}_k$ quanh $f_k$ (các đỉnh thành phần kết nối qua $f_k$ tạo lân cận $\mathcal{N}_i$), áp dụng chú ý đồ thị động dạng `GATv2` ($\sigma = \text{LeakyReLU}$):
     $$\alpha_{i,j}^l = \frac{\exp\!\Big(\mathbf{W}^l \sigma\big(\mathbf{W}_{\text{in}}^l \mathbf{h}_i^l + \mathbf{W}_{\text{out}}^l \mathbf{h}_j^l\big)\Big)}{\sum_{j' \in \mathcal{N}_i} \exp\!\Big(\mathbf{W}^l \sigma\big(\mathbf{W}_{\text{in}}^l \mathbf{h}_i^l + \mathbf{W}_{\text{out}}^l \mathbf{h}_{j'}^l\big)\Big)}, \qquad \mathbf{h}_i^l \leftarrow \mathbf{h}_i^l + \sum_{j \in \mathcal{N}_i} \alpha_{i,j}^l \mathbf{W}_{\text{out}}^l \mathbf{h}_j^l \tag{3.17}$$
   - *Inter-fact MP (Global):* Lan truyền trên toàn $\mathcal{G}^{\text{HiDR}}$ bằng **tương quan vòng (*circular-correlation*)** qua biến đổi Fourier nhanh $\mathbf{F}$, phân biệt cả hướng $\mathbf{W}_{\lambda(r)}^l$ và $3$ loại cạnh qua trọng số vô hướng $\omega_{\tau(r)}^l$:
     $$\phi(\mathbf{h}_j, \mathbf{e}_r) = \mathbf{h}_j \star \mathbf{e}_r = \mathbf{F}^{-1}\!\Big((\mathbf{F}\mathbf{h}_j) \odot \overline{(\mathbf{F}\mathbf{e}_r)}\Big) \tag{3.18}$$
     $$\mathbf{h}_i^{l+1} = \sum_{(r, j) \in \mathcal{N}(i)} \sigma\!\Big(\omega_{\tau(r)}^l \mathbf{W}_{\lambda(r)}^l \phi(\mathbf{h}_j^l, \mathbf{e}_r^l) + \mathbf{W}_{\text{self}}^l \mathbf{h}_i^l\Big), \qquad \mathbf{e}_r^{l+1} = \mathbf{W}_{\text{rel}}^l \mathbf{e}_r^l \tag{3.19}$$
     *(Lưu ý: Eq. 3.19 giữ nguyên dạng [6, Eq. 5]; trong triển khai thực nghiệm chuẩn CompGCN ở Phụ lục A, số hạng $\mathbf{W}_{\text{self}}^l \mathbf{h}_i^l$ được cộng ngoài dấu tổng để tránh lặp theo bậc đỉnh.)*
   - *Đối chiếu ba toán tử hợp thành GNN:* `StarE` dùng phép xoay `RotatE` nắm tính đối xứng/bất đối xứng; `MetaNIR` dùng phép trừ $\mathbf{a} - \mathbf{b}$ giảm quá khớp qua $10.000$ tác vụ; `UniHR` dùng tương quan vòng nén tương tác toàn cặp ở chi phí $O(d \log d)$ kèm trọng số $\omega_{\tau(r)}^l$ cân bằng ba lớp cạnh.
3. **Bộ giải mã linh hoạt:** Mặc định dùng Masked Transformer $2$ tầng tại `[M]` chấm điểm 1-N (Eq. 3.20), hoặc đổi sang `ConvE` ($s_h / s_f$) trên tập `Nested KG` nhỏ dễ quá khớp:
   $$\mathbf{P} = \text{Softmax}\big(f(\mathbf{h}_{\text{pre}})[\mathbf{E}; \mathbf{H}]^\top\big), \qquad \mathcal{L}_{\text{UniHR}} = -\sum_{t} y_t \log P_t \tag{3.20}$$

**Đánh đổi phát sinh:** Rất gọn ($10{,}55$M tham số trên `WD50K`, ít hơn gần $4\times$ `HAHE` [12] và `HyperSAT` [18] [6, Hình 6]), nhưng vẫn thuộc thế giới đóng, bộ giải mã nông $2$ tầng nhạy với nhiễu sai qualifier hơn `GRAN` $12$ tầng, và tác vụ Triple Prediction trên tập `Nested KG` nhỏ đòi hỏi cố định nhúng và đặt $\omega_{\text{nested}} = 0$ [6, tr. 6 & Phụ lục A].

---

## 3.4. Đối chiếu Tổng hợp Các Mô-đun của 5 Phương pháp

*Bảng 3.1: Đối chiếu kiến trúc năm phương pháp trọng tâm trên bảy tiêu chí kỹ thuật cốt lõi.*

| Tiêu chí | HINGE (2020) | StarE (2020) | GRAN (2021) | MetaNIR (2025) | UniHR (2026) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Đầu vào cho $F_1$** | 1 ma trận $3 \times d$ + 2 ma trận $5 \times d$ | Cạnh siêu quan hệ + đảo + tự vòng (2 COO) | Đồ thị sự kiện $7$ đỉnh, $6$ cạnh ($4$ loại) | Episode + Đồ thị Vai trò $16$ mẫu | Đồ thị 2 tầng HiDR ($3$ lớp đỉnh/cạnh) |
| **Mô-đun Local** | 2D CNN ($3\times 3$, $5\times 3$) + `min` | Tổng hợp $\mathbf{h}_q$ + chuỗi phẳng 2L Trf | 12L Edge-biased Attention | Kế thừa bộ chấm điểm `GRAN` | Intra-fact GATv2 + 2L Masked Trf |
| **Mô-đun Global** | Không | 2L CompGCN phân biệt hướng | Không | Hierarchical GNN 2 bước trên $\mathcal{T}_{sup}$ | Inter-fact Circular-corr GNN (hướng + 3 loại) |
| **Decoder & Scoring** | FC + Softplus (**1-1**) | Mean Pool + FC + BCE (**1-N**) | `[MASK]` + Softmax (**1-N**) | `GRAN` + Softmax (**50-Cand** gốc) | `[M]` + MLP + Softmax / ConvE (**1-N**) |
| **Phạm vi dự đoán** | S/O, Rel, Key, Value | **Chỉ S/O** | S/O, All-Ent, Primary/All-Rel | Toàn bộ Entity & Role (seen/unseen) | S/O, All-Ent, Rel, Triple Pred |
| **Thế giới** | Transductive | Transductive | Transductive | **Inductive (Entity + Role mới)** | Transductive |
| **Loại KG** | HKG | HKG | HKG | N-ary KG tĩnh | **Triple, HKG, TKG, HTKG, Nested, Hybrid** |

*Bảng 3.2: Ánh xạ chức năng mô-đun và giả thuyết đánh đổi cần kiểm chứng ở Chương 4.*

| Mô-đun tiêu biểu | Vấn đề cụ thể giải quyết | Giả thuyết đánh đổi kiểm chứng ở Chương 4 |
| :--- | :--- | :--- |
| **CNN song song + `min` (`HINGE`)** | Giữ bộ ba chính với $m$ tùy ý. | Thiếu tương tác liên-qualifier & toàn cục -> sớm chạm ngưỡng trần. |
| **CompGCN trộn $\gamma$ (`StarE`)** | Truyền ngữ cảnh liên sự kiện, bộ nhớ COO tuyến tính. | Nén $\mathcal{Q}$ vào 1 vector gây bão hòa sau $2$ qualifiers; train nặng. |
| **Edge-biased Attention (`GRAN`)** | Tương tác toàn cặp mọi qualifier, dự đoán mọi đỉnh, bỏ GNN nặng. | Khi khuyết/thưa qualifier thiếu tầng toàn cục bù đắp (`Drop`). |
| **Đồ thị Vai trò 16 mẫu (`MetaNIR`)** | Quy nạp thực thể và vai trò mới không cần văn bản. | Trộn $m^z$ và $m^w$ đồng loạt dễ gây nhiễu $m^w$ trên đồ thị ít đa nguyên. |
| **HiDR + HiSL 2 tầng (`UniHR`)** | Thống nhất $5$ loại KG + `Hybrid` gọn nhẹ, cân bằng Local-Global. | Bộ giải mã $2$ tầng nhạy với nhiễu `Swap`; áp sang quy nạp dễ giảm Role MRR. |
