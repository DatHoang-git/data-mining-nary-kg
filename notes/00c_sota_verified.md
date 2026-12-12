# Xác minh trực tiếp 2 bài báo SOTA: MetaNIR (COLING 2025) & UniHR (AAAI 2026)

> Tài liệu này được kiểm chứng trực tiếp từ file text, layout PDF (`papers/txt/`, `papers/txt_layout/`) và ảnh PNG render từng trang (`figures/raw/`) trong `/mnt/lamviec/PROJECTS/Data Mining/`. Mọi chỉ số chưa thể đọc trực tiếp từ nguồn gốc đều ghi rõ `NOT VERIFIED`.

---

## 1. MetaNIR (COLING 2025)

- **Nguồn gốc:** Jiyao Wei, Saiping Guan*, Xiaolong Jin*, Jiafeng Guo, Xueqi Cheng (UCAS & ICT-CAS). *Inductive Link Prediction in N-ary Knowledge Graphs*. Proceedings of the 31st International Conference on Computational Linguistics (COLING 2025), tr. 8885-8896.
- **Mã nguồn & dữ liệu:** `https://github.com/JiyaoWei/MetaNIR` (Sec. 6.1, tr. 8890).

### 1.1 Quy ước thuật ngữ (Acronym) & Định nghĩa bài toán

- **Cảnh báo xung đột thuật ngữ (`NKG`):** Trong MetaNIR, **`NKG` = N-ary Knowledge Graph** (khác với UniHR, nơi `NKG` là Nested Factual KG còn hyper-relational/n-ary KG gọi là `HKG`). Các viết tắt khác: `LPN` = Link Prediction in NKGs; `ILPN` = Inductive Link Prediction in NKGs; `ILP` = Inductive Link Prediction in binary KGs.
- **Định nghĩa sự kiện n-ary (Sec. 2, tr. 8886):** Theo Hou et al. (2023), một sự kiện n-ary gồm $n \ge 2$ thực thể được biểu diễn dạng các cặp vai trò - thực thể:
  $$t = \big((r_s : e_s),\ (r_o : e_o),\ \{(r_i : e_i)\}_{i=1}^{n-2}\big)$$
  trong đó $e_s, e_o$ là thực thể chủ ngữ (subject) và tân ngữ (object) với vai trò tương ứng $r_s, r_o$; $e_i$ là các thực thể phụ (other entities) với vai trò $r_i$.
- **Bài toán ILPN (Sec. 2, tr. 8886):** Dự đoán thành phần bị khuyết (thực thể hoặc vai trò) trong các sự kiện truy vấn (query facts) chứa **thực thể chưa thấy (unseen entities) và/hoặc vai trò chưa thấy (unseen roles)** trong quá trình huấn luyện, dựa trên một tập các **sự kiện hỗ trợ (support facts)** trong NKG mới nổi (emerging NKG), **không cần** mô tả văn bản (textual descriptions) và không giới hạn unseen element chỉ ở vị trí subject/object (khắc phục hạn chế của Ali et al., 2021).
- **Running Examples trực tiếp từ PDF:**
  1. **Ví dụ văn bản (Sec. 2, tr. 8886):** Sự kiện 4-ary *"Christopher Nolan won the MTV Movie Award for Memento in 2002"* được biểu diễn thành:
     `((winner : Christopher Nolan), (award : the MTV Movie Award), {(work : Memento), (time : 2002)})`.
     *(Lưu ý: Trong Fig. 5, Appendix A, tr. 8896, năm ở Fact 1 bị in nhầm thành `1902` và bổ sung thêm Fact 2 về đề cử Oscar `Academy Award for Best Director` năm `2024`, Fact 3 `Memento - English`, Fact 4 `Sean Baker - Golden Palm Award - 2024`.)*
  2. **Ví dụ minh họa bài toán ILPN (Fig. 1, tr. 8886 / `04_MetaNIR_Wei2025_COLING_p2.png`):**
     - *Existing (Training) NKG:* 3 seen facts: `Appearing` (`actor`: Matt Damon, `movie`: Good Will Hunting), `Award winning` (`nominee`: Matt Damon, `award`: Best Actor, `movie`: Good Will Hunting), `Directing` (`movie`: Good Will Hunting, `dirctor` [lỗi chính tả gốc trong hình]: Gus Van Sant).
     - *Emerging (Testing) NKG - Support Facts:* `Lang` (unseen roles `language` -> unseen entity `English`, `person` -> seen entity `Gus Van Sant`), `Directing` (`dirctor` -> `Gus Van Sant`, `movie` -> unseen entity `Milk`), `Appearing` (`movie` -> `Milk`, `actor` -> unseen entity `Sean Penn`).
     - *Emerging (Testing) NKG - Query Facts:* `Award winning` (`movie`: Milk, `award`: Best Actor, `nominee`: Sean Penn) và `Lang` (`person`: Sean Penn, `language`: English).
     - *(Appendix B, tr. 8895 cũng dùng đúng tập thực thể này để minh họa quy trình random walk tạo tập dữ liệu.)*

### 1.2 Kiến trúc, Công thức, Hàm mất mát & Kế thừa mô-đun GRAN

#### (a) Thiết lập Episodic Meta-learning (Sec. 4.1, tr. 8887 & Appendix C, tr. 8895)
- Từ đồ thị huấn luyện $\mathcal{G}^{tr} = (\mathcal{E}^{tr}, \mathcal{R}^{tr}, \mathcal{F}^{tr})$, lấy mẫu $10{,}000$ task (Sec. 6.1, tr. 8890). Mỗi task mô phỏng bối cảnh inductive bằng cách gán nhãn lại (relabel) một tỷ lệ $30\%\text{-}80\%$ thực thể và vai trò thành unseen:
  $$\mathcal{S}_i = \big(\mathcal{E}^i = (\hat{\mathcal{E}}^i, \tilde{\mathcal{E}}^i),\ \mathcal{R}^i = (\hat{\mathcal{R}}^i, \tilde{\mathcal{R}}^i),\ \mathcal{T}_{sup}^i,\ \mathcal{T}_{que}^i\big) \tag{1}$$
  với $\hat{\mathcal{E}}^i \in \mathcal{E}^{tr}, \tilde{\mathcal{E}}^i \notin \mathcal{E}^{tr}$ và $\hat{\mathcal{R}}^i \in \mathcal{R}^{tr}, \tilde{\mathcal{R}}^i \notin \mathcal{R}^{tr}$.
- Quy trình lấy mẫu task (Appendix C): (1) chọn ngẫu nhiên một mini-batch làm $\mathcal{T}_{que}^i$; (2) lấy tập thực thể và vai trò xuất hiện trong $\mathcal{T}_{que}^i$; (3) lấy mẫu $d \in \{5, 10, 15, 30\}$ support facts cho mỗi thực thể và vai trò từ $\mathcal{G}^{tr}$, đảm bảo $\mathcal{T}_{que}^i \cap \mathcal{T}_{sup}^i = \emptyset$.
- Mục tiêu meta-training (Eq. 2, tr. 8887):
  $$\max_{\theta}\ \mathbb{E}_{\mathcal{S}_i \sim p(\mathcal{S})} \left[ \frac{1}{|\mathcal{T}_{que}^i|} \sum_{t \in \mathcal{T}_{que}^i} \mathcal{M}_\theta\big(t \mid \mathcal{T}_{sup}^i\big) \right] \tag{2}$$

#### (b) Ba mô-đun cốt lõi (Sec. 4.2, tr. 8888-8889)
1. **Role Graph Export Module (Sec. 4.2.1, tr. 8888 & Fig. 2, `p4.png`):**
   - Khai thác các **mẫu vị trí tương đối (position patterns)** phổ quát giữa các cặp vai trò, độc lập với thực thể cụ thể: $M = \{m_k^j\}$, với $j \in \{z, w\}$ ($z$: cùng một sự kiện; $w$: khác sự kiện) và $k \in \{s\text{-}s, s\text{-}o, s\text{-}v, \dots\}$ ($s$: subject, $o$: object, $v$: other entity).
   - Tổng cộng có **16 loại mẫu vị trí** (xác minh trực tiếp trên Fig. 2, `p4.png`):
     - **7 loại trong cùng một sự kiện ($z$):** $m_{s-o}^z, m_{o-s}^z, m_{s-v}^z, m_{v-s}^z, m_{o-v}^z, m_{v-o}^z, m_{v-v}^z$ (không có $s\text{-}s$ và $o\text{-}o$ vì mỗi sự kiện chỉ có 1 subject và 1 object).
     - **9 loại giữa các sự kiện khác nhau ($w$):** $m_{s-o}^w, m_{o-s}^w, m_{s-s}^w, m_{o-o}^w, m_{v-v}^w, m_{s-v}^w, m_{o-v}^w, m_{v-s}^w, m_{v-o}^w$.
   - Xuất ra **Role Graph** từ $\mathcal{T}_{sup}^i$, trong đó mỗi đỉnh là một vai trò và mỗi cạnh có hướng mang nhãn mẫu vị trí tương ứng.
2. **Feature Representation Module (Sec. 4.2.2, tr. 8888-8889):**
   - Khởi tạo đặc trưng cho **unseen role** $r$ bằng trung bình các vector mẫu vị trí đi vào $r$ trong role graph (embedding $\mathbf{m}$ được khởi tạo ngẫu nhiên và cập nhật qua meta-learning):
     $$\mathbf{r} = \frac{1}{|N_p(r)|} \sum_{m \in N_p(r)} \mathbf{m} \tag{3}$$
   - Khởi tạo đặc trưng cho **unseen entity** $e$ bằng trung bình biểu diễn các vai trò $N_r(e)$ mà $e$ tham gia trong $\mathcal{T}_{sup}^i$:
     $$\mathbf{e} = \frac{1}{|N_r(e)|} \sum_{r \in N_r(e)} \mathbf{r} \tag{4}$$
3. **Representation Update Module - Role-Aware Hierarchical GNN (Sec. 4.2.3, tr. 8889):**
   - Cập nhật đồng thời cả phần tử seen và unseen theo 2 bước mỗi tầng $l$:
   - *Bước 1 - Sinh biểu diễn sự kiện (Fact Representation Generation):*
     $$\mathbf{h}^l = \sigma\left(\frac{1}{|E(h)|} \sum_{\{r,e\} \in E(h)} \mathbf{W}_h^l \phi(\mathbf{r}^l, \mathbf{e}^l)\right) \tag{5}$$
     *(Ghi chú: PDF in mẫu số là $|E(t)|$ thay vì $|E(h)|$ - lỗi ký hiệu nhỏ trong bản gốc; $\phi$ là phép trừ (subtraction function) kết hợp $\mathbf{e}^l$ và $\mathbf{r}^l$; $\sigma$ là hàm kích hoạt phi tuyến.)*
   - *Bước 2 - Cập nhật biểu diễn thực thể (Entity Representation Update) và vai trò (Role Update):*
     $$\mathbf{e}^{l+1} = \sigma\left(\frac{1}{|F(e)|} \sum_{\{h,r\} \in F(e)} \mathbf{W}_e^l \phi(\mathbf{h}^l, \mathbf{r}^l) + \mathbf{W}_{self}^l \mathbf{e}^l\right) \tag{6}$$
     $$\mathbf{r}^{l+1} = \sigma\big(\mathbf{W}_r^l \mathbf{r}^l\big) \tag{7}$$

#### (c) Kế thừa mô-đun GRAN làm Fact Scorer & Hàm mất mát (Sec. 4.3, tr. 8889)
- Sau khi tạo biểu diễn thực thể và vai trò từ $\mathcal{T}_{sup}^i$, MetaNIR **tái sử dụng trực tiếp GRAN (Wang et al., 2021)** làm bộ chấm điểm sự kiện (fact scorer $f$).
- Cơ chế: che ngẫu nhiên (mask) một phần tử trong query fact $t_{que} \in \mathcal{T}_{que}^i$, cho qua GRAN để dự đoán vector biểu diễn $\hat{\mathbf{X}}_p$, rồi tính phân phối xác suất trên tập ứng viên $\mathbf{C}$:
  $$\hat{\mathbf{X}}_p = f(t_{que}), \qquad \mathbf{P} = \text{Softmax}\big(\hat{\mathbf{X}}_p \mathbf{C}^T\big) \tag{8-9}$$
  $$L = \sum_{c=1}^{|C|} y_c \log P_c \tag{10}$$
  *(Ghi chú: Eq. 10 trong PDF viết không có dấu trừ; tương ứng log-likelihood cần cực đại hóa theo Eq. 2, hoặc cross-entropy khi đổi dấu.)*

### 1.3 Danh mục Hình ảnh & Giải phẫu trực quan

| Hình | Trang (PDF) | File PNG (`figures/raw/`) | Chú thích gốc & Giải phẫu các khối chính |
| :--- | :---: | :--- | :--- |
| **Figure 1** | tr. 8886 (p.2) | [04_MetaNIR_Wei2025_COLING_p2.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p2.png) | *An example of NKGs in the inductive setting.* Bên trái: Existing (Training) NKG (nét liền). Bên phải: Emerging (Testing) NKG chia 2 khối Support Facts và Query Facts, phân biệt Seen/New Fact (tam giác), Seen/Unseen Entity (vòng tròn), Seen/Unseen Role (mũi tên liền/đứt). |
| **Figure 2** | tr. 8888 (p.4) | [04_MetaNIR_Wei2025_COLING_p4.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p4.png) | *The overview of the proposed MetaNIR model.* Gồm 3 khối trái sang phải: (1) **Role Graph Export Module** liệt kê rõ 7 pattern cùng fact ($m^z$) và 9 pattern khác fact ($m^w$); (2) **Feature Representation Module** gồm nhánh trên (Role Graph -> Role Feature Representation) và nhánh dưới (Original NKG -> Entity Feature Representation, mũi tên nối từ Role Feature xuống Entity Feature); (3) **Representation Update Module** minh họa GNN phân tầng 2 bước: Step (1) fact representation generation (linear + tổng) và Step (2) entity representation update (linear + tổng + self-loop). |
| **Figure 3** | tr. 8891 (p.7) | [04_MetaNIR_Wei2025_COLING_p7.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p7.png) | *Visualization for t-SNE embeddings of MetaNIR and INGRAM.* Hai ô `(a) MNKGE` [tên gọi cũ của MetaNIR] và `(b) INGRAM` trên 3 nhóm thực thể (human, film, city; $\circ$ = seen, $\times$ = unseen). MetaNIR tách cụm rõ ràng và gom unseen về đúng cụm seen tương ứng; INGRAM bị trộn lẫn cụm film và human. |
| **Figure 4** | tr. 8892 (p.8) | [04_MetaNIR_Wei2025_COLING_p8.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p8.png) | *Impact of the dim of element representations and number of GNN layers on WD-Ext.* Biểu đồ trái: dim $\in \{128, 256, 512, 1024\}$ (đạt đỉnh tại **512**). Biểu đồ phải: số tầng GNN $1\text{-}6$ (đạt đỉnh tại **2 tầng**). |
| **Figure 5** | tr. 8896 (p.12) | [04_MetaNIR_Wei2025_COLING_p12.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p12.png) | *Examples of obtaining position patterns from the original NKG.* Chia 2 phần: (a) cùng fact (Fact 1), (b) khác fact (Fact 1-4). Mã màu vai trò: đỏ = subject, xanh lá = object, đen = other entity. *(Lưu ý: phần (a) dùng ký hiệu $m$ thay cho $v$ ở một số nhãn như $m_{m-s}^z$.)* |

### 1.4 Toàn bộ bảng thực nghiệm đã xác minh

#### Giao thức đánh giá (Sec. 6.1, tr. 8891)
- Độ đo: MRR và Hits@$k$ ($k \in \{1, 5, 10\}$), đơn vị Hits@$k$ là `%`.
- **Lưu ý quan trọng về protocol:** Mỗi query fact được xếp hạng trong **50 ứng viên âm lấy mẫu ngẫu nhiên (50 randomly sampled negative candidates)**, lấy trung bình qua 5 lần chạy (theo Chen et al., 2022; Liu et al., 2021). Không phải full-ranking như các benchmark transductive kinh điển.
- Adaptation của baselines: các mô hình LPN (NeuInfer, HINGE, StarE, GRAN, HAHE, ShrinkE, HyConvE) được gắn thêm Feature Representation Module của MetaNIR để khởi tạo unseen elements; các mô hình ILP (MaKEr, INGRAM) chuyển n-ary facts thành nhiều binary facts thông qua virtual entities.

#### Bảng 1: Thống kê 3 bộ dữ liệu ILPN tự xây dựng (Table 1, tr. 8890)
*(Số trong ngoặc đơn là số lượng unseen entities / unseen roles không xuất hiện trong Training NKG. Tỷ lệ % unseen ở cột ghi chú được tính trực tiếp từ số liệu Table 1.)*

| Dataset (gốc) | $E^{tr}$ | $R^{tr}$ | $F^{tr}$ | $N^{tr}$ | $E^{te}$ (unseen) | $R^{te}$ (unseen) | $F_{sup}^{te}$ | $N_{sup}^{te}$ | $F_{que}^{te}$ | $N_{que}^{te}$ | $E^{va}$ (unseen) | $R^{va}$ (unseen) | $F_{sup}^{va}$ | $N_{sup}^{va}$ | $F_{que}^{va}$ | $N_{que}^{va}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **JF-Ext** (JF17K) | 618 | 92 | 3305 | 54.0% | 1854 (1752) | 359 (296) | 2708 | 29.0% | 1283 | 21.0% | 1791 (1705) | 305 (257) | 2304 | 27.0% | 1061 | 30.0% |
| **WIKI-Ext** (WikiPeople) | 835 | 91 | 3905 | 2.1% | 1576 (1489) | 146 (75) | 2974 | 6.2% | 4733 | 2.9% | 1573 (1460) | 132 (59) | 1906 | 7.2% | 6480 | 2.5% |
| **WD-Ext** (WD50K) | 1042 | 178 | 5112 | 1.0% | 1183 (1100) | 340 (192) | 1802 | 4.8% | 3053 | 2.0% | 1191 (1076) | 315 (156) | 1580 | 7.6% | 2610 | 3.6% |

- **Tỷ lệ unseen tính từ Table 1:**
  - `JF-Ext`: Test có **94.5%** unseen entities (`1752/1854`), **82.5%** unseen roles (`296/359`); Valid có **95.2%** unseen entities, **84.3%** unseen roles.
  - `WIKI-Ext`: Test có **94.5%** unseen entities (`1489/1576`), **51.4%** unseen roles (`75/146`); Valid có **92.8%** unseen entities, **44.7%** unseen roles.
  - `WD-Ext`: Test có **93.0%** unseen entities (`1100/1183`), **56.5%** unseen roles (`192/340`); Valid có **90.3%** unseen entities, **49.5%** unseen roles.
- **Tham số lấy mẫu (Table 6, Appendix B, tr. 8895):**
  - `JF-Ext`: $|E_1|=200, |E_2|=100, l_1=15, l_2=15, \alpha=0.1$.
  - `WIKI-Ext`: $|E_1|=100, |E_2|=100, l_1=20, l_2=10, \alpha=0.1$.
  - `WD-Ext`: $|E_1|=100, |E_2|=100, l_1=15, l_2=15, \alpha=0.1$.
- **Nhận xét dữ liệu:** Tỷ lệ sự kiện n-ary thực sự ($N^{tr}, N_{que}^{te}$) trên `WIKI-Ext` (2.1% / 2.9%) và `WD-Ext` (1.0% / 2.0%) rất thấp, phần lớn là sự kiện nhị phân; chỉ `JF-Ext` có tỷ lệ n-ary cao (54.0% / 21.0%).

#### Bảng 2: Kết quả Entity Prediction đầy đủ (Table 2, tr. 8891 / `p7.png`)

| Model | JF-Ext MRR | JF-Ext H@10 | JF-Ext H@5 | JF-Ext H@1 | WIKI-Ext MRR | WIKI-Ext H@10 | WIKI-Ext H@5 | WIKI-Ext H@1 | WD-Ext MRR | WD-Ext H@10 | WD-Ext H@5 | WD-Ext H@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NeuInfer | 0.088 | 19.7 | 9.6 | 1.8 | 0.182 | 22.9 | 20.1 | 12.3 | 0.072 | 17.3 | 6.3 | 0.3 |
| HINGE | 0.193 | 31.6 | 21.2 | 12.2 | 0.071 | 15.8 | 6.3 | 1.1 | 0.076 | 15.9 | 6.7 | 0.8 |
| StarE | 0.181 | 26.0 | 19.8 | 11.4 | 0.204 | 27.5 | 21.4 | 12.6 | 0.079 | 13.1 | 8.2 | 2.1 |
| GRAN | 0.215 | 33.6 | 27.2 | 12.7 | 0.177 | 22.2 | 18.6 | 12.4 | 0.066 | 12.7 | 4.6 | 0.6 |
| HAHE | 0.238 | 34.1 | 26.2 | 16.7 | 0.197 | 30.4 | 20.9 | 12.7 | 0.087 | 21.7 | 8.9 | 1.3 |
| ShrinkE | 0.210 | 32.8 | 22.7 | 13.8 | 0.249 | 41.0 | 28.8 | 15.8 | 0.146 | 28.9 | 19.2 | 9.6 |
| HyConvE | 0.282 | 48.8 | 38.1 | 16.5 | 0.156 | 34.2 | 20.0 | 5.9 | 0.088 | 21.3 | 9.0 | 1.5 |
| MaKEr | 0.168 | 29.2 | 24.6 | 7.9 | 0.170 | 25.1 | 20.3 | 10.5 | 0.097 | 27.2 | 10.3 | 2.5 |
| INGRAM | 0.474 | 74.0 | 63.2 | 33.5 | 0.354 | 52.0 | 43.0 | 26.1 | 0.265 | 50.8 | 32.8 | 16.3 |
| **MetaNIR** | **0.716** | **90.3** | **80.5** | **63.4** | **0.591** | **90.4** | **74.3** | **45.5** | **0.582** | **90.1** | **77.6** | **43.3** |

*(Phát hiện sai sót số học trong Sec. 6.2, tr. 8891: bài báo viết mức cải thiện tương đối MRR trên WIKI-Ext là `93.3%`, nhưng thực tế $(0.591 - 0.354)/0.354 = \mathbf{66.95\%}$; còn JF-Ext $(0.716-0.474)/0.474 = 51.05\%$ và WD-Ext $(0.582-0.265)/0.265 = 119.62\%$ là chính xác.)*

#### Bảng 3: Phân rã theo loại unseen trên WD-Ext (Table 3, tr. 8891 / `p7.png`)

| Model | `u_ent` MRR | `u_ent` H@10 | `u_ent` H@5 | `u_ent` H@1 | `u_rel` MRR | `u_rel` H@10 | `u_rel` H@5 | `u_rel` H@1 | `u_both` MRR | `u_both` H@10 | `u_both` H@5 | `u_both` H@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ShrinkE | 0.162 | 32.1 | 21.8 | 5.8 | 0.144 | 22.0 | 20.0 | 6.0 | 0.094 | 18.9 | 11.3 | 1.8 |
| HyConvE | 0.092 | 23.3 | 10.8 | 1.4 | 0.066 | 30.0 | 0.0 | 0.0 | 0.092 | 24.5 | 11.4 | 1.27 |
| INGRAM | 0.270 | 50.0 | 32.5 | 17.3 | 0.167 | 32.6 | 13.0 | 8.7 | 0.264 | 55.9 | 34.9 | 14.2 |
| **MetaNIR** | **0.633** | **95.6** | **81.4** | **49.3** | **0.283** | **65.2** | **34.7** | **17.3** | **0.549** | **89.5** | **73.2** | **40.2** |

#### Bảng 4: Ablation Study cho Entity Prediction (Table 4, tr. 8892 / `p8.png`)

| Model | JF-Ext MRR | JF-Ext H@10 | JF-Ext H@5 | JF-Ext H@1 | WIKI-Ext MRR | WIKI-Ext H@10 | WIKI-Ext H@5 | WIKI-Ext H@1 | WD-Ext MRR | WD-Ext H@10 | WD-Ext H@5 | WD-Ext H@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MetaNIR** | **0.716** | **90.3** | **80.5** | **63.4** | **0.591** | **90.4** | **74.3** | **45.5** | **0.582** | **90.1** | **77.6** | **43.3** |
| -Meta-learning | 0.556 | 74.8 | 64.8 | 45.51 | 0.433 | 73.0 | 57.1 | 30.7 | 0.449 | 74.2 | 58.1 | 32.5 |
| -Role feature | 0.545 | 74.4 | 66.2 | 43.2 | 0.514 | 82.3 | 65.5 | 38.5 | 0.456 | 76.1 | 57.7 | 33.7 |
| -Entity feature | 0.535 | 84.2 | 70.7 | 38.7 | 0.557 | 88.4 | 71.6 | 41.5 | 0.512 | 87.0 | 69.4 | 36.1 |
| -Update | 0.151 | 38.9 | 21.1 | 5.1 | 0.121 | 33.4 | 16.6 | 3.3 | 0.166 | 32.9 | 19.2 | 8.8 |

*(Table 5, tr. 8892: Cosine similarity giữa seen role và unseen role trên WD-Ext: `cast member` gần `performer` = `0.417`, xa `tributary` = `-0.164`; `country` gần `location` = `0.455`, xa `drug or therapy used for treatment` = `-0.107`.)*

#### Bảng 7 & 8: Kết quả Role Prediction đầy đủ và Ablation (Appendix D, tr. 8896 / `p12.png`)

**Table 7 (Role Prediction):**

| Model | JF-Ext MRR | JF-Ext H@10 | JF-Ext H@5 | JF-Ext H@1 | WIKI-Ext MRR | WIKI-Ext H@10 | WIKI-Ext H@5 | WIKI-Ext H@1 | WD-Ext MRR | WD-Ext H@10 | WD-Ext H@5 | WD-Ext H@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NeuInfer | 0.149 | 24.3 | 15.4 | 8.2 | 0.346 | 35.0 | 33.5 | 31.7 | 0.130 | 34.8 | 17.3 | 3.5 |
| HINGE | 0.180 | 38.0 | 29.0 | 7.0 | 0.123 | 25.4 | 16.4 | 5.0 | 0.116 | 33.8 | 19.0 | 1.9 |
| StarE | 0.274 | 63.3 | 41.7 | 13.0 | 0.096 | 24.5 | 11.7 | 2.4 | 0.191 | 43.5 | 25.5 | 8.6 |
| GRAN | 0.542 | 70.1 | 60.6 | 47.0 | 0.508 | 71.3 | 58.9 | 42.1 | 0.103 | 25.7 | 13.2 | 2.4 |
| HAHE | 0.140 | 33.1 | 17.0 | 4.7 | 0.502 | 70.1 | 61.6 | 39.8 | 0.082 | 20.6 | 10.5 | 1.2 |
| ShrinkE | 0.218 | 20.5 | 20.3 | 19.6 | 0.346 | 35.0 | 33.5 | 31.7 | 0.064 | 6.7 | 2.6 | 1.5 |
| HyConvE | 0.462 | 70.5 | 58.9 | 34.0 | 0.191 | 42.4 | 26.4 | 7.82 | 0.079 | 20.4 | 8.8 | 0.8 |
| MaKEr | 0.126 | 13.0 | 9.8 | 8.3 | 0.045 | 3.3 | 1.0 | 0.3 | 0.071 | 7.5 | 4.7 | 1.8 |
| INGRAM | 0.487 | 74.5 | 64.4 | 35.2 | 0.370 | 59.3 | 47.5 | 25.9 | 0.277 | 55.8 | 39.4 | 15.1 |
| **MetaNIR** | **0.597** | **89.0** | **70.4** | **49.5** | **0.857** | **97.3** | **94.7** | **78.0** | **0.650** | **86.8** | **73.9** | **55.9** |

**Table 8 (Role Prediction Ablation):**

| Model | JF-Ext MRR | JF-Ext H@10 | JF-Ext H@5 | JF-Ext H@1 | WIKI-Ext MRR | WIKI-Ext H@10 | WIKI-Ext H@5 | WIKI-Ext H@1 | WD-Ext MRR | WD-Ext H@10 | WD-Ext H@5 | WD-Ext H@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MetaNIR** | **0.597** | **89.0** | **70.4** | **49.5** | **0.857** | **97.3** | **94.7** | **78.0** | **0.650** | **86.8** | **73.9** | **55.9** |
| -Meta-learning | 0.505 | 62.6 | 54.4 | 44.4 | 0.308 | 73.1 | 40.5 | 16.7 | 0.506 | 68.5 | 57.6 | 41.8 |
| -Role feature | 0.517 | 62.9* | 55.6 | 45.6 | 0.777 | 87.6 | 85.2 | 70.1 | 0.507 | 62.4 | 55.0 | 44.1 |
| -Entity feature | 0.522 | 79.1 | 60.5 | 43.0 | 0.764 | 94.2 | 89.5 | 66.0 | 0.532 | 82.7 | 66.2 | 41.3 |
| -Update | 0.165 | 47.1 | 26.6 | 4.0 | 0.113 | 28.1 | 13.9 | 3.14 | 0.165 | 47.1 | 26.6 | 4.0 |

*(Ghi chú nguyên bản PDF: Table 7 có WIKI-Ext của `NeuInfer` và `ShrinkE` trùng nhau hệt nhau `0.346 / 35.0 / 33.5 / 31.7`; Table 8 có JF-Ext và WD-Ext của `-Update` trùng nhau hệt nhau `0.165 / 47.1 / 26.6 / 4.0`, và ô `-Role feature` JF-Ext H@10 in lỗi dấu chấm thừa `.62.9`.)*

- **Hạn chế tác giả nêu rõ (Sec. 8, tr. 8893):** (1) Chỉ xét kịch bản thêm sự kiện mới (unseen entities/roles), chưa xử lý việc xóa sự kiện sai lệch; (2) Chưa khai thác được thông tin đa phương thức (multi-modal).

---

## 2. UniHR (AAAI 2026 / arXiv:2411.07019v8)

- **Nguồn gốc:** Zhiqiang Liu, Yin Hua, Mingyang Chen, Yichi Zhang, Zhuo Chen, Lei Liang, Wen Zhang* (Zhejiang University, Ant Group, ZJU-Ant Group Joint Lab of KG, Baichuan Inc). *UniHR: Hierarchical Representation Learning for Unified Knowledge Graph Link Prediction*. AAAI 2026 (bản PDF xác minh: `arXiv:2411.07019v8 [cs.CL] 6 Mar 2026`).
- **Mã nguồn:** `https://github.com/zjukg/UniHR` (tr. 1).

### 2.1 Quy ước thuật ngữ (Acronym) & Định nghĩa bài toán

- **Cảnh báo xung đột thuật ngữ (`NKG` vs `HKG`):**
  - **`HKG`** = Hyper-relational Knowledge Graph (dạng bộ ba chính + các cặp qualifier key-value).
  - **`NKG`** = Nested Factual Knowledge Graph (đồ thị tri thức hai tầng gồm atomic facts và nested facts biểu diễn quan hệ giữa hai atomic facts).
  - **`TKG`** = Temporal Knowledge Graph (bộ tứ có khoảng thời gian $[\tau_b, \tau_e]$).
  - **`HTKG`** = Hyper-relational Temporal Knowledge Graph (đồ thị tổ hợp vừa có qualifiers vừa có timestamps).
- **Bài toán Unified KG Link Prediction (Preliminaries, tr. 2):** Thống nhất biểu diễn và học biểu diễn phân tầng (intra-fact + inter-fact) cho 5 loại KG (Triple-based KG, HKG, NKG, TKG, HTKG và Hybrid KG `wikimix`):
  - *Triple KG:* $\mathcal{F} = \{(h, r, t)\}$, truy vấn `(h, r, ?)` hoặc `(?, r, t)`.
  - *HKG:* $\mathcal{F} = \{((h, r, t), \{(k_i : v_i)\}_{i=1}^m)\}$, dự đoán thực thể khuyết ở main triple hoặc qualifier values.
  - *NKG:* $\mathcal{G}_{NKG} = \{\mathcal{V}, \mathcal{R}, \mathcal{F}, \hat{\mathcal{R}}, \hat{\mathcal{F}}\}$ với atomic facts $\mathcal{F} = \{(h, r, t)\}$ và nested facts $\hat{\mathcal{F}} = \{(F_i, \hat{r}, F_j)\}$. Gồm 2 tác vụ: **Base Link Prediction** (dự đoán thực thể nguyên tử trong $\mathcal{V}$) và **Triple Prediction** (dự đoán atomic fact trong $\mathcal{F}$).
  - *TKG:* $\mathcal{F} = \{(h, r, t, [\tau_b, \tau_e])\}$, truy vấn `(?, r, t, [\tau_b, \tau_e])` hoặc `(h, r, ?, [\tau_b, \tau_e])`.
- **Running Examples trực tiếp từ PDF (Introduction & Fig. 1, tr. 1 / `p1.png`; Fig. 3, tr. 4 / `p4.png`):**
  - *Hyper-relational fact:* `((Oppenheimer, educated at, Harvard University), degree: bachelor, major: chemistry)`.
  - *Temporal fact:* `(Oppenheimer, honored with, Fermi Prize, 1963)`.
  - *Nested fact:* `((Oppenheimer, born in, New York), imply, (Oppenheimer, nationality, The United States))` (trong Fig. 1 & Fig. 3 viết gọn là `US`).

### 2.2 Kiến trúc 3 giai đoạn, Công thức & Hàm mất mát

#### Giai đoạn 1: HiDR - Hierarchical Data Representation (Methodology, Definition 1, tr. 3-4)
- Chuyển đổi **không mất mát thông tin (lossless)** mọi loại KG về đồ thị chuẩn hóa chỉ dùng bộ ba $\mathcal{G}^{\text{HiDR}} = \{\mathcal{V}^{\text{HiDR}}, \mathcal{R}^{\text{HiDR}}, \mathcal{F}^{\text{HiDR}}\}$:
  - **3 lớp đỉnh:** $\mathcal{V}^{\text{HiDR}} = \mathcal{V}_a \cup \mathcal{V}_r \cup \mathcal{V}_f$ gồm atomic nodes ($\mathcal{V}_a$, kể cả timestamps dạng numerical atomic nodes), explicit relation nodes ($\mathcal{V}_r$, mỗi quan hệ $r$ tạo đỉnh $e_r$), và abstract fact nodes ($\mathcal{V}_f$, mỗi sự kiện tạo đỉnh $f$).
  - **3 lớp quan hệ:** $\mathcal{R}^{\text{HiDR}} = \mathcal{R}_a \cup \mathcal{R}_n \cup \mathcal{R}_c$, với 3 quan hệ kết nối cố định $\mathcal{R}_c = \{\text{has\_relation}, \text{has\_head\_entity}, \text{has\_tail\_entity}\}$.
  - **3 lớp cạnh / sự kiện:** $\mathcal{F}^{\text{HiDR}} = \mathcal{F}_a \cup \mathcal{F}_c \cup \mathcal{F}_n$ (atomic facts, connected facts, nested facts).
- **Điểm then chốt - Giữ nguyên bộ ba gốc `(h, r, t)`:** Mỗi bộ ba chính `(h, r, t)` vừa được giữ nguyên trong $\mathcal{F}_a$, vừa được nối với fact node $f$ qua 3 connected facts `(f, has_relation, e_r)`, `(f, has_head_entity, h)`, `(f, has_tail_entity, t)`.
  - *HKG:* $\mathcal{F}_a = \{(h, r, t)\}$, $\mathcal{F}_c = \{(f, \text{has\_relation}, e_r), (f, \text{has\_head\_entity}, h), (f, \text{has\_tail\_entity}, t), (f, k_1, v_1), \dots, (f, k_m, v_m)\}$, $\mathcal{F}_n = \emptyset$.
  - *NKG:* $\mathcal{F}_a = \{(h_i, r_i, t_i)\}$, $\mathcal{F}_c = \{(f_i, \text{has\_head\_entity}, h_i), (f_i, \text{has\_tail\_entity}, t_i), (f_i, \text{has\_relation}, e_{r_i})\}$, $\mathcal{F}_n = \{(f_1, R, f_2)\}$.
  - *TKG:* Coi TKG là trường hợp đặc biệt của HKG bằng cách thêm 2 quan hệ `begin`, `end` và đỉnh số $\tau_b, \tau_e$: bổ sung `(f, begin, \tau_b)` và `(f, end, \tau_e)` vào $\mathcal{F}_c$, $\mathcal{F}_n = \emptyset$.

#### Giai đoạn 2: HiSL - Hierarchical Structure Learning (tr. 4-5)
1. **Khởi tạo tham số tiết kiệm (Representation Initialization):**
   - Chỉ lưu bảng embedding cho atomic nodes $\mathbf{H}_a \in \mathbb{R}^{|\mathcal{V}_a|\times d}$ và toàn bộ quan hệ $\mathbf{E} \in \mathbb{R}^{|\mathcal{R}^{\text{HiDR}}|\times d}$ (chỉ tăng thêm 3 embedding cho 3 connected relations).
   - Relation nodes được suy ra qua ma trận chiếu $\mathbf{W}_r \in \mathbb{R}^{d\times d}$: $\mathbf{H}_r = \mathbf{E}_a \cdot \mathbf{W}_r$.
   - Fact nodes được suy ra từ bộ ba chính qua 1-layer MLP $f_m: \mathbb{R}^{3d} \to \mathbb{R}^d$:
     $$\mathbf{h}_f = f_m\big([\mathbf{h}_h;\ \mathbf{h}_r;\ \mathbf{h}_t]\big) \tag{1}$$
   - Timestamps (numerical atomic nodes) mã hóa bằng **Time2Vec** (Kazemi et al., 2019):
     $$\mathbf{h}_\tau = \omega_p \sin\big(f_p(\tau)\big) + f_{np}(\tau)$$
     với $f_p, f_{np}: \mathbb{R}^1 \to \mathbb{R}^d$ là các tầng tuyến tính 1 lớp và $\omega_p \in \mathbb{R}^1$ học được.
2. **Intra-Fact Message Passing (GAT trên đồ thị con 1-hop $\mathcal{G}_k$ của fact node $f_k$):**
   - Tập đỉnh cục bộ $\mathcal{V}_k = \{v \in \mathcal{N}_{f_k} \mid v \in \mathcal{V}_a \cup \mathcal{V}_r\}$. Tính trọng số chú ý với $\sigma = \text{LeakyReLU}$:
     $$\alpha_{i,j}^l = \frac{\exp\big(\mathbf{W}^l(\sigma(\mathbf{W}_{in}^l \mathbf{h}_i^l + \mathbf{W}_{out}^l \mathbf{h}_j^l))\big)}{\sum_{j' \in \mathcal{N}_i} \exp\big(\mathbf{W}^l(\sigma(\mathbf{W}_{in}^l \mathbf{h}_i^l + \mathbf{W}_{out}^l \mathbf{h}_{j'}^l))\big)} \tag{2}$$
     $$\mathbf{h}_i^l = \mathbf{h}_i^l + \sum_{j \in \mathcal{N}_i} \alpha_{i,j}^l \cdot \mathbf{W}_{out}^l \mathbf{h}_j^l \tag{3}$$
3. **Inter-Fact Message Passing (trên toàn đồ thị $\mathcal{G}^{\text{HiDR}}$):**
   - Toán tử tổng hợp tương quan vòng (circular-correlation, xác minh ký hiệu liên hợp phức $\overline{(\mathbf{F}\mathbf{e}_r)}$ từ `p4.png`):
     $$\phi(\mathbf{h}_j, \mathbf{e}_r) = \mathbf{h}_j \star \mathbf{e}_r = \mathbf{F}^{-1}\!\left((\mathbf{F}\mathbf{h}_j) \odot \overline{(\mathbf{F}\mathbf{e}_r)}\right) \tag{4}$$
   - Phân loại cạnh theo 2 chiều: hướng $\lambda(r) \in \{\text{forward}, \text{reverse}\}$ với ma trận $\mathbf{W}_{\lambda(r)}^l \in \mathbb{R}^{d\times d}$, và loại cạnh $\tau(r) \in \{\text{connected relation}, \text{atomic relation}, \text{nested relation}\}$ với trọng số vô hướng $\omega_{\tau(r)}^l \in \mathbb{R}^1$:
     $$\mathbf{h}_i^{l+1} = \sum_{(r,j) \in \mathcal{N}(i)} \sigma\!\left(\omega_{\tau(r)}^l \mathbf{W}_{\lambda(r)}^l \phi(\mathbf{h}_j^l, \mathbf{e}_r^l) + \mathbf{W}_{self}^l \mathbf{h}_i^l\right) \tag{5}$$
     với $\sigma$ là hàm sigmoid; cập nhật quan hệ $\mathbf{e}_r^{l+1} = \mathbf{W}_{rel}^l \mathbf{e}_r^l$.

#### Giai đoạn 3: Decoder & Hàm mất mát (tr. 5 & Appendix A, tr. 9)
- **Masked Transformer Decoder (mặc định):** Tuần tự hóa các embedding đỉnh và cạnh sau HiSL thành chuỗi, thay phần tử cần dự đoán bằng token `[M]`, lấy vector đầu ra $\mathbf{h}_{pre}$ tại vị trí `[M]` ở tầng cuối qua 1-layer MLP $f: \mathbb{R}^d \to \mathbb{R}^d$:
  $$\mathbf{P} = \text{Softmax}\big(f(\mathbf{h}_{pre}) [\mathbf{E}; \mathbf{H}]^\top\big) \in \mathbb{R}^{|\mathcal{R}|+|\mathcal{V}|}, \qquad L = \sum_{t=0}^{|\mathcal{R}|+|\mathcal{V}|} y_t \log P_t \tag{6}$$
  *(Có áp dụng label smoothing; Table 9 cho thấy soft label entity $\in [0.2, 0.4]$, relation $\in [0.1, 0.3]$.)*
- **ConvE Decoder (tùy chọn, Appendix A, Tables 6-7):** Hàm chấm điểm $\text{vec}(\sigma([\tilde{\mathbf{h}}_h; \tilde{\mathbf{e}}_r] * \psi))$. Với NKG base link prediction có 2 chiến lược: $s_h$ chấm điểm `(h, r, t)` và $s_f$ chấm điểm `(f, has_head_entity, h)`, `(f, has_tail_entity, t)`.

### 2.3 Danh mục Hình ảnh & Giải phẫu trực quan

| Hình | Trang (PDF) | File PNG (`figures/raw/`) | Chú thích gốc & Giải phẫu các khối chính |
| :--- | :---: | :--- | :--- |
| **Figure 1** | tr. 1 | [05_UniHR_Liu2026_AAAI_p1.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/05_UniHR_Liu2026_AAAI_p1.png) | *Comparison between existing link prediction methods for specific beyond-triple KGs and our unified methods.* Trái: tách nhân tạo thành 3 khối (Nested/Temporal/Hyper-relational) với 3 mô hình riêng. Phải: hợp nhất đồ thị xoay quanh `Oppenheimer` qua chuỗi `Unified -> Hierarchical Form -> Representation Learning -> Training and Inference`. |
| **Figure 2** | tr. 3 | [05_UniHR_Liu2026_AAAI_p3.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/05_UniHR_Liu2026_AAAI_p3.png) | *Diverse beyond-triple facts are translated into the HiDR form.* 3 khung tương ứng **HKG**, **TKG**, **NKG**, tách 2 mặt phẳng `atomic-level` (đỉnh tròn xanh đậm `atomic`, xanh nhạt `relation` $e_r$) và `fact-level` (đỉnh đỏ `fact` $f$), kèm 3 loại mũi tên cạnh (`atomic`, `connected`, `nested`) và biểu thức $\mathcal{F}^{\text{HiDR}}$ đầy đủ bên dưới mỗi khung. |
| **Figure 3** | tr. 4 | [05_UniHR_Liu2026_AAAI_p4.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/05_UniHR_Liu2026_AAAI_p4.png) | *The overview of UniHR, including HiSL module.* Pipeline 5 khối từ trái sang phải: (1) `KG in reality` (Oppenheimer) -> (2) `HiDR` ($\mathcal{G}^{\text{HiDR}}$ 2 tầng) -> (3) `Node Embedding Initialization` -> (4) `HiSL` gồm **intra-fact message passing** (đồ thị con quanh $f$ với trọng số chú ý $\alpha_{h,f}, \alpha_{e_r,f}, \alpha_{t,f}, \alpha_{v,f}$) và **inter-fact message passing** (tổng hợp theo hướng forward/reverse và loại cạnh) -> (5) `Sequence -> Transformer Decoder`. |
| **Figure 4** | tr. 7 | [05_UniHR_Liu2026_AAAI_p7.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/05_UniHR_Liu2026_AAAI_p7.png) | *Improvements of joint training on hybrid tasks (a) and wikimix (b).* Phần (a) so sánh `UniHR` vs `UniHR_joint` trên FBH/DBHE (base LP & triple prediction); phần (b) trên `WikiPeople*` và `wikidata12k*` (vùng vàng thể hiện mức tăng). *(Lưu ý: thân bài tr. 7 bị đảo nhãn tham chiếu giữa 4(a) và 4(b).)* |
| **Figure 5** | tr. 7 | [05_UniHR_Liu2026_AAAI_p7.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/05_UniHR_Liu2026_AAAI_p7.png) | *t-SNE visualization of shared entity's embeddings.* 3 biểu đồ (`wikidata12k*`, `WikiPeople*`, `wikimix`) cho 6 loại thực thể (`people`, `others`, `location`, `organization`, `award`, `sport club`); `wikimix` phân cụm chặt và tách biệt rõ nhất. |
| **Figure 6** | tr. 7 | [05_UniHR_Liu2026_AAAI_p7.png](file:///mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/05_UniHR_Liu2026_AAAI_p7.png) | *Results of efficiency analysis.* Biểu đồ cột đôi so sánh `#Params (M)` và `Training Time (h)` trên 3 tập `WD50K`, `wikidata12k`, `YAGO-hy`. |

### 2.4 Toàn bộ bảng thực nghiệm đã xác minh

#### Thống kê 9 bộ dữ liệu (Table 8, Appendix D, tr. 10)

| Loại KG | Dataset | Facts | Entities | Rela | Train | Valid | Test | with Q (%) | Arity | N-Fact | N-Rela | AF | Period |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HKG | WikiPeople | 369866 | 34825 | 178 | 294439 | 37715 | 37712 | 9482 (2.6%) | 2-7 | - | - | - | - |
| HKG | WD50K | 236507 | 47155 | 531 | 166435 | 23913 | 46159 | 32167 (13.6%) | 2-67 | - | - | - | - |
| NKG | FBH | 310116 | 14541 | 237 | 248094 | 31011 | 31011 | - | - | 27062 | 6 | 33157 | - |
| NKG | FBHE | 310116 | 14541 | 237 | 248094 | 31011 | 31011 | - | - | 34941 | 10 | 33719 | - |
| NKG | DBHE | 68296 | 12440 | 87 | 54636 | 6830 | 6830 | - | - | 6717 | 8 | 8206 | - |
| TKG | wikidata12k | 40621 | 12554 | 24 | 32497 | 4062 | 4062 | - | - | - | - | - | 19-2020 |
| HTKG | WiKi-hy | 139078 | 16634 | 147 | 111252 | 13900 | 13926 | 13335 (9.59%) | 2-8 | - | - | - | 1513-2020 |
| HTKG | YAGO-hy | 73143 | 16167 | 54 | 51193 | 10973 | 10977 | 5107 (6.98%) | 2-5 | - | - | - | 0-187 |
| Hybrid | wikimix | 409566 | 43832 | 184 | 326936 | 41777 | 3525/37328 | 9098 (2.2%) | 2-7 | - | - | - | 19-2020 |

#### Strict Context-Aware Filtering (Experiment Settings, tr. 5)
> Trích dẫn nguyên văn: *"It is worth noting that for the query $((h, r, ?), (k_i : v_i)_{i=1}^m)$ in HKGs, there are two evaluation filtering settings in existing models: one that filters out facts satisfying $((h, r, ?), (k_i : v_i)_{i=1}^m)$ and another that filters out facts satisfying only $(h, r, ?)$ in the training set. Similarly, the difference in filtering settings of TKG occurs in timestamp. In this paper, we adopt the strict filtering setting of the former. To ensure fair comparison, for HKG we utilize the results of HyperSAT (Wang, Chen, and Zhang 2025) with the same settings as ours. For TKG, we thoroughly review the original code of our baselines and reproduce the results of some methods."*

- **Ý nghĩa:** Lọc nghiêm ngặt theo toàn bộ ngữ cảnh (main triple + toàn bộ qualifiers đối với HKG, hoặc kèm timestamp đối với TKG), không lọc lỏng lẻo chỉ theo bộ ba chính `(h, r, ?)`. Đây là nguyên nhân chính khiến kết quả StarE/GRAN trong Table 1 của UniHR (lấy từ HyperSAT 2025) thấp hơn/khác với số liệu gốc trong các bài báo cũ dùng lọc lỏng.

#### Bảng 1: Kết quả trên HKG - WikiPeople & WD50K (Table 1, tr. 5)
*(Dấu `*` do nhóm UniHR chạy lại; các kết quả còn lại lấy từ HyperSAT - Wang, Chen, and Zhang 2025.)*

| Model | WikiPeople s/o MRR | WikiPeople s/o H@1 | WikiPeople s/o H@10 | WikiPeople all MRR | WikiPeople all H@1 | WikiPeople all H@10 | WD50K s/o MRR | WD50K s/o H@1 | WD50K s/o H@10 | WD50K all MRR | WD50K all H@1 | WD50K all H@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NaLP | 0.356 | 0.271 | 0.499 | 0.360 | 0.275 | 0.503 | 0.230 | 0.170 | 0.347 | 0.251 | 0.187 | 0.375 |
| StarE | 0.458 | 0.364 | 0.611 | - | - | - | 0.309 | 0.234 | 0.452 | - | - | - |
| GRAN | 0.477 | 0.408 | 0.596 | 0.480 | 0.411 | 0.599 | 0.329 | 0.259 | 0.465 | 0.363 | 0.294 | 0.493 |
| tNaLP | 0.358 | 0.288 | 0.486 | 0.361 | 0.290 | 0.490 | 0.221 | 0.163 | 0.331 | 0.243 | 0.182 | 0.360 |
| HyNT | 0.479 | 0.411 | 0.601 | 0.478 | 0.409 | 0.601 | 0.328 | 0.256 | 0.468 | 0.356 | 0.285 | 0.493 |
| ShrinkE | 0.485 | 0.431 | 0.601 | - | - | - | 0.345 | 0.275 | 0.482 | - | - | - |
| HAHE* | 0.498 | 0.418 | 0.610 | 0.497 | 0.421 | 0.614 | 0.343 | 0.269 | 0.484 | 0.378 | 0.306 | 0.515 |
| NYLON* | 0.385 | 0.299 | 0.527 | 0.384 | 0.300 | 0.520 | 0.326 | 0.262 | 0.446 | 0.291 | 0.226 | 0.414 |
| HyperSAT | 0.493 | 0.427 | 0.610 | 0.496 | 0.430 | 0.613 | 0.345 | 0.270 | 0.489 | 0.380 | 0.306 | 0.520 |
| **UniHR** | **0.496** | **0.419** | **0.619** | **0.496** | **0.420** | **0.621** | **0.348** | **0.278** | **0.482** | **0.382** | **0.313** | **0.517** |

#### Bảng 2: Kết quả trên NKG - FBH, FBHE, DBHE (Table 2, tr. 6 & bổ sung ConvE ở Tables 6-7, Appendix A, tr. 9-10)

| Model | Base LP FBH MRR | Base LP FBH H@10 | Base LP DBHE MRR | Base LP DBHE H@10 | Triple Pred FBH MR | Triple Pred FBH MRR | Triple Pred FBH H@10 | Triple Pred FBHE MR | Triple Pred FBHE MRR | Triple Pred FBHE H@10 | Triple Pred DBHE MR | Triple Pred DBHE MRR | Triple Pred DBHE H@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| QuatE | 0.354 | 0.581 | 0.264 | 0.440 | 145603.8 | 0.103 | 0.114 | 94684.4 | 0.101 | 0.209 | 26485.0 | 0.157 | 0.179 |
| BiQUE | 0.356 | 0.583 | 0.274 | 0.446 | 81687.5 | 0.104 | 0.115 | 61015.2 | 0.135 | 0.205 | 19079.4 | 0.163 | 0.185 |
| BiVE | 0.370 | 0.607 | 0.274 | 0.422 | 6.20 | 0.855 | 0.941 | 8.35 | 0.711 | 0.866 | 3.63 | 0.687 | 0.958 |
| NestE | 0.371 | 0.608 | 0.289 | 0.443 | 3.34 | 0.922 | 0.982 | 3.05 | 0.851 | 0.962 | 2.07 | 0.862 | 0.984 |
| HOKE | - | - | - | - | 3.06 | 0.719 | 0.777 | 2.82 | 0.674 | 0.764 | 2.10 | 0.674 | 0.777 |
| GRADATE | - | - | - | - | 18.15 | 0.780 | 0.871 | 26.81 | 0.603 | 0.757 | 4.72 | 0.654 | 0.916 |
| **UniHR (Transformer)** | **0.401** | **0.619** | **0.296** | **0.448** | **2.46** | **0.946** | **0.993** | 5.20 | 0.793 | 0.890 | **1.90** | **0.862** | **0.987** |
| *UniHR + ConvE (App. A)* | 0.397 ($s_h$) / 0.375 ($s_f$) | 0.622 ($s_h$) / 0.596 ($s_f$) | 0.289 ($s_h$) / **0.307** ($s_f$) | 0.443 ($s_h$) / **0.471** ($s_f$) | 3.00 | 0.900 | 0.983 | 6.27 | **0.909** | **0.986** | 2.06 | **0.876** | 0.978 |

*(Lưu ý kỹ thuật từ tr. 6: với Triple Prediction, do tập huấn luyện nhỏ, UniHR cố định embedding thực thể từ Base Link Prediction và đặt $\omega_{\text{nested relation}} = 0$ để tránh overfitting.)*

#### Bảng 3: Kết quả trên TKG - wikidata12k (Table 3, tr. 6)

| Model | MRR | H@1 | H@3 | H@10 |
| :--- | :---: | :---: | :---: | :---: |
| ATiSE | 0.252 | 0.148 | 0.288 | 0.462 |
| TGeomE+ | 0.333 | 0.232 | 0.361 | 0.546 |
| HGE* | 0.290 | 0.176 | 0.323 | 0.514 |
| ECEformer* | 0.262 | 0.159 | 0.255 | 0.462 |
| DuaTHP | 0.304 | 0.209 | 0.331 | 0.509 |
| 5EL | 0.311 | 0.237 | 0.355 | 0.546 |
| **UniHR** | **0.334** | **0.242** | **0.368** | 0.527 |

#### Bảng 4: Ablation Study trên 3 loại KG - ĐÃ GIẢI QUYẾT NHÃN CỘT GIỮA (Table 4, tr. 6)

| Variant | FBHE (N) MRR | FBHE (N) H@10 | `DB15K (H)` [thực chất là **WD50K s/o**] MRR | `DB15K (H)` [thực chất là **WD50K s/o**] H@10 | wikidata12k (T) MRR | wikidata12k (T) H@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| w/o initial $h_f$ | 0.767 | 0.885 | 0.346 | 0.481 | 0.333 | 0.525 |
| w/o $W_r$ | 0.792 | 0.885 | 0.346 | 0.480 | 0.331 | 0.521 |
| w/o intra-fact MP | 0.754 | 0.883 | 0.341 | 0.471 | 0.321 | 0.515 |
| w/o $\omega_{\tau(r)}$ | 0.782 | 0.888 | 0.342 | 0.476 | 0.328 | 0.522 |
| w/o $W_{\lambda(r)}$ | 0.778 | 0.889 | 0.341 | 0.474 | 0.327 | 0.521 |
| w/o inter-fact MP | 0.776 | 0.887 | 0.338 | 0.468 | 0.319 | 0.511 |
| **UniHR** | **0.793** | **0.890** | **0.348** | **0.482** | **0.334** | **0.527** |

- **Xác minh dứt điểm lỗi nhãn cột giữa trong Table 4 (`papers/txt_layout/05_UniHR_Liu2026_AAAI.txt`, dòng 431-442):**
  - Nhãn in trực tiếp trong PDF (`arXiv:2411.07019v8`) là **`DB15K (H)`**.
  - Tuy nhiên, đây là **lỗi đánh máy của tác giả**: (1) `DB15K` không hề nằm trong danh sách 9 bộ dữ liệu của bài báo (Table 8); (2) cặp số liệu của `UniHR` đầy đủ ở cột này (`MRR = 0.348`, `H@10 = 0.482`) **khớp chính xác đến 3 chữ số thập phân** với kết quả của `UniHR` trên **`WD50K` (subject/object)** trong Table 1 (`0.348` và `0.482`).
  - Kết luận ablation: `intra-fact MP` quan trọng nhất cho NKG (`FBHE`: giảm `0.793 -> 0.754`), còn `inter-fact MP` quan trọng nhất cho HKG (`0.348 -> 0.338`) và TKG (`0.334 -> 0.319`).

#### Bảng 5: Kết quả trên Compositional KG (HTKG) - WiKi-hy & YAGO-hy (Table 5, tr. 7 / `p7.png`)

| Model | WiKi-hy MRR | WiKi-hy H@1 | WiKi-hy H@3 | WiKi-hy H@10 | YAGO-hy MRR | YAGO-hy H@1 | YAGO-hy H@3 | YAGO-hy H@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HGE | 0.602 | 0.507 | 0.666 | 0.765 | 0.790 | 0.760 | 0.814 | 0.837 |
| StarE | 0.565 | 0.491 | 0.599 | 0.703 | 0.765 | 0.737 | 0.776 | 0.820 |
| GRAN | 0.661 | 0.610 | 0.679 | 0.750 | 0.808 | 0.789 | 0.817 | 0.842 |
| HyNT | 0.537 | 0.444 | 0.587 | 0.723 | 0.763 | 0.724 | 0.787 | 0.836 |
| HypeTKG | 0.687 | **0.633** | 0.710 | 0.789 | 0.832 | **0.817** | 0.838 | 0.857 |
| **UniHR** | **0.692** | 0.626 | **0.716** | **0.792** | **0.841** | 0.810 | **0.841** | **0.862** |

#### Bảng 10 & 11: Huấn luyện chung (Joint Training) trên Hybrid KG `wikimix` và đa tác vụ NKG (Appendix C, tr. 11)
- Xây dựng `wikimix` (tr. 7): gộp `WikiPeople` (HKG) và `wikidata12k` (TKG), chia sẻ `3,546` thực thể và `18` quan hệ, không trùng lặp sự kiện; loại bỏ chống rò rỉ dữ liệu `537` test entries từ `wikidata12k` và `384` từ `WikiPeople`.

**Table 10 (`wikimix` - Joint Training trên nhiều loại KG):**

| Model | WikiPeople* s/o MR | s/o MRR | s/o H@1 | s/o H@3 | s/o H@10 | WikiPeople* all MR | all MRR | all H@1 | all H@3 | all H@10 | wikidata12k* MR | MRR | H@1 | H@3 | H@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UniHR | 835.8 | 0.486 | 0.412 | 0.528 | 0.617 | 829.0 | 0.488 | 0.414 | 0.531 | 0.620 | 818.7 | 0.314 | 0.220 | 0.345 | 0.509 |
| **UniHR_Joint** | **692.7** | **0.489** | 0.409 | **0.530** | **0.629** | **686.5** | **0.493** | **0.418** | **0.536** | **0.632** | **493.6** | **0.317** | **0.224** | **0.348** | 0.503 |

*(MR cải thiện `17.1%` trên WikiPeople* và `39.7%` trên wikidata12k*.)*

**Table 11 (NKG - Joint Training giữa Base LP và Triple Prediction):**

| Model | Base LP FBH MRR | Base LP FBH H@10 | Base LP DBHE MRR | Base LP DBHE H@10 | Triple Pred FBH MRR | Triple Pred FBH H@10 | Triple Pred DBHE MRR | Triple Pred DBHE H@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UniHR | 0.401 | 0.619 | 0.296 | 0.448 | 0.946 | 0.993 | **0.862** | 0.987 |
| **UniHR_Joint** | **0.404** | **0.632** | **0.298** | **0.454** | **0.949** | **0.994** | 0.860 | **0.989** |

#### Phân tích hiệu quả tính toán (Figure 6, tr. 7 / `p7.png`)

| Dataset | Model | `#Params (M)` | `Training Time (h)` |
| :--- | :--- | :---: | :---: |
| **WD50K** | StarE | 10.81 | 48.0 |
| WD50K | HyNT | 29.61 | 22.3 |
| WD50K | HAHE | 42.35 | 29.2 |
| WD50K | HyperSAT | 41.03 | >80 *(cột chạm trần 80h, giá trị chính xác `NOT VERIFIED`)* |
| WD50K | **UniHR** | **10.55** | **23.4** |
| **wikidata12k** | ATiSE | 31.46 | 5.8 |
| wikidata12k | HGE | 3.44 | 1.3 |
| wikidata12k | ECEformer | 11.99 | 5.6 |
| wikidata12k | **UniHR** | **3.68** | **3.6** |
| **YAGO-hy** | HypeTKG | 10.83 | 37.5 |
| YAGO-hy | **UniHR** | **4.37** | **17.6** |

#### Hạn chế & Ràng buộc ghi nhận trong bài báo
- UniHR (`arXiv:2411.07019v8`) **không có mục Limitations riêng biệt**.
- Các ràng buộc kỹ thuật được đề cập trực tiếp trong văn bản:
  1. **Overfitting trên tập NKG nhỏ:** Triple prediction phải đóng băng entity embeddings từ Base LP và đặt $\omega_{\text{nested relation}} = 0$ (tr. 6).
  2. **Độ nhạy với Decoder trên FBHE:** `UniHR + Transformer` đạt MRR `0.793` (thấp hơn NestE `0.851`), cần chuyển sang `UniHR + ConvE` mới đạt `0.909` (Appendix A, Table 7).
  3. **Mở rộng quy mô đồ thị:** Cần dùng subgraph sampling thay vì chạy toàn bộ đồ thị trong message passing và dùng dropout để giảm thời gian huấn luyện và tránh overfitting (tr. 7).
  4. **Thiết lập transductive:** Chỉ xử lý thực thể/quan hệ đã biết trong tập huấn luyện (không giải quyết bài toán inductive như MetaNIR).

---

## 3. Tổng hợp các điểm bất nhất / lỗi biên tập phát hiện trong 2 bản PDF gốc

1. **UniHR Table 4 (`DB15K (H)`):** Tác giả in nhầm nhãn cột HKG là `DB15K (H)`, thực chất số liệu (`0.348` / `0.482`) là của `WD50K` (subject/object) trong Table 1.
2. **UniHR tr. 7 & Appendix C:** Bị đảo nhãn tham chiếu chéo giữa `Fig 4(a)` và `Fig 4(b)` trong thân bài tr. 7, và đảo tham chiếu giữa `Table 10` và `Table 11` ở Appendix C (tr. 10). Ngoài ra Appendix A (tr. 9) viết nhầm mức tăng MRR của `UniHR + ConvE` so với NestE trên FBHE là `0.58 (6.4%)` thay vì `0.058 (6.8%)`.
3. **MetaNIR Sec. 6.2 (tr. 8891):** Tính sai mức tăng tương đối MRR trên WIKI-Ext là `93.3%` (đúng phải là `66.95%`). Nhiều chỗ tham chiếu bảng bị lỗi `Table ??` (Sec. 5, 6.2, 6.4).
4. **MetaNIR Fig. 3 & Appendix D:** Nhãn phụ Fig. 3(a) còn sót tên cũ `MNKGE`; Table 7 có dòng WIKI-Ext của `NeuInfer` trùng hệt `ShrinkE`; Table 8 có dòng `-Update` của `JF-Ext` trùng hệt `WD-Ext` và ô `-Role feature` JF-Ext H@10 in thừa dấu chấm `.62.9`.
