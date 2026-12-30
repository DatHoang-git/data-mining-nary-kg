> **[TRANG BÌA - ĐỊNH DẠNG CHUẨN ĐỒ ÁN TỐT NGHIỆP VNU-UET]**
>
> **ĐẠI HỌC QUỐC GIA HÀ NỘI**  
> **TRƯỜNG ĐẠI HỌC CÔNG NGHỆ**  
>
> **BÁO CÁO BÀI TẬP LỚN HỌC PHẦN KHAI PHÁ DỮ LIỆU (INT3209E 3)**
>
> **DỰ ĐOÁN LIÊN KẾT TRÊN ĐỒ THỊ TRI THỨC ĐA NGUYÊN VÀ SIÊU QUAN HỆ:**  
> **PHÂN TÍCH TIẾN HÓA KIẾN TRÚC VÀ ĐÁNH GIÁ THỰC NGHIỆM NGỮ CẢNH CỤC BỘ SO VỚI TOÀN ĐỒ THỊ**
>
> - **Nhóm thực hiện:** Nhóm 2  
> - **Thành viên:** Đỗ Hoàng Đạt (24020060), Lê Văn Huy (`[MSSV]`), Trần Minh Quân (`[MSSV]`), Lê Duy Minh (`[MSSV]`), Nguyễn Tùng Lâm (`[MSSV]`)
> - **Giảng viên hướng dẫn:** `[Học hàm/học vị và họ tên GVHD]`  
> - **Hà Nội - 2026**

---

# Tóm tắt

Biểu diễn đồ thị tri thức bằng bộ ba nhị phân $(h, r, t)$ làm mất ngữ cảnh khi mô tả các sự kiện thực tế có nhiều thực thể cùng tham gia (trên Freebase, hơn một phần ba thực thể và hơn $61\%$ sự kiện có bản chất đa nguyên). Báo cáo hệ thống hóa tiến trình phát triển của bài toán dự đoán liên kết trên đồ thị tri thức đa nguyên giai đoạn 2020-2026, đồng thời thực nghiệm có kiểm soát nhằm lượng hóa đóng góp của ngữ cảnh nội bộ từng sự kiện (*Local*) so với ngữ cảnh toàn đồ thị (*Global*).

Trên khung phân loại của Wei et al. (EMNLP 2025), báo cáo đối chiếu ba dạng hình thức hóa, ba trường phái phương pháp và phân tích năm công trình mạng nơ-ron tiêu biểu dọc theo ba trục: cân bằng ngữ cảnh cục bộ - toàn đồ thị ở thế giới đóng (`HINGE`, `StarE`, `GRAN`), dự đoán quy nạp thế giới mở cho cả thực thể và vai trò mới (`MetaNIR`), và thống nhất năm loại đồ thị tri thức (gồm đồ thị bộ ba, bốn hình thái vượt bộ ba và dạng lai) trong kiến trúc phân tầng không mất mát (`UniHR`, AAAI 2026). Cả năm kiến trúc được truy vết trên cùng chuỗi sự kiện Albert Einstein để làm rõ vai trò và điểm đánh đổi của từng mô-đun.

Về thực nghiệm, báo cáo xác lập bốn ranh giới cấm ghép chéo số liệu giữa các công bố gốc, rồi tự triển khai thuần PyTorch kiểm chứng trên tập sạch `WD50K(100)` ($100\%$ có thuộc tính bổ nghĩa) và ba tập quy nạp (`JF-Ext`, `Wiki-Ext`, `WD-Ext`). Trên `WD50K(100)` nguyên bản, kiến trúc thuần cục bộ $12$ tầng `GRAN` đạt Mean Reciprocal Rank (MRR) lọc nghiêm ngặt $64{,}02\%$ (chủ thể/tân ngữ) và $68{,}90\%$ (toàn thực thể), nhỉnh hơn `UniHR` ($63{,}36\%$ và $67{,}80\%$); cả hai đều vượt ngưỡng bão hòa hai cặp bổ nghĩa của `StarE`, trong khi `UniHR` gọn hơn $2{,}77$ lần tham số và nhanh gần gấp đôi theo cấu hình chuẩn từng bài. Khi rút bỏ toàn bộ thuộc tính bổ nghĩa, bộ mã hóa toàn đồ thị giúp `UniHR` giữ MRR gấp $2{,}40$ lần bản tắt toàn cục ($8{,}17\%$ vs. $3{,}41\%$) và vượt `GRAN` ($7{,}62\%$); ngược lại, khi tráo sai một thuộc tính bổ nghĩa, `GRAN` kháng nhiễu tốt hơn rõ ($19{,}99\%$ vs. $12{,}63\%$). Ở thế giới mở, nhóm phát hiện lỗi khởi tạo bộ tối ưu trong mã nguồn đối chiếu gốc của `MetaNIR` (sửa lỗi giúp `GRAN` trên `WD-Ext` tăng từ $6{,}6\%$ lên $34{,}7\%$), ghi nhận mức giảm $15{,}5$-$37{,}4$ điểm Entity MRR khi chuyển từ $50$ ứng viên sang toàn từ điển, và chỉ ra hiệu ứng tách cực của mạng nơ-ron đồ thị (GNN) toàn cục: tăng $4{,}7$ lần Entity MRR ở bậc $n \ge 3$ của `WD-Ext`, nhưng đi kèm giảm Role MRR trên cả ba tập và giảm Entity MRR trên `Wiki-Ext` ($95{,}6\%$ sự kiện nhị phân). Từ đó, báo cáo đề xuất khung lựa chọn kiến trúc theo đặc trưng dữ liệu và hướng mở kết hợp biểu diễn phân tầng với chọn lọc động kênh nội sự kiện và liên sự kiện.

*Từ khóa:* Đồ thị tri thức đa nguyên, Đồ thị tri thức siêu quan hệ, Dự đoán liên kết, Học quy nạp, Ngữ cảnh cục bộ và toàn đồ thị, HINGE, StarE, GRAN, MetaNIR, UniHR.

---

# Danh mục các từ viết tắt và Quy ước ký hiệu

Do viết tắt `NKG` trong tài liệu 2025-2026 mang hai nghĩa khác nhau (Survey/MetaNIR chỉ *N-ary KG*, còn UniHR chỉ *Nested Factual KG*), báo cáo **không dùng viết tắt trần `NKG`** mà phân biệt tường minh tại Bảng 0.1. Quy ước ký hiệu toán học thống nhất đặt tại Bảng 0.3 (cố định $n$ là bậc sự kiện, $m$ là số cặp bổ nghĩa, $n = m + 2$; văn bản và bảng dùng dấu `.` hàng nghìn và dấu `,` thập phân).

*Bảng 0.1: Quy ước phân biệt các loại đồ thị tri thức xuyên suốt báo cáo.*

| Ký hiệu chuẩn | Tên tiếng Anh | Thuật ngữ tiếng Việt | Dạng sự kiện đặc trưng |
| :--- | :--- | :--- | :--- |
| **Triple KG** | Triple-based / Binary KG | Đồ thị tri thức nhị phân | $(h, r, t)$ |
| **N-ary KG** | N-ary Knowledge Graph | Đồ thị tri thức đa nguyên | Sự kiện chứa $n \ge 2$ thực thể |
| **HKG** | Hyper-Relational KG | Đồ thị tri thức siêu quan hệ | $((s, r, o), \mathcal{Q})$ với tập bổ nghĩa $\mathcal{Q}$ |
| **TKG** | Temporal KG | Đồ thị tri thức theo thời gian | $(h, r, t, [\tau_b, \tau_e])$ |
| **Nested KG** | Nested Factual KG | Đồ thị tri thức sự kiện lồng nhau | Nguyên tử $(h, r, t)$ và lồng $(F_i, \hat{r}, F_j)$ |
| **HTKG** | Hyper-Relational Temporal KG | Đồ thị siêu quan hệ có thời gian | Kết hợp đồng thời qualifiers và timestamps |

*Bảng 0.2: Danh mục các từ viết tắt sử dụng trong báo cáo.*

| Viết tắt | Tiếng Anh | Giải nghĩa ngắn |
| :--- | :--- | :--- |
| 50-Cand / Full-Vocab | 50 Candidates / Full-Vocabulary Ranking | Xếp hạng trên $50$ ứng viên âm ngẫu nhiên / toàn bộ từ điển có lọc |
| BCE / CNN / FCN / MLP | Binary Cross-Entropy / Conv / Fully Connected | Hàm mất mát entropy chéo nhị phân và các họ mạng nơ-ron cơ bản |
| CompGCN / GAT / GNN | Graph Neural Network variants | Mạng tích chập đồ thị hợp thành / chú ý đồ thị / mạng nơ-ron đồ thị |
| COO / CVT | Coordinate Format / Compound Value Type | Ma trận thưa dạng tọa độ / đỉnh sự kiện ảo trong Freebase |
| HiDR / HiSL | Hierarchical Data Rep. / Structure Learning | Biểu diễn phân tầng không mất mát và học cấu trúc hai tầng (`UniHR`) |
| ILP / ILPN / LP / LPN | (Inductive) Link Prediction (in N-ary KGs) | Dự đoán liên kết (quy nạp) trên đồ thị tri thức (đa nguyên) |
| KG / LLM / MP | Knowledge Graph / Large Language Model / Message Passing | Đồ thị tri thức / Mô hình ngôn ngữ lớn / Lan truyền thông điệp |
| MR / MRR | Mean Rank / Mean Reciprocal Rank | Thứ hạng trung bình / Trung bình nghịch đảo thứ hạng |
| RQ / S/O / S2C / SOTA | Research Question / Subject-Object / Star-to-Clique / State-of-the-Art | Câu hỏi nghiên cứu / Chủ thể-tân ngữ chính / Chuyển sao sang đầy đủ / Tốt nhất hiện thời |
| `u_ent` / `u_rel` / `u_both` | Unseen Entity / Role / Both | Ba nhóm truy vấn quy nạp: chỉ mới thực thể, chỉ mới vai trò, mới cả hai |
| VRAM | Video Random Access Memory | Bộ nhớ đồ họa GPU |

*Bảng 0.3: Quy ước ký hiệu toán học thống nhất xuyên suốt báo cáo.*

| Khái niệm | Ký hiệu thống nhất | Tương đương trong bài báo gốc |
| :--- | :---: | :--- |
| Bộ ba chính | $(s, r, o)$ hoặc $(h, r, t)$ | HINGE, Survey, UniHR: $(h, r, t)$; StarE, GRAN: $(s, r, o)$ |
| Tập cặp bổ nghĩa (*qualifiers*) | $\mathcal{Q} = \{(q_i, v_i)\}_{i=1}^{m}$ | HINGE: $(k_i, v_i)$; StarE: $(qr_i, qv_i)$; GRAN: $(a_i: v_i)$ |
| Số cặp bổ nghĩa và Bậc sự kiện | $m = \lvert \mathcal{Q} \rvert$, bậc $n = m + 2$ | Nhị phân: $m = 0, n = 2$; $4$-ary: $m = 2, n = 4$ |
| Token che khuyết / Vector nhúng | $\texttt{[MASK]}$; $\mathbf{h}_e, \mathbf{h}_r \in \mathbb{R}^d$ | GRAN: `?`; UniHR: `[M]`; HINGE dùng chiều $K$ |
| Phần tử đã thấy / chưa thấy (`MetaNIR`) | $(\hat{\mathcal{E}}, \tilde{\mathcal{E}})$, $(\hat{\mathcal{R}}, \tilde{\mathcal{R}})$; $m_k^z$ ($7$), $m_k^w$ ($9$) | Tập thực thể/vai trò theo episode; mẫu vị trí nội/liên sự kiện |
| Đồ thị phân tầng (`UniHR`) | $\mathcal{G}^{\text{HiDR}} = (\mathcal{V}^{\text{HiDR}}, \mathcal{R}^{\text{HiDR}}, \mathcal{F}^{\text{HiDR}})$ | $3$ lớp đỉnh ($\mathcal{V}_a, \mathcal{V}_r, \mathcal{V}_f$), $3$ lớp cạnh ($\mathcal{F}_a, \mathcal{F}_c, \mathcal{F}_n$) |

---

# Danh mục hình vẽ

- **Hình 1.1:** Hiện tượng mất ràng buộc ngữ nghĩa khi tách cặp sự kiện Albert Einstein thành bộ ba nhị phân.
- **Hình 2.1:** Ba dạng hình thức hóa (*Hyperedge*, *Role-Value Pair*, *Hyper-Relational*) trên sự kiện $F_1$.
- **Hình 2.2:** Cây phân loại phương pháp từ Survey Wei et al. (EMNLP 2025) và vùng mở rộng của `UniHR`.
- **Hình 2.3:** Bản đồ ba trục tiến hóa kết nối năm công trình trọng tâm (2020-2026).
- **Hình 3.1 - 3.5:** Sơ đồ kiến trúc gốc của `HINGE`, `StarE`, `GRAN`, `MetaNIR` và `UniHR`.
- **Hình 4.1:** Biến thiên MRR lọc nghiêm ngặt theo bậc sự kiện ($n = 3, 4, \ge 5$) trên `WD50K(100)`.
- **Hình 4.2:** Mức sụt giảm Entity MRR giữa `50-Cand` và `Full-Vocab` kèm phân rã $n = 2$ so với $n \ge 3$.
- **Hình 4.3:** Độ bền MRR của `UniHR-Full`, `UniHR-LocalOnly` và `GRAN-hete` dưới `Orig`, `Drop-1`, `Drop-All`, `Swap-1`.
- **Hình 4.4:** Tách cực Entity vs. Role khi tắt GNN toàn cục và đóng góp của kênh $m^z$ so với $m^w$.

---

# Mở đầu

## 1. Bối cảnh và Lý do chọn đề tài

Đồ thị tri thức (*Knowledge Graph - KG*) tổ chức tri thức thành mạng lưới thực thể và quan hệ, nhưng luôn thiếu khuyết trong thực tế nên cần bài toán dự đoán liên kết (*Link Prediction*) để suy luận các thành phần bị khuyết. Các mô hình thế hệ đầu chủ yếu xử lý đồ thị nhị phân dạng bộ ba $(h, r, t)$. Cấu trúc hai ngôi này làm mất ngữ cảnh quan trọng khi sự kiện thực tế gắn kèm nhiều điều kiện như bằng cấp, chuyên ngành, thời gian hay địa điểm. Ví dụ, nếu hạ cấp thông tin học vấn của Albert Einstein tại Đại học Zurich (Tiến sĩ Vật lý) và ETH Zurich (Cử nhân Toán học) thành các bộ ba rời rạc, hệ thống không còn phân biệt được bằng cấp nào thuộc trường nào.

Giai đoạn 2020-2026 chứng kiến sự phát triển nhanh của dự đoán liên kết trên đồ thị tri thức đa nguyên và siêu quan hệ, từ mạng tích chập cục bộ sang lan truyền toàn đồ thị, từ thế giới đóng sang quy nạp thế giới mở, và tiến tới hợp nhất nhiều hình thái đồ thị vượt bộ ba. Tuy nhiên, việc đọc từng công trình đơn lẻ vẫn bỏ ngỏ hai vấn đề thực chất: (i) các mô-đun kiến trúc qua từng thế hệ giải quyết chính xác lỗ hổng nào và tạo ra đánh đổi nào; và (ii) khi quy về cùng chuẩn đo, đóng góp thực của ngữ cảnh nội bộ từng sự kiện (*Local*) so với ngữ cảnh toàn đồ thị (*Global*) biến đổi ra sao.

## 2. Phạm vi nghiên cứu và Câu hỏi nghiên cứu

Báo cáo dùng khảo sát Wei et al. (EMNLP 2025) [1] làm khung phân loại tổng quan và tập trung phân tích năm công trình tiêu biểu tại các hội nghị quốc tế uy tín (WWW, EMNLP, ACL-IJCNLP Findings, COLING, AAAI): **HINGE** [2], **StarE** [3], **GRAN** [4], **MetaNIR** [5] và công trình hậu-khảo sát **UniHR** [6] (chi tiết chiến lược chọn ở Mục 1.3). Trên nền lý thuyết đó, nhóm thực nghiệm có kiểm soát cho hai câu hỏi nghiên cứu cốt lõi tại Bảng 0.4.

*Bảng 0.4: Tổng hợp hai câu hỏi nghiên cứu thực nghiệm cốt lõi của báo cáo.*

| Mã | Trọng tâm | Nội dung câu hỏi nghiên cứu |
| :--- | :--- | :--- |
| **RQ1** | Đối chiếu công bằng (*Transductive* & *Inductive*) | Khi loại bỏ khác biệt bộ lọc, tập ứng viên xếp hạng và lỗi triển khai gốc, tương quan độ chính xác, chi phí và khả năng xử lý bậc cao giữa `GRAN`, `UniHR` và `MetaNIR` thay đổi ra sao trên `WD50K(100)` và ba tập `-Ext`? |
| **RQ2** | Phân rã ngữ cảnh *Local* so với *Global* | Ngữ cảnh nội sự kiện (*Local*) và toàn đồ thị (*Global*) đóng góp bao nhiêu, và trong điều kiện nào (khuyết/nhiễu qualifier ở thế giới đóng, hay thực thể/vai trò mới ở thế giới mở) việc thiếu hoặc dùng sai một nguồn ngữ cảnh làm giảm hiệu năng? |

## 3. Mục tiêu và Bố cục của báo cáo

Báo cáo hướng tới ba mục tiêu: (1) chuẩn hóa thuật ngữ và truy vết cả năm kiến trúc trên cùng chuỗi sự kiện Albert Einstein để làm rõ cơ chế từng mô-đun; (2) xác lập bốn ranh giới tính khả so sánh và chạy thực nghiệm thuần PyTorch kiểm chứng `RQ1`, `RQ2` (kèm kiểm toán mã nguồn `MetaNIR` và sáu bài báo gốc); (3) đề xuất khung khuyến nghị lựa chọn kiến trúc cùng các hướng nghiên cứu mở.

Ngoài phần Mở đầu, báo cáo gồm năm chương bám sát bài trình bày học phần và hai phụ lục kỹ thuật: **Chương 1** đặt nền tảng bài toán và chiến lược chọn công trình; **Chương 2** tổng quan hướng nghiên cứu theo Survey EMNLP 2025 và định vị năm mô hình; **Chương 3** phân tích so sánh cơ chế năm phương pháp theo ba trục tiến hóa; **Chương 4** trình bày kiểm toán dữ liệu, thiết kế và kết quả thực nghiệm `RQ1`, `RQ2` cùng phản biện; **Chương 5** tổng hợp khung khuyến nghị, giới hạn và hướng mở; **Phụ lục A-B** lưu thông số triển khai, kiểm toán mã nguồn/PDF gốc và các bảng phân rã phụ.

---

# Chương 1. Giới thiệu và Tổng quan Bài toán

Các mô hình dự đoán liên kết thế hệ đầu giả định mọi sự kiện đều thu gọn được về bộ ba nhị phân $(h, r, t)$. Giả định này không khớp với cấu trúc dữ liệu của các kho tri thức hiện đại như Freebase hay Wikidata. Chương này thiết lập các định nghĩa hình thức của bài toán đa nguyên, dùng chuỗi sự kiện Albert Einstein phân tích nguyên nhân thất bại của các phép hạ cấp về bộ ba, và làm rõ chiến lược chọn sáu công trình nghiên cứu.

## 1.1. Bối cảnh Thực tế và Định nghĩa Hình thức Bài toán

### 1.1.1. Đồ thị tri thức đa nguyên và Bậc sự kiện

> **Định nghĩa 1.1 (Đồ thị tri thức nhị phân - Triple KG [1]).** Là tập hợp $\mathcal{G} = (\mathcal{E}, \mathcal{R}, \mathcal{F})$, trong đó mỗi sự kiện là bộ ba có thứ tự $(h, r, t) \in \mathcal{E} \times \mathcal{R} \times \mathcal{E}$ biểu thị quan hệ $r$ từ chủ thể $h$ tới tân ngữ $t$.

Biểu diễn bộ ba phù hợp cho các khẳng định đơn giản như `(Joe Biden, President_of, USA)`, nhưng phần lớn tri thức thực tế gắn kèm nhiều điều kiện ngữ cảnh (thời gian, địa điểm, bằng cấp, chuyên ngành). Trên **Freebase**, hơn một phần ba thực thể tham gia vào sự kiện có từ ba thực thể trở lên [7] và hơn $61\%$ tổng số sự kiện là sự kiện đa nguyên [13]. Trên **Wikidata**, mỗi khẳng định chuẩn gồm bộ ba chính đi kèm tập thuộc tính bổ nghĩa (*qualifiers*) [3].

> **Định nghĩa 1.2 (Đồ thị tri thức đa nguyên - N-ary KG và Bậc sự kiện [1]).** Là tập các sự kiện có thể liên kết từ hai thực thể trở lên ($n \ge 2$). Tổng số thực thể trong một sự kiện là **bậc sự kiện** (*arity*), ký hiệu $n$. Sự kiện có $n = 2$ là nhị phân, $n > 2$ là đa nguyên (*higher-arity*). Với sự kiện gồm bộ ba chính và $m$ cặp bổ nghĩa, luôn có $n = m + 2$.

### 1.1.2. Bài toán Dự đoán Liên kết (Link Prediction)

> **Định nghĩa 1.3 (Dự đoán liên kết trên N-ary KG [1, 4]).** Cho đồ thị tri thức đa nguyên đã quan sát và một sự kiện truy vấn khuyết đúng một thành phần (ký hiệu $\texttt{[MASK]}$ hoặc `?`), bài toán yêu cầu xếp hạng toàn bộ ứng viên hợp lệ trong $\mathcal{E}$ (hoặc $\mathcal{R}$) sao cho đáp án đúng đạt thứ hạng cao nhất.

Phạm vi dự đoán chia làm hai mức: **mức hẹp (`S/O`)** chỉ che khuyết chủ thể $s$ hoặc tân ngữ $o$ của bộ ba chính (như `StarE` [3]); và **mức đầy đủ** cho phép dự đoán mọi thực thể (`All-Entity`, gồm cả giá trị bổ nghĩa $v_i$) và mọi quan hệ/vai trò (`All-Relation` / *Role Prediction*, hỗ trợ ở `HINGE` [2], `GRAN` [4], `MetaNIR` [5], `UniHR` [6]).

- **Đầu vào minh họa:** Đồ thị đã quan sát và truy vấn $\big((\text{Einstein},\ \text{educated\_at},\ \texttt{[MASK]}),\ \{\text{degree}: \text{PhD},\ \text{major}: \text{Physics}\}\big)$.
- **Đầu ra kỳ vọng:** Danh sách xếp hạng các thực thể trong $\mathcal{E}$ đưa `University of Zurich` lên vị trí số $1$, xếp trên `ETH Zurich`.

## 1.2. Ví dụ Xuyên suốt và Hạn chế của Các Kỹ thuật Hạ cấp về Bộ ba

### 1.2.1. Chuỗi sự kiện xuyên suốt về Albert Einstein

Thay vì dùng các ví dụ rời rạc ở sáu bài báo gốc, toàn bộ báo cáo truy vết chung một chuỗi ba sự kiện về **Albert Einstein** (kế thừa từ Survey [1] và `StarE` [3]):

- **$F_1$ ($4$-ary, cốt lõi):** $\big((\text{Einstein},\ \text{educated\_at},\ \text{Uni. Zurich}),\ \{\text{degree}: \text{PhD},\ \text{major}: \text{Physics}\}\big)$.
- **$F_1'$ ($4$-ary, đối chiếu nhập nhằng):** $\big((\text{Einstein},\ \text{educated\_at},\ \text{ETH Zurich}),\ \{\text{degree}: \text{Bachelor},\ \text{major}: \text{Mathematics}\}\big)$.
- **$F_2$ ($4$-ary, liên sự kiện & thời gian):** $\big((\text{Einstein},\ \text{won},\ \text{Nobel Prize in Physics}),\ \{\text{time}: 1921,\ \text{place}: \text{Switzerland}\}\big)$.

![Hình 1.1: Minh họa thất thoát ngữ nghĩa khi hạ cấp hai sự kiện học vấn của Albert Einstein về dạng bộ ba nhị phân.](../figures/custom/FIG-01_einstein_running_example.png)
*Hình 1.1: So sánh cấu trúc biểu diễn siêu quan hệ và hiện tượng mất ràng buộc ngữ nghĩa khi tách cặp sự kiện $F_1, F_1'$ của Albert Einstein thành các bộ ba nhị phân độc lập.*

### 1.2.2. Vì sao bốn kỹ thuật hạ cấp về bộ ba thất bại?

Để tái sử dụng các mô hình bộ ba kinh điển (`TransE` [17], `DistMult`, `ComplEx`, `ConvE`), nhiều phương pháp sớm chuyển đổi sự kiện đa nguyên về bộ ba. Bảng 1.1 đối chiếu bốn kỹ thuật chuyển đổi phổ biến và bằng chứng hạn chế từ Survey [1] và `HINGE` [2].

*Bảng 1.1: Hạn chế của bốn chiến lược hạ cấp sự kiện đa nguyên về bộ ba nhị phân.*

| Kỹ thuật hạ cấp | Cách chuyển đổi từ $F_1, F_1'$ | Hạn chế bản chất | Bằng chứng từ tài liệu gốc |
| :--- | :--- | :--- | :--- |
| **Basic** | Chỉ giữ bộ ba chính, bỏ toàn bộ `degree`, `major`. | Mất ngữ cảnh phân biệt `PhD Physics` thuộc trường nào. | Trên `WD50K(100)`, bỏ qualifier làm `StarE` giảm từ $0{,}654$ xuống $0{,}380$ MRR; Hits@1 có qualifier ($0{,}588$) cao hơn cả Hits@10 khi bỏ ($0{,}584$) [3]. |
| **Star-to-Clique (S2C)** | Nối trực tiếp mọi cặp thực thể trong cùng sự kiện. | Phá vỡ đơn vị sự kiện; gộp $F_1, F_1'$ dễ suy diễn ghép chéo sai (`ETH Zurich` với `PhD`). | Survey [1, Phụ lục A] chỉ rõ gây nhiễu suy luận trên đồ thị dày. |
| **Relation Path** | Tạo quan hệ tổ hợp nhân tạo `(Einstein, educated_at_degree, PhD)`. | Tăng nhanh số quan hệ nhân tạo; mất ràng buộc ba chiều trường - bằng - ngành. | Trên `WikiPeople` [2, Bảng 2], giảm trung bình $9$ mô hình bộ ba $3{,}4\%$ (H/T) và $20{,}5\%$ (Rel) so với Basic. |
| **Reification cũ (CVT)** | Sinh đỉnh ảo $q_1$, xóa bộ ba gốc, thay bằng $5$ bộ ba qua $q_1$. | Kéo dài đường đi $h \to t$ thành $2$ bước; cấp vector nhúng riêng cho hàng trăm nghìn đỉnh ảo làm loãng tín hiệu. | Trên `WikiPeople`, giảm trung bình $2{,}2\%$ (H/T) và $5{,}7\%$ (Rel) so với Basic [2]. (`UniHR` [6] khắc phục điểm này ở Chương 3.) |

Bên cạnh đó, hướng **biểu diễn đa nguyên phẳng** (*flat n-ary*) đặt mọi cặp vai trò - giá trị ngang hàng và xóa bộ ba chính. Phép kiểm định giả thuyết của `HINGE` [2, Mục 4.2] trên chín mô hình nền chứng minh giữ bộ ba chính (*Basic*) vượt rút ngẫu nhiên một bộ ba từ biểu diễn phẳng (*Null Model*) trung bình **$+77{,}5\%$** (H/T) và **$+58{,}3\%$** (Rel) trên `WikiPeople`, cùng **$+125{,}2\%$** (H/T) và **$+114{,}9\%$** (Rel) trên `JF17K` (t-test một phía, $p \ll 0{,}01$).

## 1.3. Ba Bài toán con Cốt lõi và Chiến lược Lựa chọn Công trình

Từ các giới hạn trên, dự đoán liên kết đa nguyên xoay quanh ba thách thức chính:
1. **Bậc biến thiên và cân bằng ngữ cảnh (`Local` vs. `Global`):** Xử lý số cặp bổ nghĩa $m$ biến thiên rộng ($n = 2$-$67$ trên `WD50K`), vừa bắt tương tác chi tiết trong sự kiện vừa khai thác lân cận đa bước trên toàn đồ thị với chi phí hợp lý.
2. **Tổng quát hóa thế giới mở (`Transductive` vs. `Inductive`):** Suy luận khi đồ thị mới xuất hiện thực thể chưa thấy (*unseen entities*) và vai trò chưa thấy (*unseen roles*) mà không có văn bản mô tả.
3. **Thống nhất đa lược đồ vượt bộ ba (`Single-schema` vs. `Unified`):** Kết hợp chung `HKG`, `TKG`, `Nested KG` và `HTKG` thay vì xây kiến trúc biệt lập cho từng loại.

Nhóm chọn **một bài khảo sát chuẩn** làm khung phân loại kết hợp **năm công trình kỹ thuật** tại các hội nghị quốc tế uy tín đại diện trực tiếp cho ba thách thức này (Bảng 1.2). Các công trình có quan hệ kế thừa và đối chứng trực tiếp: `StarE` phản biện dữ liệu từ `HINGE`; `GRAN` đối chiếu cả `HINGE` và `StarE`; `MetaNIR` kế thừa trực tiếp `GRAN` làm bộ chấm điểm; `UniHR` đối chiếu `StarE` và `GRAN` dưới chuẩn lọc nghiêm ngặt.

*Bảng 1.2: Danh mục sáu công trình nghiên cứu và mạch nối nhân quả xuyên suốt báo cáo.*

| Vai trò | Công trình (Hội nghị, Năm) | Bài toán trọng tâm | Điểm nối nhân quả sang bước tiếp theo |
| :--- | :--- | :--- | :--- |
| **Khung tổng quan** | **Survey** - Wei et al. (EMNLP 2025) [1] | Hệ thống hóa $3$ hình thức hóa, $3$ trường phái và kịch bản đặc biệt. | Xác lập cơ sở tập trung vào nhánh Mạng nơ-ron. |
| **Trục 1A** | **HINGE** - Rosso et al. (WWW 2020) [2] | Bảo toàn bộ ba chính bằng 2D CNN cục bộ ($3\times 3$, $5\times 3$). | Tách rời qualifiers, thiếu ngữ cảnh toàn cục, 1-1 scoring chậm. |
| **Trục 1B** | **StarE** - Galkin et al. (EMNLP 2020) [3] | GNN toàn đồ thị cho HKG; phát hiện rò rỉ `JF17K`, tạo `WD50K`. | GNN nặng, bão hòa sau $2$ qualifiers, decoder phẳng, chỉ dự đoán `S/O`. |
| **Trục 1C** | **GRAN** - Wang et al. (ACL Findings 2021) [4] | Đồ thị sự kiện $4$ loại cạnh + Edge-biased Attention; nhanh $9$-$10\times$ `StarE`. | Thiếu ngữ cảnh liên sự kiện (-> `UniHR`) và thế giới đóng (-> `MetaNIR`). |
| **Trục 2** | **MetaNIR** - Wei et al. (COLING 2025) [5] | Quy nạp cả *unseen entity* và *unseen role* bằng Đồ thị Vai trò $16$ mẫu + `GRAN`. | Giới hạn N-ary KG tĩnh và đánh giá `50-Cand`. |
| **Trục 3** | **UniHR** - Liu et al. (AAAI 2026, hậu-khảo sát) [6] | `HiDR` không mất mát + `HiSL` $2$ tầng thống nhất $5$ loại KG (`Triple` + $4$ hình thái vượt bộ ba và `Hybrid`). | Cân bằng gọn `Local + Global` và đa lược đồ, song vẫn thuộc thế giới đóng. |

---

# Chương 2. Tổng quan Các Hướng Nghiên cứu

Dựa trên công trình khảo sát Wei et al. (EMNLP 2025) [1] - tổng hợp gần $50$ phương pháp và hơn $10$ bộ dữ liệu - kết hợp góc nhìn hậu-khảo sát của `UniHR` (AAAI 2026) [6], chương này đối chiếu ba dạng hình thức hóa sự kiện, so sánh ba trường phái thuật toán lớn và định vị năm công trình trọng tâm dọc theo ba trục tiến hóa.

## 2.1. Ba Dạng Hình thức hóa và Phân loại Đồ thị Vượt Bộ ba

Một sự kiện đa nguyên có thể được mã hóa theo ba cách tiếp cận chính [1], quy định trực tiếp việc mô hình có phân biệt bộ ba chính với bổ ngữ phụ và có tiếp nhận bậc $n$ biến thiên hay không (Hình 2.1 và Bảng 2.1).

![Hình 2.1: Đối chiếu ba dạng hình thức hóa sự kiện đa nguyên trên cùng sự kiện F1 của Albert Einstein.](../figures/custom/FIG-02_three_formalizations.png)
*Hình 2.1: Minh họa ba dạng hình thức hóa (*Hyperedge*, *Role-Value Pair*, *Hyper-Relational*) trên cùng sự kiện $F_1$ về học vấn của Albert Einstein.*

*Bảng 2.1: So sánh cấu trúc, ưu điểm và hạn chế của ba dạng hình thức hóa sự kiện đa nguyên (tổng hợp từ [1, Mục 2.2 & Bảng 6]).*

| Dạng hình thức hóa | Ký hiệu tổng quát | Truy vết $F_1$ (học vấn) và $F_2$ (Nobel) | Ưu điểm chính | Hạn chế bản chất |
| :--- | :--- | :--- | :--- | :--- |
| **1. Hyperedge** [7] | $(H, e_1, \dots, e_n)$ | $F_1$: `(educated_with_degree_major, Einstein, Uni. Zurich, PhD, Physics)`<br>$F_2$: `(awarded_with_time_place, Einstein, Nobel Prize, 1921, Switzerland)` | Kết nối trực tiếp toàn bộ thực thể; rút gọn về bộ ba khi $n = 2$. | Khóa cứng thứ tự và số lượng thực thể theo $H$; thêm thuộc tính phải tạo $H'$ mới. |
| **2. Role-Value Pair** [8] | $\{r_i : v_i\}_{i=1}^{n}$ | $F_1$: `{person: Einstein, institution: Uni. Zurich, degree: PhD, major: Physics}`<br>$F_2$: `{winner: Einstein, award: Nobel Prize, time: 1921, place: Switzerland}` | Không thứ tự; số cặp linh hoạt; phù hợp sự kiện đối xứng và quy nạp vai trò (`MetaNIR`). | Xem mọi vai trò bình đẳng, mất phân biệt bộ ba chính - phụ. |
| **3. Hyper-Relational** [2, 3] | $((h, r, t), \{q_i : v_i\}_{i=1}^{m})$ | $F_1$: `((Einstein, educated_at, Uni. Zurich), {degree: PhD, major: Physics})`<br>$F_2$: `((Einstein, won, Nobel Prize), {time: 1921, place: Switzerland})` | Bảo toàn xương sống bộ ba chính; gắn qualifier tùy ý; tương thích Wikidata (chuẩn phổ biến nhất hiện nay). | Kém tự nhiên khi sự kiện không có cặp chủ thể - tân ngữ trung tâm rõ ràng. |

Bên cạnh đồ thị bộ ba truyền thống (`Triple KG`), góc nhìn hậu-khảo sát của `UniHR` [6] phân biệt bốn hình thái vượt bộ ba cùng tồn tại trong thực tế: **siêu quan hệ (`HKG`)** gắn cặp bổ nghĩa rời rạc (`WikiPeople`, `WD50K`); **theo thời gian (`TKG`)** gắn khoảng thời gian liên tục $[\tau_b, \tau_e]$ (`wikidata12k`); **siêu quan hệ có thời gian (`HTKG`)** kết hợp cả hai (`WiKi-hy`, `YAGO-hy`); và **sự kiện lồng nhau (`Nested KG`)** gồm quan hệ bậc hai nối hai sự kiện nguyên tử (`FBH`, `FBHE`, `DBHE`). Khi gộp các đồ thị cùng miền chia sẻ thực thể tạo thành **đồ thị lai (`Hybrid KG`)** như `wikimix`. Tổng cộng, không gian bài toán bao trùm năm loại đồ thị tri thức cùng dạng lai `Hybrid KG`.

## 2.2. Ba Trường phái Phương pháp theo Survey EMNLP 2025

Survey [1] phân nhóm toàn bộ phương pháp dự đoán liên kết N-ary KG thành **ba trường phái** dựa trên cơ chế toán học (Hình 2.2).

![Hình 2.2: Cây phân loại ba trường phái phương pháp từ Survey Wei et al. (EMNLP 2025) và định vị năm công trình trọng tâm.](../figures/custom/FIG-02b_taxonomy_tree.png)
*Hình 2.2: Cây phân loại gần $50$ phương pháp dự đoán liên kết trên N-ary KG theo Survey Wei et al. (EMNLP 2025) [1] và vùng mở rộng hậu-khảo sát của `UniHR` [6]. Lưu ý: `Hyper-Relational` chi phối Trục 1 (`HINGE`, `StarE`, `GRAN`), còn `MetaNIR` dùng `Role-Value Pair` và `UniHR` dùng `HiDR` (Bảng 2.4).*

1. **Ánh xạ Không gian (*Spatial Mapping-based*):** Mở rộng tư tưởng dịch chuyển hình học của `TransE` [17] sang không gian Euclid (`m-TransH` [7], `RAE` [9], `RETA`), Hyperbolic (`HYPER2`, `PolygonE`), hoặc không gian hộp phức (`ShrinkE` [10] dùng từng qualifier thu hẹp vùng nghiệm của bộ ba chính). Nhóm này ít tham số và nhanh, nhưng ràng buộc hình học cố định có năng lực biểu diễn yếu; trừ `ShrinkE`, kết quả dự đoán thấp nhất nên Survey [1] chỉ khuyến nghị khi ưu tiên tốc độ tuyệt đối.
2. **Phân rã Tensor (*Tensor Decomposition-based*):** Xem N-ary KG như tensor bậc cao cần hoàn thiện, tiêu biểu là `HSimplE`, `HypE` [13], `GETD` [14] và `S2S` [15]. Nhóm này có nền tảng đại số chặt và khả năng diễn giải cấu trúc tốt, nhưng chi phí tăng nhanh theo bậc $n$; nhiều mô hình như `GETD` khóa cứng bậc cố định nên phải tách riêng dữ liệu (`JF17K-3`, `JF17K-4`), gây thưa dữ liệu và khó mở rộng lên `WD50K` [1, 3, 4].
3. **Mạng Nơ-ron (*Neural Network-based*):** Học trực tiếp tương tác phi tuyến bậc cao, chia thành bốn nhánh con: **FCN** (`NaLP` [8], `NeuInfer` [11]); **CNN** (**HINGE** [2], `RAM`, `HyConvE`); **Transformer** (**GRAN** [4], `HyNT`, `NYLON`); và **GNN** gồm kịch bản tổng quát (**StarE** [3], `HAHE` [12], `QUAD`, `DHGE`) cùng ba kịch bản đặc biệt là **Inductive** (`QBLP`, **MetaNIR** [5], `HART`), **Few-shot** (`HANCL`, `MetaRH`) và **Temporal** (`NE-Net`, `HypeTKG`).

Bảng 2.2 đối chiếu ưu nhược điểm và độ phức tạp lý thuyết của ba trường phái, còn Bảng 2.3 tổng hợp kết quả đối chuẩn từ Survey [1, Bảng 4].

*Bảng 2.2: Đối chiếu kỹ thuật và độ phức tạp ba trường phái ($n_e$: thực thể, $n_r$: vai trò, $n_a$: bậc tối đa, $d$: chiều nhúng; nguồn [1, Bảng 1-2]).*

| Trường phái | Ưu điểm nổi bật | Nhược điểm cốt lõi | Độ phức tạp tiêu biểu (Không gian / Thời gian) |
| :--- | :--- | :--- | :--- |
| **Spatial Mapping** | Tham số ít nhất, huấn luyện nhanh. | Biểu diễn tương tác bậc cao yếu; điểm số thấp nhất. | `m-TransH`: $O(n_e d + 2 n_r d)$ / $O(d)$; `RAE`: / $O(d^2)$ |
| **Tensor Decomposition** | Nền tảng đại số chặt, diễn giải cấu trúc tốt. | Chi phí tăng theo bậc $n$; nhiều mô hình cố định bậc. | `HypE`: $O(n_e d + n_r d)$ / $O(d^2)$; `S2S`: / $O(d)$ |
| **Neural Networks** | **Độ chính xác cao nhất trên các benchmark**; linh hoạt bậc $n$, dễ mở rộng quy nạp & đa lược đồ. | Tốn dữ liệu và thời gian huấn luyện hơn; tính diễn giải hộp đen thấp. | `HINGE`, `GRAN`, `HAHE`: $O(n_e d + n_r n_a d)$ / $O(d^2)$ |

*Bảng 2.3: Đối chiếu định lượng ba trường phái trên ba bộ dữ liệu tổng quát (nguồn [1, Bảng 4]; dấu `-` chỉ bài gốc không đánh giá).*

| Trường phái | Phương pháp | `JF17K` (MRR / Hits@1) | `WikiPeople` (MRR / Hits@1) | `WD50K` (MRR / Hits@1) |
| :--- | :--- | :---: | :---: | :---: |
| Spatial Mapping | `m-TransH` / `RAE` | `0,102 / 0,069` ; `0,310 / 0,219` | `-` ; `0,172 / 0,102` | `-` |
| Tensor Decomposition | `HypE` / `S2S` | `0,494 / 0,408` ; `0,528 / 0,457` | `0,292 / 0,162` ; `0,372 / 0,277` | `-` |
| Neural Network | `HINGE` (CNN) / `NeuInfer` (FCN) | `0,473 / 0,397` ; `0,517 / 0,436` | `0,333 / 0,259` ; `0,350 / 0,282` | `-` ; `0,232 / 0,164` |
| Neural Network | `GRAN` (Trf) / **`HAHE`** (GNN) | `0,656 / 0,582` ; **`0,668 / 0,597`** | `0,479 / 0,410` ; **`0,495 / 0,420`** | `0,309 / 0,240` ; **`0,402 / 0,327`** |

Số liệu Bảng 2.3 giải thích căn cứ tập trung vào nhánh Mạng nơ-ron: nhóm Transformer và GNN dẫn xa đại diện mạnh nhất của Spatial Mapping (`RAE`: `0,310`) và Tensor Decomposition (`S2S`: `0,528`) trên `JF17K`, đồng thời là nhánh duy nhất mở rộng hiệu quả sang tập sạch `WD50K`, bài toán quy nạp và hợp nhất đa lược đồ.

## 2.3. Định vị Năm Công trình Trọng tâm theo Ba Trục Tiến hóa

Đặt năm công trình lên cây phân loại cho thấy một lộ trình tiến hóa liên hoàn dọc ba trục (Hình 2.3 và Bảng 2.4): **Trục 1** cân bằng `Local` và `Global` ở thế giới đóng (`HINGE` -> `StarE` -> `GRAN`); **Trục 2** mở rộng sang thế giới mở không cần văn bản (`MetaNIR`, kế thừa bộ chấm điểm `GRAN`); và **Trục 3** thống nhất năm loại KG cùng dạng lai trong công trình hậu-khảo sát `UniHR` (vắng mặt trong Survey EMNLP 2025).

![Hình 2.3: Bản đồ ba trục tiến hóa kết nối năm công trình trọng tâm giai đoạn 2020-2026.](../figures/custom/FIG-03_three_axis_roadmap.png)
*Hình 2.3: Mạch tiến hóa nhân quả dọc theo ba trục thiết kế: (1) Ngữ cảnh cục bộ so với toàn đồ thị trên biểu diễn siêu quan hệ (`HINGE`, `StarE`, `GRAN`); (2) Thế giới đóng sang quy nạp thế giới mở trên biểu diễn cặp vai trò - giá trị (`MetaNIR`); (3) Lược đồ đơn lẻ sang biểu diễn phân tầng thống nhất `HiDR` (`UniHR`).*

*Bảng 2.4: Ánh xạ vị trí năm công trình trọng tâm trên khung phân loại Survey EMNLP 2025 và vùng mở rộng hậu-khảo sát.*

| Công trình | Vị trí trên cây Survey EMNLP 2025 | Hình thức hóa đầu vào | Chế độ thế giới | Phạm vi loại KG |
| :--- | :--- | :--- | :---: | :--- |
| **HINGE** (2020) | Neural / CNN (Mục 3.3.2) | Hyper-Relational | Transductive | HKG |
| **StarE** (2020) | Neural / GNN - General (Mục 3.3.4) | Hyper-Relational | Transductive | HKG |
| **GRAN** (2021) | Neural / Transformer (Mục 3.3.3) | Hyper-Relational | Transductive | HKG |
| **MetaNIR** (2025) | Neural / GNN - Special Inductive (Mục 3.4.2) | Role-Value Pair | **Inductive** | N-ary KG |
| **UniHR** (2026) | *Hậu-khảo sát* (Unified Hierarchical GNN + Trf) | Biểu diễn phân tầng HiDR | Transductive | **Triple, HKG, TKG, HTKG, Nested, Hybrid** |

---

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

---

# Chương 4. Thiết kế và Kết quả Thực nghiệm

Các giả thuyết đánh đổi ở cuối Chương 3 cần được kiểm chứng dưới cùng chuẩn đo do chất lượng dữ liệu và giao thức đánh giá giữa sáu bài báo gốc không đồng nhất. Chương này kiểm toán các bộ dữ liệu kiểm chuẩn, xác lập bốn ranh giới tính khả so sánh, trình bày thiết kế thực nghiệm có kiểm soát cho `RQ1` và `RQ2`, rồi phân tích kết quả tự chạy trong tương quan với sáu công bố gốc.

## 4.1. Bộ dữ liệu và Kiểm toán Chất lượng Dữ liệu

Đánh giá dự đoán liên kết đa nguyên dựa trên ba nhóm tập dữ liệu tương ứng ba trục: siêu quan hệ thế giới đóng (`JF17K`, `WikiPeople`, `WikiPeople-`, `WD50K` và biến thể $33/66/100$), quy nạp thế giới mở (`JF-Ext`, `Wiki-Ext`, `WD-Ext`), và đa lược đồ vượt bộ ba của `UniHR` (`FBH/FBHE/DBHE`, `wikidata12k`, `WiKi-hy/YAGO-hy`, `wikimix`). Bảng 4.1 tổng hợp các thông số đã kiểm chứng từ nguồn gốc.

*Bảng 4.1: Thống kê tổng hợp các bộ dữ liệu kiểm chuẩn sử dụng trong sáu công trình gốc và thực nghiệm của nhóm.*

| Loại KG | Bộ dữ liệu | Thực thể | Quan hệ / Vai trò | Sự kiện (Train / Valid / Test) | Bậc ($n$) | Tỷ lệ đa nguyên |
| :--- | :--- | ---: | ---: | :--- | :---: | :---: |
| **HKG (Cũ)** | `JF17K` [3, 4] | 28.645 | 322 / 501* | 100.947 (76.379 / - / 24.568) | 2-6 | 45,9% (Test: 57,6%) |
| **HKG (Cũ)** | `WikiPeople` / `WikiPeople-` [3, 4, 6] | 47.765 / 34.825* | 193 / 178* | 382.229 / 369.866 | 2-9 / 2-7 | 11,6% / **2,6%** |
| **HKG (Sạch)** | `WD50K` / `WD50K(33)` / `(66)` [3] | 47.156 / 38.124 / 27.347 | 532 / 475 / 494 | 236.507 / 102.107 / 49.167 | 2-67 | 13,6% / 31,2% / 64,5% |
| **HKG (Sạch)** | **`WD50K(100)`** [3] | 18.792 | 279 | 31.314 (22.738 / 3.279 / 5.297) | 2-67 | **100,0%** |
| **Inductive** | `JF-Ext` [5] | $618^{tr}$ / $1.854^{te}$ (94,5% mới) | $92^{tr}$ / $359^{te}$ (82,5% mới) | Train 3.305; Sup 2.708; Que 1.283 (650**) | $\ge 2$ | Train 54,0%; Que 21,0% (19,1%**) |
| **Inductive** | `Wiki-Ext` [5] | $835^{tr}$ / $1.576^{te}$ (94,5% mới) | $91^{tr}$ / $146^{te}$ (51,4% mới) | Train 3.905; Sup 2.974; Que 4.733 (886**) | $\ge 2$ | Train 2,1%; Que 2,9% (4,4%**) |
| **Inductive** | `WD-Ext` [5] | $1.042^{tr}$ / $1.183^{te}$ (93,0% mới) | $178^{tr}$ / $340^{te}$ (56,5% mới) | Train 5.112; Sup 1.802; Que 3.053 (876**) | $\ge 2$ | Train 1,0%; Que 2,0% (6,6%**) |
| **Nested / TKG / HTKG / Hybrid** | `FBH, FBHE, DBHE` / `wikidata12k` / `WiKi-hy, YAGO-hy` / `wikimix` [6] | 12.440-43.832 | 24-237 | 40.621-409.566 | 2-8 | HTKG: 9,6% & 7,0%; `wikimix` chia sẻ 3.546 thực thể |

*\*Ghi chú:* `JF17K` có $322$ quan hệ theo `HINGE`/`StarE` và $501$ theo `GRAN`; `WikiPeople-` dùng số liệu `GRAN`/`UniHR` ($34.825 / 178$; `StarE` ghi $34.839 / 375$).  
*\*\*Ghi chú cỡ mẫu quy nạp:* Bảng 1 của `MetaNIR` [5] báo cáo $1.283 / 4.733 / 3.053$ truy vấn tổng hợp, còn gói kiểm thử công bố chính thức của tác giả chứa $650 / 886 / 876$ sự kiện truy vấn (toàn bộ thực nghiệm quy nạp của nhóm đánh giá trên $100\%$ gói chính thức này).

**Kiểm toán chất lượng dữ liệu chỉ ra ba hạn chế cố hữu:**
1. **Rò rỉ bộ ba chính trên `JF17K`:** Khoảng **$44{,}5\%$ sự kiện kiểm thử** trùng bộ ba chính $(s, r, o)$ với tập huấn luyện [3, Mục 5 & Bảng 4]. Khi xóa rò rỉ, MRR của `StarE` giảm gần $20$ điểm (`0,574 -> 0,376`) và `Transformer (T)` giảm từ `0,534` xuống `0,334`.
2. **Tỷ lệ đa nguyên quá thấp trên `WikiPeople-`:** Sau lọc giá trị hằng (*literals*), chỉ còn **$2{,}6\%$ sự kiện** mang qualifier ($\sim 80\%$ chỉ có $1$ qualifier), giải thích vì sao `ConvE Basic` (`0,4781`) ngang `HINGE` (`0,4763`) trên `WikiPeople` [2, Bảng 2], trong khi trên `JF17K` ($57{,}6\%$ siêu quan hệ) `HINGE` vượt `ConvE Basic` trung bình $+41{,}45\%$ trên ba độ đo MRR, Hits@1, Hits@10 (riêng MRR $+40{,}72\%$).
3. **Độ thưa đa nguyên trên `Wiki-Ext` và `WD-Ext`:** Trong gói kiểm thử chính thức, `Wiki-Ext` chứa **$95{,}6\%$** và `WD-Ext` chứa **$93{,}4\%$ sự kiện nhị phân** (chỉ `JF-Ext` có $19{,}1\%$ đa nguyên), nên đánh giá trung bình tổng dễ che khuất kết quả thực ở bậc $n \ge 3$.

**Lựa chọn tập thực nghiệm:** Cho nhánh thế giới đóng, nhóm chọn **`WD50K(100)`** vì sạch rò rỉ (nghịch đảo còn lại $< 4\%$) và có $100\%$ sự kiện mang qualifier. Sau lọc ngưỡng bậc tối đa $24$, tập huấn luyện gồm $22.735$ sự kiện (giảm $3$ ngoại lai so với $22.738$ gốc), tập kiểm định $3.279$ và tập kiểm thử giữ nguyên $5.297$ sự kiện ($10.594$ truy vấn `S/O`, $18.438$ truy vấn `All-Entity` trên $18.791$ thực thể, $278$ quan hệ). Nhánh thế giới mở chạy trên đầy đủ ba tập **`JF-Ext`**, **`Wiki-Ext`**, **`WD-Ext`**.

## 4.2. Độ đo, Bốn Ranh giới Khả so sánh và Thiết kế Thực nghiệm

Các mô hình đánh giá theo ba độ đo chuẩn trên tập truy vấn $Q$ dưới giao thức xếp hạng có lọc (*filtered ranking*, Bordes et al. [17]):
$$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}, \qquad \text{Hits@}K = \frac{|\{q \in Q : \text{rank}_q \le K\}|}{|Q|}, \qquad \text{MR} = \frac{1}{|Q|} \sum_{q \in Q} \text{rank}_q \tag{4.1}$$
*Quy ước thang đo:* trị số trích từ công bố gốc giữ thang $[0, 1]$ để dễ đối chiếu nguồn; kết quả tự chạy và so sánh tổng hợp quy đổi sang phần trăm (`%`).

Không thể ghép thẳng bảng điểm giữa sáu công bố gốc do tồn tại **bốn ranh giới đánh giá không tương đương** (Bảng 4.2).

*Bảng 4.2: Bốn ranh giới cấm ghép chéo số liệu trực tiếp giữa các bài báo.*

| Ranh giới | Hai chế độ không tương đương | Hệ quả nếu ghép chéo | Ví dụ kiểm chứng |
| :--- | :--- | :--- | :--- |
| **1. Bộ lọc (*Filtering*)** | Lọc nghiêm ngặt theo đủ $((h, r, ?), \mathcal{Q})$ vs. Lọc lỏng chỉ theo $(h, r, ?)$. | Lọc lỏng làm tăng giả MRR ngay trên cùng trọng số. | `StarE` trên `WD50K`: [3] lọc lỏng `0,349`, còn [6] (lọc nghiêm ngặt theo `HyperSAT` [18]) chỉ `0,309`. |
| **2. Tập ứng viên** | Toàn từ điển (`Full-Vocab`) vs. $50$ ứng viên âm (`50-Cand`). | Xếp hạng trong $51$ ứng viên dễ hơn nhiều so với toàn từ điển. | `MetaNIR` `0,582` (`50-Cand`) không so trực tiếp với `UniHR` `0,348` (`Full-Vocab`). |
| **3. Vị trí dự đoán** | Chủ thể/Tân ngữ chính (`S/O`) vs. Toàn thực thể (`All-Entity`). | Dự đoán giá trị bổ nghĩa dễ hơn `S/O`. | `UniHR` trên `WD50K`: `S/O` `0,348` vs. `All-Entity` `0,382` (`+3,4` điểm) [6]. |
| **4. Loại KG** | `HKG`, `TKG`, `HTKG` vs. `Nested KG`. | Không gian ứng viên và ràng buộc cấu trúc khác nhau. | `UniHR`: `0,946` trên Nested `FBH` nhưng `0,348` trên `WD50K`. |

**Thiết kế thực nghiệm có kiểm soát (thuần PyTorch, 0 lỗi kiểm toán nhất quán - chi tiết phần cứng và siêu tham số tại Phụ lục A):**
- **Nhóm `RQ1` (So sánh công bằng):** Ở thế giới đóng (`WD50K(100)`), nhóm huấn luyện mới **`GRAN-hete`** ($12$L, $d=256$) và **`UniHR`** ($2$G+$2$L, $d=200$) - hai mô hình chưa từng đặt cạnh nhau trên tập này - đánh giá trên cùng trọng số theo cả lọc nghiêm ngặt lẫn lọc lỏng tương đương `StarE`, kèm phân rã theo bậc ($n=3, 4, \ge 5$) và đặt cạnh chuẩn `HINGE`/`StarE` từ [3, Bảng 3]. Ở thế giới mở (`JF-Ext`, `Wiki-Ext`, `WD-Ext`), nhóm gắn mô-đun khởi tạo Đồ thị Vai trò phía trước `UniHR` ở hai chế độ (khởi tạo tĩnh che $0\%$ và huấn luyện che $30\%$). Nhóm cũng phát hiện **lỗi khởi tạo bộ tối ưu bỏ sót tham số giải mã** trong mã nguồn đối chiếu gốc của `MetaNIR` (Phụ lục B.1), sửa lỗi và chạy kiểm chứng `GRAN` khởi tạo tĩnh ($2$L, $d=128$) trên `WD-Ext`, báo cáo đồng thời `50-Cand` (TB $5$ lần) và `Full-Vocab`.
- **Nhóm `RQ2` (Cô lập `Local` vs. `Global`):** Ở thế giới đóng (`WD50K(100)`), nhóm huấn luyện thêm **`UniHR-LocalOnly`** ($0$G+$2$L) giữ nguyên $100\%$ bộ giải mã Transformer cục bộ $2$ tầng và siêu tham số của `UniHR-Full`, chỉ **tắt toàn bộ khối mã hóa đồ thị `HiSL` trên tập huấn luyện** ($2$ tầng `GATv2 + CompGCN`, $0$ tham số toàn cục). Trên các trọng số đã lưu, ba mô hình (`UniHR-Full`, `UniHR-LocalOnly`, `GRAN-hete`) đi qua ba phép kiểm thử áp lực lúc suy luận: **bỏ $1$ qualifier (`Drop-1`)**, **bỏ toàn bộ qualifier (`Drop-All`)** (kèm phân rã `unique` $1.307$ so với `multi` $9.287$ truy vấn trên cặp kiểm soát `Full vs LocalOnly` để loại nhiễu đa đáp án) và **tráo sai $1$ qualifier cùng miền (`Swap-1`)**. Ở thế giới mở, nhóm tách hai trục độc lập trên nền che $30\%$: bật/tắt khối mã hóa đồ thị toàn cục `HiSL` (`Full` vs. `LocalOnly`) và tách riêng **$7$ mẫu nội sự kiện (`mz-only`, Local)** với **$9$ mẫu liên sự kiện (`mw-only`, Global)**.

## 4.3. Kết quả Thực nghiệm `RQ1`: Đối chiếu Transductive và Inductive

### 4.3.1. Chế độ thế giới đóng trên `WD50K(100)`

*Bảng 4.3: Đối chiếu bốn mô hình thế giới đóng trên `WD50K(100)` (`Full-Vocab`, đơn vị `%`).*

| Mô hình | Nguồn | Tham số / Thời gian | Nghiêm ngặt `S/O` (MRR / H@1 / H@10) | Nghiêm ngặt `All-Ent` (MRR / H@1 / H@10) | Lọc lỏng* `S/O` (MRR / H@1 / H@10) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HINGE** | Công bố gốc [3, Bảng 3] | - | - | - | `49,2 / 41,7 / 63,6` |
| **StarE** | Công bố gốc [3, Bảng 3] | `5,0M` / ~5 giờ (V100) | - | *Không hỗ trợ* | `65,4 / 58,8 /` **`77,7`** |
| **GRAN-hete** *(12L, $d=256$)* | Thực nghiệm nhóm | `14,45M` / `499,9 phút` | **`64,02 / 58,19 / 74,90`** | **`68,90 / 63,50 / 78,78`** | **`66,44 / 60,96`** `/ 76,52` |
| **UniHR** *(2G+2L, $d=200$)* | Thực nghiệm nhóm | **`5,22M` / `261,0 phút`** | `63,36 / 57,67 / 73,70` | `67,80 / 62,38 / 77,43` | `66,13 /` **`61,06`** `/ 75,35` |

*\*Ghi chú:* Cột "Lọc lỏng" dùng chuẩn lọc lỏng vị trí thực thể tương đương `StarE` (Phụ lục A, Bảng A.2). Dự đoán quan hệ lọc nghiêm ngặt (All / Primary): `GRAN-hete` **`97,27%`** / `94,97%` vs. `UniHR` `90,69%` / `88,56%`; giá trị bổ nghĩa: `75,50%` vs. `73,80%`.

![Hình 4.1: Biến thiên MRR lọc nghiêm ngặt theo bậc sự kiện trên WD50K(100).](../figures/custom/FIG-04_1_arity_wd50k100.png)
*Hình 4.1: Biến thiên MRR lọc nghiêm ngặt theo bậc sự kiện ($n = 3, 4, \ge 5$) trên `WD50K(100)` của `GRAN-hete`, `UniHR-Full` và `UniHR-LocalOnly` (chi tiết số liệu tại Phụ lục B, Bảng B.4).*

Trên `WD50K(100)` đầy đủ qualifier (Bảng 4.3), `GRAN-hete` thuần cục bộ $12$ tầng nhỉnh hơn `UniHR` ở `S/O` (`64,02%` vs. `63,36%`), `All-Entity` (`68,90%` vs. `67,80%`) và dự đoán quan hệ (`97,27%` vs. `90,69%`). Đổi lại, theo **cấu hình chuẩn mặc định của từng công trình gốc** ($d=256$, `batch_size=512` của `GRAN` so với $d=200$, `batch_size=1024` của `UniHR`), `UniHR` gọn hơn $2{,}77\times$ tham số và nhanh gấp $1{,}92\times$ (lưu ý chênh lệch này phản ánh đồng thời cả kiến trúc lẫn siêu tham số chuẩn). Nới từ lọc nghiêm ngặt sang lọc lỏng trên cùng trọng số làm MRR tăng giả **`+2,42` điểm** (`GRAN-hete`) và **`+2,77` điểm** (`UniHR`), định lượng trực tiếp Ranh giới 1. Khi quy về cùng lọc lỏng với [3, Bảng 3], cả hai vượt `HINGE` (`49,2%`) và vượt `StarE` về MRR (`65,4%`) lẫn Hits@1 (`58,8%`), trong khi `StarE` giữ Hits@10 cao hơn (`77,7%`). Đồng thời, Hình 4.1 xác nhận cả hai tăng hơn $7$ điểm từ $n = 4$ ($\sim 70{,}4\%$) lên $n \ge 5$ (`77,82%` và `77,30%`, Hits@1 cùng `73,50%`), **phá vỡ ngưỡng bão hòa sau $2$ qualifiers** của `StarE` [3, Hình 4].

### 4.3.2. Chế độ thế giới mở trên `JF-Ext`, `Wiki-Ext` và `WD-Ext`

*Bảng 4.4: Đối chiếu các mô hình ở chế độ thế giới mở theo `50-Cand` (MRR `%`, TB $5$ lần; tách riêng vùng tham chiếu công bố gốc và thực nghiệm nhóm do chênh cỡ mẫu truy vấn).*

| Mô hình | Nguồn / Thiết lập | `JF-Ext` (Ent / Role) | `Wiki-Ext` (Ent / Role) | `WD-Ext` (Ent / Role) |
| :--- | :--- | :---: | :---: | :---: |
| *Tham chiếu công bố gốc (`1.283 / 4.733 / 3.053` truy vấn, [5, Bảng 2 & 7])* | | | | |
| **HINGE** / **StarE** *(+ khởi tạo)* | Công bố gốc [5] | `19,3/18,0` ; `18,1/27,4` | `7,1/12,3` ; `20,4/9,6` | `7,6/11,6` ; `7,9/19,1` |
| **GRAN** *(mã gốc có lỗi tối ưu)* | Công bố gốc [5] | `21,5 / 54,2` | `17,7 / 50,8` | `6,6 / 10,3` |
| **MetaNIR** *(COLING 2025, 10.000 episodes)* | Công bố gốc [5] | `71,6 / 59,7` | `59,1 / 85,7` | `58,2 / 65,0` |
| *Thực nghiệm nhóm trên lát cắt kiểm thử chính thức (`650 / 886 / 876` truy vấn)* | | | | |
| **GRAN** *(khởi tạo tĩnh, đã sửa lỗi)* | Thực nghiệm nhóm | - | - | `34,7 / 38,5` |
| **UniHR** *(khởi tạo tĩnh, che $0\%$)* | Thực nghiệm nhóm | `22,3 / 67,3` | **`51,9`** `/ 84,5` | `42,2 / 52,4` |
| **UniHR** *(khởi tạo huấn luyện, che $30\%$)* | Thực nghiệm nhóm | **`54,6 / 82,3`** | `41,9 /` **`90,4`** | **`54,7 / 70,7`** |

![Hình 4.2: So sánh mức sụt giảm Entity MRR giữa giao thức 50-Cand và Full-Vocab cùng phân rã theo bậc trên ba tập quy nạp.](../figures/custom/FIG-04_2_50cand_vs_fullvocab.png)
*Hình 4.2: (a) Sụt giảm Entity MRR $15{,}5$-$37{,}4$ điểm ($30{,}9$-$37{,}4$ ở nhóm `UniHR` huấn luyện) khi chuyển từ `50-Cand` sang `Full-Vocab`; (b) Phân hóa `Full-Vocab` giữa $n = 2$ và $n \ge 3$ (bảng số liệu đầy đủ tại Phụ lục B, Bảng B.5).*

Ba điểm chính rút ra từ Bảng 4.4 và Hình 4.2: (i) sau khi sửa lỗi bỏ sót tham số giải mã ở mã nguồn gốc `MetaNIR`, `GRAN` khởi tạo tĩnh ($2$L, $d=128$) trên `WD-Ext` đạt **`34,7% / 38,5%`** (so với mức tham chiếu lỗi `6,6% / 10,3%`), cho thấy khoảng cách thực tế với các mô hình nền hẹp hơn nhiều so với công bố gốc; (ii) bật che nhãn $30\%$ giúp `UniHR` tăng mạnh trên `JF-Ext` (`22,3% -> 54,6%` Ent) và `WD-Ext` (`42,2% -> 54,7%`) cùng Role MRR cao (`82,3% / 90,4% / 70,7%`), song đúng theo kỷ luật tính khả so sánh, báo cáo không kết luận thắng/thua trực tiếp giữa hai khối bảng do khác cỡ mẫu truy vấn và cơ chế meta-learning; (iii) chuyển từ `50-Cand` sang `Full-Vocab` làm Entity MRR rơi **$15{,}5$-$37{,}4$ điểm** (`30,9$-$37,4` ở `UniHR` huấn luyện), và riêng bậc $n \ge 3$ trên `WD-Ext` chỉ còn **`6,57%`** (`UniHR`) và **`0,59%`** (`GRAN`).

## 4.4. Kết quả Thực nghiệm `RQ2`: Bản chất Ngữ cảnh `Local` so với `Global`

### 4.4.1. Chế độ thế giới đóng trên `WD50K(100)`: Tắt `HiSL` và kiểm thử `Drop / Swap`

*Bảng 4.5: Kết quả tắt bộ mã hóa toàn cục `HiSL` và kiểm thử áp lực mất/nhiễu qualifier trên `WD50K(100)` ($10.594$ truy vấn `S/O`, `%`).*

| Mô hình | Điều kiện | Nghiêm ngặt MRR (H@1 / H@10) | Lọc lỏng* MRR (H@1 / H@10) | `Flip%` toàn tập / mẫu đúng gốc |
| :--- | :--- | :---: | :---: | :---: |
| **UniHR-Full** *(2G+2L; 5,22M)* | `Orig` | `63,36` (`57,67 / 73,70`) | `66,13` (`61,06 / 75,35`) | `0,00% / 0,00%` |
| | `Drop-1` / `Drop-All` | **`20,40`** / **`8,17`** (`3,56 / 17,87`) | **`25,90`** / **`11,51`** (`6,21 / 21,97`) | `81,33%` / `92,61%` (`94,71%`) |
| | `Swap-1` | `12,63` (`7,83 / 22,47`) | `14,83` (`9,95 / 24,72`) | `89,31% / 87,77%` |
| **UniHR-LocalOnly** *(0G+2L; 4,52M)* | `Orig` | `61,01` (`55,37 / 71,71`) | `63,33` (`58,08 / 73,19`) | `0,00% / 0,00%` |
| | `Drop-1` / `Drop-All` | `12,22` / `3,41` (`1,44 / 7,06`) | `14,31` / `4,20` (`2,05 / 8,33`) | `88,88%` / `96,41%` (`97,82%`) |
| | `Swap-1` | `9,87` (`5,78 / 18,21`) | `11,74` (`7,37 / 20,44`) | `91,88% / 90,90%` |
| **GRAN-hete** *(0G+12L; 14,45M)* | `Orig` | **`64,02`** (`58,19 / 74,90`) | **`66,44`** (`60,96 / 76,52`) | `0,00% / 0,00%` |
| | `Drop-1` / `Drop-All` | `20,12` / `7,62` (`4,03 / 14,44`) | `23,83` / `9,85` (`6,15 / 17,08`) | **`78,24%`** / **`90,61%`** (`93,69%`) |
| | `Swap-1` | **`19,99`** (`14,30 / 30,78`) | **`22,35`** (`16,72 / 33,07`) | **`80,01% / 77,26%`** |

*\*Ghi chú:* Lọc lỏng dùng chuẩn vị trí thực thể tương đương `StarE` (Phụ lục A, Bảng A.2). Phân rã chi tiết `Drop/Swap` theo từng bậc $n$ xem Hình 4.3(b) và Phụ lục B, Bảng B.4.

![Hình 4.3: Đối chiếu độ bền của UniHR-Full, UniHR-LocalOnly và GRAN-hete dưới các phép thử Drop và Swap trên WD50K(100).](../figures/custom/FIG-04_3_drop_swap_wd50k100.png)
*Hình 4.3: (a) So sánh bốn điều kiện `Orig`, `Drop-1`, `Drop-All`, `Swap-1` trên toàn tập `WD50K(100)`; (b) Phân rã cơ chế bù đắp trên `Drop-All` (`unique` vs. `multi` của cặp kiểm soát `Full vs LocalOnly`) và cơ chế kháng nhiễu trên `Swap-1` theo bậc $n = 4, \ge 5$.*

Hai phép can thiệp cho thấy sự đảo chiều rõ rệt giữa `Local` và `Global`. Khi **khuyết qualifier (`Drop`)**, bộ mã hóa toàn cục `HiSL` giúp `UniHR-Full` giữ MRR cao gấp **$1{,}67\times$** ở `Drop-1` (`20,40%` vs. `12,22%`) và **$2{,}40\times$** ở `Drop-All` (`8,17%` vs. `3,41%`; lọc lỏng $2{,}74\times$), đồng thời **đảo chiều vượt `GRAN-hete` $12$L** (`7,62%` ở `Drop-All`). Trên tập con `unique` ($1.307$ truy vấn vẫn có đúng $1$ đáp án sau khi bỏ hết qualifier, Hình 4.3b), `UniHR-Full` vẫn giữ `21,30%` so với `9,96%` của `LocalOnly` ($2{,}14\times$), loại trừ nhiễu đa đáp án và giải thích vì sao `UniHR` vượt `GRAN` trên `WD50K` đầy đủ ($86{,}4\%$ thiếu qualifier). Ngược lại, khi **nhiễu sai qualifier (`Swap-1`)**, `GRAN-hete` $12$L vượt xa `UniHR-Full` (`19,99%` vs. `12,63%`), trong đó riêng bậc $n = 4$ (`36,55%` vs. `18,28%`, `Flip%` giảm từ $86{,}32\%$ xuống $65{,}66\%$) đóng góp **$84{,}2\%$** tổng chênh lệch trọng số. Chiều sâu $12$ tầng chú ý phân biệt $4$ loại cạnh giúp `GRAN` tự kiểm chứng chéo để hạ trọng số cặp bị tráo sai, trong khi bộ giải mã $2$ tầng của `UniHR` dễ bị vector toàn cục của thực thể nhiễu kéo lệch.

### 4.4.2. Chế độ thế giới mở trên `JF-Ext`, `Wiki-Ext` và `WD-Ext`

Kiểm toán cấu trúc Đồ thị Vai trò trên tập hỗ trợ (chi tiết tại Phụ lục B, Bảng B.2) cho thấy dù kênh nội sự kiện $m^z$ chỉ chiếm $15{,}9\%$-$34{,}4\%$ tổng cạnh (`JF-Ext` $596/1.733$, `Wiki-Ext` $258/1.313$, `WD-Ext` $459/2.888$), nó giữ **$0{,}0\%$ vai trò mới bị cô lập** trên cả ba tập; ngược lại kênh liên sự kiện $m^w$ chiếm $65{,}6\%$-$84{,}1\%$ cạnh nhưng bỏ rơi $2{,}7\%$-$9{,}8\%$ vai trò mới bậc vào bằng $0$. Bảng 4.6 và Hình 4.4 tổng hợp kết quả bốn biến thể.

*Bảng 4.6: Phân rã `Local vs. Global` (bật/tắt `HiSL` toàn cục và tách kênh $m^z$ vs. $m^w$) trên ba tập quy nạp (MRR `%`).*

| Tập dữ liệu | Biến thể (`UniHR` che $30\%$) | `50-Cand` (Ent / Role / Total) | `Full-Vocab` (Ent / Role / Total) | `Full-Vocab` Ent ($n=2$ / $n \ge 3$) | `50-Cand` Role (`u_ent / u_rel / u_both`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`JF-Ext`** | `Full` *(2G+2L, $m^z+m^w$)* | `54,63 / 82,33 / 64,39` | `17,27 / 69,86 / 35,80` | `11,77 / 32,75` | `78,88 / - / 90,23` |
| | `LocalOnly` *(0G+2L, all)* | `55,54 /` **`93,10`** `/ 68,78` | `13,37 /` **`84,86`** `/ 38,56` | `9,37 / 24,63` | `93,62 / - /` **`91,92`** |
| | `mz-only` / `mw-only` *(2G+2L)* | `47,13/67,84` ; **`67,58`**`/71,13` | `14,60/60,41` ; **`32,34`**`/62,78` | `10,54/26,05` ; **`26,91/47,62`** | `87,75/-/22,28` ; **`94,40`**`/-/17,90` |
| **`Wiki-Ext`** | `Full` *(2G+2L, $m^z+m^w$)* | `41,87 / 90,44 / 58,32` | `10,96 / 77,63 / 33,54` | `11,17 / 8,03` | `91,91 /` **`100,0 / 81,50`** |
| | `LocalOnly` *(0G+2L, all)* | `56,43 /` **`92,22`** `/ 68,55` | `15,06 / 80,86 / 37,35` | `15,37 / 10,82` | `94,41 / 90,00 / 79,01` |
| | `mz-only` / `mw-only` *(2G+2L)* | **`64,51`**`/91,40` ; `52,31/85,17` | **`18,62/85,38`** ; `9,15/76,49` | **`18,48/20,59`** ; `8,80/14,03` | **`96,17`**`/51,67/62,92` ; `92,53/11,52/41,29` |
| **`WD-Ext`** | `Full` *(2G+2L, $m^z+m^w$)* | **`54,66`** `/ 70,67 /` **`60,12`** | **`19,48`** `/ 39,70 / 26,38` | **`20,91 / 6,57`** | `80,17 / 35,97 / 61,26` |
| | `LocalOnly` *(0G+2L, all)* | `48,15 /` **`77,50`** `/ 58,16` | `14,32 /` **`49,78 / 26,42`** | `15,75 / 1,39` | **`87,02 / 50,52 / 67,64`** |
| | `mz-only` / `mw-only` *(2G+2L)* | `46,26/59,92` ; `45,44/68,20` | `15,17/44,28` ; `15,67/41,29` | `16,46/3,52` ; `16,77/5,80` | `82,21/16,31/35,77` ; `80,17/31,21/55,97` |

*(Ghi chú: trên `JF-Ext` không có `u_rel`; trên `Wiki-Ext`, `u_rel` chỉ gồm $1$ sự kiện ứng với $10$ truy vấn thực thể [$2 \times 5$ lần lặp] và $5$ truy vấn vai trò nên chỉ ghi nhận. Bảng phân rã đầy đủ `Full-Vocab` theo `u_ent / u_rel / u_both` và `seen / new` nằm tại Phụ lục B, Bảng B.3 và B.6.)*

![Hình 4.4: Hiệu ứng tách cực Entity so với Role khi tắt GNN toàn cục và đóng góp bất đối xứng của kênh mz so với mw trên ba tập quy nạp.](../figures/custom/FIG-04_4_inductive_lg_mzmw.png)
*Hình 4.4: (a) Tách cực Thực thể so với Vai trò khi tắt tầng GNN toàn cục (`Full` vs. `LocalOnly`); (b) Đóng góp bất đối xứng giữa kênh nội sự kiện $m^z$ và liên sự kiện $m^w$ trên ba tập quy nạp.*

Ba phát hiện chính từ Bảng 4.6 và Hình 4.4:
1. **Tách cực `Entity` vs. `Role` khi bật GNN toàn cục:** Tắt khối `HiSL` toàn cục làm Role MRR tăng trên cả $3/3$ tập (`Full-Vocab`: `JF-Ext` `84,86%` vs. `69,86%`; `Wiki-Ext` `80,86%` vs. `77,63%`; `WD-Ext` `49,78%` vs. `39,70%`), tập trung ở nhóm vai trò đã thấy (Bảng B.3), gợi ý hiện tượng làm trơn quá mức (*over-smoothing*) hoặc nhiễu từ cạnh $m^w$. Ngược lại, ở dự đoán Thực thể trên tập khó `WD-Ext` ($40{,}4\%$ thuộc `u_both`), bật `HiSL` giúp `Full-Vocab` đạt `19,48%` vs. `14,32%`, riêng bậc $n \ge 3$ cao gấp **$4{,}7\times$** (`6,57%` vs. `1,39%`), `u_both` tăng gấp đôi (`11,00%` vs. `5,50%`, Bảng B.6) và thực thể mới gấp đôi (`10,87%` vs. `5,35%`, Bảng B.3).
2. **Nghịch lý `Wiki-Ext`:** Vì `Wiki-Ext` có $95{,}6\%$ bộ ba nhị phân và $80{,}4\%$ cạnh là $m^w$, cả `LocalOnly` (`56,43%`) lẫn `mz-only` (**`64,51%`** Ent `50-Cand`, `18,62%` Ent và `85,38%` Role `Full-Vocab`) đều vượt xa `UniHR-Full` (`41,87%`), chứng tỏ mật độ dày cạnh $m^w$ gây nhiễu nặng trên đồ thị gần như nhị phân.
3. **Bổ trợ bất đối xứng $m^z$ và $m^w$:** Trên `WD-Ext`, bỏ một trong hai kênh đều làm giảm điểm tổng $7$-$9$ điểm (`60,12% -> 50,92% / 53,20%`) và kéo `u_rel` `Full-Vocab` từ `4,92%` xuống `0,29%-0,31%` (Bảng B.6). Trên `JF-Ext`, giữ riêng $m^w$ đẩy Entity lên `67,58%` (`50-Cand`) / `32,34%` (`Full-Vocab`), nhưng mất $m^z$ làm `u_both` Role tụt từ `90,23%` xuống `17,90%` (và `mz-only` cũng tụt xuống `22,28%`). Vì vậy chế độ quy nạp cần chọn lọc động trọng số giữa $m^z$ và $m^w$ theo mật độ đa nguyên.

## 4.5. Đối chiếu với Công bố Gốc và Đánh giá Phản biện

*Bảng 4.7: Tổng hợp các kết quả mở rộng đã kiểm chứng từ sáu bài báo gốc (đa lược đồ, ablation và hiệu suất).*

| Nội dung đối chiếu | Bộ dữ liệu / Nhiệm vụ | Kết quả kiểm chứng từ công bố gốc | Ý nghĩa bổ sung |
| :--- | :--- | :--- | :--- |
| **Ablation cạnh (`GRAN` [4, Bảng 5])** | Giá trị $n > 2$: `JF17K` / `WikiPeople-` | `complete` (`0,705/0,665`) -> `homo` (`0,753/0,690`) -> **`hete`** (**`0,758/0,713`**) | Phân biệt $4$ loại cạnh cải thiện rõ dự đoán giá trị bậc cao. |
| **Ablation (`MetaNIR` [5, Bảng 4])** | `WD-Ext` Ent MRR (`50-Cand`) | Đầy đủ **`0,582`**; `-Meta` `0,449`; `-Role` `0,456`; **`-Update` `0,166`** | GNN phân tầng trên tập hỗ trợ đóng góp lớn nhất. |
| **Đa lược đồ (`UniHR` [6, Bảng 1-5])** | `WD50K` / `wikidata12k` / `WiKi-hy, YAGO-hy` / `FBH` | HKG **`0,348`** (`S/O`), **`0,382`** (`All`); TKG **`0,334`**; HTKG **`0,692 / 0,841`**; Nested **`0,401 / 0,946`** | Một kiến trúc duy nhất đạt SOTA hoặc cạnh tranh trên cả $4$ hình thái vượt bộ ba. |
| **Joint training (`UniHR` [6, Bảng 10])** | `wikimix` (`WikiPeople*`, `wikidata12k*` đã lọc chống rò rỉ) | Mean Rank giảm **`17,1%`** (`835,8 -> 692,7`) và **`39,7%`** (`818,7 -> 493,6`) | Chia sẻ tri thức chéo giữa `HKG` và `TKG` trên `HiDR`. |
| **Hiệu suất (`UniHR` [6, Hình 6])** | `WD50K` (Tham số / Thời gian) | **`UniHR`** **`10,55M / 23,4 giờ`** vs. `StarE` (`10,81M / 48,0 giờ`), `HAHE` (`42,35M / 29,2 giờ`), `HyperSAT` [18] (`41,03M / >80 giờ`) | Suy động đỉnh sự kiện qua MLP gọn hơn $\sim 4\times$ các SOTA cùng thời. |
| **Ablation 2 tầng (`UniHR` [6, Bảng 4])** | `FBHE` (Triple Pred, Trf) / `WD50K`* / `wikidata12k` | Bỏ `intra-fact` đánh mạnh Nested (`0,793 -> 0,754`); bỏ `inter-fact` đánh mạnh HKG (`0,348 -> 0,338`) & TKG (`0,334 -> 0,319`) | Khớp với kết luận `RQ2` của nhóm về vai trò theo cấu trúc dữ liệu. |

*\*Ghi chú:* Cột giữa Bảng 4 của `UniHR` [6] in nhầm nhãn `DB15K (H)`, thực chất là `WD50K` (`S/O`) (`0,348 / 0,482`, xem Phụ lục B.2).

**Đánh giá phản biện độc lập của nhóm:** (1) Các đóng góp cốt lõi của năm công trình đều có bằng chứng định lượng vững chắc; (2) tuy nhiên, không thể mặc định tầng toàn cục luôn tốt hơn: khi dữ liệu dày qualifier (`WD50K(100)`), `GRAN-hete` $12$L vẫn nhỉnh hơn và kháng nhiễu `Swap-1` tốt hơn rõ (`19,99%` vs. `12,63%`); (3) khả năng thống nhất của `UniHR` vẫn phụ thuộc việc chọn bộ giải mã trên tập `Nested KG` nhỏ (`FBHE` Triple Pred dùng Transformer chỉ đạt `0,793 < NestE` [19] `0,851`, phải đổi sang `ConvE` mới lên `0,909` kèm đóng băng nhúng và đặt $\omega_{\text{nested}} = 0$); (4) giao thức `50-Cand` cùng lỗi bộ tối ưu trong mã nguồn đối chứng gốc khiến tiến bộ quy nạp đa nguyên trông lạc quan hơn thực tế `Full-Vocab` (`6,57%` ở $n \ge 3$ của `WD-Ext`); (5) đọc đối chiếu sáu PDF phát hiện sáu sai sót biên tập và tính toán nhỏ được ghi nhận minh bạch tại Phụ lục B.2.

---

# Chương 5. Khuyến nghị Thiết kế, Giới hạn Thực nghiệm và Kết luận

Kết hợp phân tích cơ chế ở Chương 3 và bằng chứng định lượng tại Chương 4, chương này đề xuất khung lựa chọn kiến trúc theo đặc trưng dữ liệu, đúc kết ba quy luật tiến hóa giai đoạn 2020-2026, nêu rõ bốn giới hạn thực nghiệm và chỉ ra năm hướng nghiên cứu mở.

## 5.1. Khung Khuyến nghị Lựa chọn Kiến trúc

Không tồn tại một kiến trúc duy nhất tối ưu cho mọi đồ thị đa nguyên. Bảng 5.1 ánh xạ sáu kịch bản thực tế sang kiến trúc đề xuất gắn trực tiếp với các mốc định lượng từ Chương 4.

*Bảng 5.1: Khung khuyến nghị lựa chọn kiến trúc dự đoán liên kết đa nguyên theo đặc trưng bài toán và dữ liệu.*

| Đặc trưng bài toán và dữ liệu | Kiến trúc đề xuất | Cơ sở kỹ thuật và Mốc định lượng từ Chương 3-4 |
| :--- | :--- | :--- |
| **Thế giới đóng, dày đặc qualifier** (gần $100\%$ bậc $n \ge 3$), ưu tiên độ chính xác, dự đoán quan hệ và **kháng nhiễu sai** | **Thuần cục bộ sâu có thiên kiến cạnh (`GRAN-hete` $12$L)** | Dẫn đầu trên `WD50K(100)` gốc (`64,02%` `S/O`, `68,90%` `All-Entity`, `97,27%` `All-Rel`); vượt ngưỡng bão hòa $2$ qualifiers (`77,82%` ở $n \ge 5$); kháng nhiễu `Swap-1` vượt trội (`19,99%` vs `12,63%`, riêng $n=4$: `36,55%` vs `18,28%`). Đánh đổi bằng $14{,}45$M tham số. |
| **Thế giới đóng, dữ liệu hỗn hợp thưa qualifier**, ưu tiên **gọn nhẹ và chống khuyết qualifier** | **Phân tầng cân bằng Local + Global (`UniHR` $2$G+$2$L)** | Gọn hơn $2{,}77\times$ (`5,22M` vs `14,45M`) và nhanh gần $2\times$ trên `WD50K(100)` theo cấu hình chuẩn từng bài; giữ điểm gấp $2{,}40\times$ bản tắt toàn cục dưới `Drop-All` (`8,17%` vs `3,41%`) và vượt `GRAN` (`7,62%`); dẫn đầu `WD50K` đầy đủ (`34,8%`, chỉ `10,55M` tham số / `23,4` giờ). |
| **Thế giới đóng, hợp nhất đa loại đồ thị** (`Triple`, `HKG`, `TKG`, `HTKG`, `Nested`, `Hybrid`) | **`UniHR` trên `HiDR`** *(chọn decoder theo tập)* | Xử lý chung cả $5$ loại KG và dạng lai nhờ `HiDR` + Time2Vec [16]; huấn luyện chung `wikimix` giảm MR $17{,}1\%$ (`WikiPeople*`) và $39{,}7\%$ (`wikidata12k*`). Trên tập `Nested KG` nhỏ dễ quá khớp (`FBHE`), đổi decoder sang `ConvE` (`0,909` vs `0,793`). |
| **Thế giới mở không văn bản**, ưu tiên **dự đoán Thực thể ổn định** | **`MetaNIR`** (Đồ thị Vai trò + Episodic Meta-learning + GNN + `GRAN`) | Dẫn đầu dự đoán Thực thể trong nhóm công bố gốc (`71,6% / 59,1% / 58,2%` ở `50-Cand`), giữ lợi thế tổng quát hóa thực thể mới cao hơn biến thể `UniHR` che nhãn $30\%$ (`54,6% / 41,9% / 54,7%`). |
| **Thế giới mở, ưu tiên dự đoán Vai trò** trên đồ thị hỗn hợp (`JF-Ext`, `WD-Ext`) | **Khởi tạo đầy đủ ($m^z + m^w$) + Masked Trf không GNN (`0G+2L`)** | Trên cùng lát cắt, tắt bộ mã hóa toàn cục `HiSL` giúp Role MRR tăng trên cả $3/3$ tập (`Full-Vocab`: `JF-Ext` `84,86%` vs `69,86%`, `WD-Ext` `49,78%` vs `39,70%`), hạn chế suy giảm ở vai trò đã thấy. |
| **Thế giới mở trên đồ thị gần như nhị phân** (`Wiki-Ext`, $95{,}6\%$ bậc $2$) | **`UniHR` (`2G+2L`) chỉ giữ $7$ mẫu nội sự kiện $m^z$** | Cắt $80{,}4\%$ cạnh $m^w$ gây nhiễu giúp `UniHR-mz-only` dẫn đầu cả Thực thể lẫn Vai trò trên `Wiki-Ext` (`64,51%` Ent `50-Cand`; `18,62%` Ent và `85,38%` Role `Full-Vocab`), tránh tụt điểm của bản $m^z+m^w$ (`41,87%`). |

## 5.2. Tổng kết Ba Quy luật Tiến hóa và Kết luận

Tiến trình 2020-2026 qua năm công trình hội tụ về ba quy luật chính:
1. **Bảo toàn bộ ba chính đi kèm tương tác đầy đủ giữa các bổ ngữ:** Từ kiểm định của `HINGE` ($+77{,}5\%$ đến $+125{,}2\%$ so với làm phẳng) tới đồ thị $4$ loại cạnh của `GRAN` và lớp cạnh $\mathcal{F}_a$ của `UniHR`, các kiến trúc hiệu quả đều giữ vững bộ ba chính mà không tách rời các cặp bổ nghĩa.
2. **Phân công bất đối xứng giữa `Local` và `Global`:** Trên các tập khảo sát, ngữ cảnh `Local` chi phối trần độ chính xác khi qualifier đầy đủ, khả năng kháng nhiễu `Swap` và độ sắc nét của dự đoán `Role`. Ngược lại, ngữ cảnh `Global` bù đắp khi khuyết/thưa qualifier (`Drop`, dữ liệu giàu bộ ba) và hỗ trợ dự đoán thực thể trên sự kiện đa nguyên phức tạp ở thế giới mở (`u_both`, $n \ge 3$), nhưng trong thế giới mở cần chọn lọc động giữa $m^z$ và $m^w$ thay vì lan truyền đồng loạt.
3. **Dịch chuyển từ thế giới đóng đơn lược đồ sang thế giới mở và thống nhất phân tầng:** Trọng tâm đã vượt qua các tập đóng có rò rỉ (`JF17K`) để giải bài toán quy nạp cả thực thể lẫn vai trò (`MetaNIR`) và hợp nhất đa hình thái vượt bộ ba (`UniHR`).

**Khép vòng ví dụ Albert Einstein ($F_1, F_1', F_2$):** Qua năm thế hệ, bài toán phân biệt hai sự kiện học vấn gắn giải Nobel 1921 đã có lời giải tường minh: `HINGE` phân biệt hai trường nhờ ghép bộ năm nhưng tách rời `PhD` khỏi `Physics`; `StarE` kéo ngữ cảnh từ $F_2$ qua `Einstein` nhưng bão hòa khi sự kiện dài; `GRAN` cho mọi đỉnh trong $F_1$ tương tác trực tiếp và lọc nhiễu tốt nhất; `MetaNIR` suy luận ngay cả khi giải thưởng và vai trò trong $F_2$ đều mới qua Đồ thị Vai trò $16$ mẫu; còn `UniHR` hợp nhất $F_1$ (`HKG`), năm `1921` của $F_2$ (`HTKG`) và quan hệ lồng nhau trong cùng đồ thị `HiDR`.

## 5.3. Giới hạn Thực nghiệm và Hướng Nghiên cứu Mở

**Bốn giới hạn thực nghiệm cần lưu ý:** (1) nhóm tập trung nguồn lực GPU đơn lẻ vào các điểm đối chứng còn thiếu (`GRAN-hete`, `UniHR`, `UniHR-LocalOnly` và tách kênh $m^z/m^w$), dùng số chuẩn từ [3, Bảng 3] cho `HINGE`/`StarE` trên `WD50K(100)` và chưa huấn luyện lại trọn vẹn $10.000$ episode của `MetaNIR` để đo `Full-Vocab` trực tiếp; (2) kiểm thử `Drop/Swap` mới chạy trên `WD50K(100)`, chưa lặp trên `WD50K` đầy đủ ($236.507$ sự kiện) hay `wikimix` do giới hạn tài nguyên; (3) gói kiểm thử quy nạp công bố chính thức nhỏ hơn bảng tổng hợp gốc ($650/886/876$ truy vấn) và rất thưa đa nguyên trên `Wiki-Ext`/`WD-Ext`, với nhóm `u_rel` chỉ có $1$ sự kiện trên `Wiki-Ext` và $23$ trên `WD-Ext`; (4) cơ chế cổng trộn động $m^z/m^w$ mới dừng ở mức đề xuất.

**Năm khoảng trống nghiên cứu mở [1, Mục 6]:**
1. **Giao điểm `Inductive × Unified Hierarchical`:** Gắn Đồ thị Vai trò có cổng chọn lọc động giữa $m^z$ và $m^w$ lên tầng đỉnh `HiDR` của `UniHR` (kèm thử nghiệm tổ hợp `mz-only` không GNN trên đồ thị nhị phân và tách nhánh cập nhật thực thể - vai trò).
2. **Chuẩn hóa benchmark quy nạp đa nguyên:** Xây tập quy nạp có mật độ bậc $n \ge 3$ cao (tương đương `WD50K(100)`), đủ cỡ mẫu cho cả `u_ent`, `u_rel`, `u_both`, và đánh giá thống nhất bằng `Full-Vocab` kèm lọc nghiêm ngặt.
3. **Đồ thị biến động hai chiều:** Kết hợp học liên tục (*continual learning*) chống quên thảm khốc với xóa bỏ sự kiện sai lệch (*fact deletion* [5, Mục 8]).
4. **Bảo toàn giá trị hằng có kiểu (*typed literals*) và đa phương thức:** Khoảng $13\%$ sự kiện `WikiPeople` chứa literal [3] và việc tước bỏ làm tỷ lệ qualifier giảm $9$ điểm phần trăm ($11{,}6\% \to 2{,}6\%$); cần mở rộng bộ mã hóa liên tục như `Time2Vec` [16] sang số đo, văn bản và ảnh.
5. **Tích hợp LLM và suy luận diễn giải (*Explainability*):** Giải bài toán tuần tự hóa cấu trúc bậc cao cùng giới hạn cửa sổ ngữ cảnh cho LLM, và chuyển từ luật cứng (`HyperMLN`) sang phân tích nhân quả (*causal attribution*) và phản thực (*counterfactual analysis*) kế thừa các phép can thiệp `Drop/Swap` trong báo cáo này.

---

# Phụ lục A. Cấu hình Hạ tầng, Siêu tham số, Ánh xạ Chỉ số và Kiểm toán Tái lập

Phụ lục này lưu trữ đầy đủ thông số triển khai kỹ thuật đã tách khỏi thân báo cáo để bảo đảm khả năng tái lập cho các thực nghiệm `RQ1` và `RQ2` ở Chương 4.

## A.1. Môi trường Thực thi Phần cứng và Phần mềm

- **Phần cứng GPU:** NVIDIA Tesla T4 ($15{,}64\text{ GB}$ VRAM mỗi GPU; mỗi phiên chạy sử dụng đơn GPU để đo công bằng thời gian và bộ nhớ đỉnh).
- **Môi trường phần mềm:** Python `3.13.16`, PyTorch `2.11.0+cu130`, NumPy `2.1.3`. Phiên kiểm chứng phân rã nhóm con bổ sung (nạp lại trọng số đã lưu, không huấn luyện lại) chạy trên CPU với PyTorch `2.6.0`, NumPy `2.5.4`, `seed=42`.
- **Mã nguồn thuần PyTorch:** Toàn bộ `GRAN-hete`, `UniHR` (`HiDR` + `HiSL` với $2$ lớp `CompGCN + GATv2` và bộ giải mã cục bộ $2$ tầng), `UniHR-LocalOnly` và khung khởi tạo Đồ thị Vai trò quy nạp triển khai thuần PyTorch, $0$ phụ thuộc thư viện đồ thị ngoài (`dgl`, `torch_geometric`, `torch_scatter`).
- **Nguồn dữ liệu đóng gói:** Bộ dữ liệu Kaggle `dathoang2006/dm-nary-kg-data` gồm `wd50k_100` (từ `StarE`/`HAHE`) và `JF-Ext`, `Wiki-Ext`, `WD-Ext` (từ `MetaNIR`, lát cắt kiểm thử `test_data_0.pkl`).

## A.2. Bảng Siêu tham số Huấn luyện và Ánh xạ Bộ lọc

*Bảng A.1: Tổng hợp siêu tham số huấn luyện và mã phiên chạy thực nghiệm trên Kaggle GPU Tesla T4 (các tham số trong cặp dấu nháy ngược giữ dấu chấm thập phân theo cú pháp Python).*

| Nhóm thí nghiệm | Mô hình / Biến thể | Mã phiên chạy (`outputs/`) | Siêu tham số cốt lõi đã xác minh |
| :--- | :--- | :--- | :--- |
| **RQ1 - Transductive (`WD50K(100)`)** | `GRAN-hete` ($12$L) | `dm-table1-gran-wd50k100` | `num_layers=12`, `num_heads=4`, `hidden_dim=256`, `epochs=200`, `batch_size=512` (`eval_batch_size=1024`), `lr=5e-4`, `dropout=0.1`, `warmup_proportion=0.1`, `entity_soft=0.2`, `relation_soft=0.1`, `seed=42`; `499,9 phút`, VRAM `5,83 GB`. |
| **RQ1 - Transductive (`WD50K(100)`)** | `UniHR-Full` ($2$G+$2$L) | `dm-table1-unihr-wd50k100` | `global_layers=2`, `global_heads=4`, `global_dropout=0.1`, `global_activation=elu`, `local_layers=2`, `local_heads=4`, `local_dropout=0.1`, `decoder_activation=gelu`, `hyperedge_dropout=0.1`, `hidden_dim=200`, `epochs=250`, `batch_size=1024`, `AdamW` (`lr=5e-4`, `weight_decay=0.01`, `OneCycleLR`, `warmup_proportion=0.1`), `entity_soft=0.2`, `relation_soft=0.1`, `seed=42`; `261,0 phút`, VRAM `5,44 GB`. |
| **RQ1 - Inductive (`-Ext`)** | `UniHR` tĩnh (`mask=0.0`) | `dm-table2-unihr-static` | `hidden_dim=200`, `2G+2L`, `init_mask_rate=0.0`, `batch_size=512`, `lr=5e-4`, `num_sample_cand=50`, `eval_times=5`, `seed=42`. |
| **RQ1 - Inductive (`-Ext`)** | `UniHR` huấn luyện (`mask=0.3`) | `dm-table2-unihr-inductive` | `hidden_dim=200`, `2G+2L`, `init_mask_rate=0.3`, `epochs=200`, `patience=6`, `eval_every=10`, `batch_size=512`, `lr=5e-4`, `num_sample_cand=50`, `eval_times=5`, `seed=42`. |
| **RQ1 - Inductive (`WD-Ext`)** | `GRAN` sửa lỗi (tĩnh) | `dm-table2-unihr-inductive` (`gran_sanity_WD-Ext`) | `local_layers=2`, `local_heads=4`, `hidden_dim=128`, `use_global=False`, `use_edge=True`, `epochs_configured=100` (dừng epoch `70`, chọn tốt nhất epoch `10`), `batch_size=512`, `lr=1e-4`, `init_mask_rate=0.0`, `entity_soft=0.8`, `relation_soft=0.8`, `total_params=696.384`, `seed=42`. |
| **RQ2A - Transductive** | `UniHR-LocalOnly` + `Drop/Swap` | `dm-part2a-transductive-lg` | Giữ $100\%$ siêu tham số `UniHR-Full`, tắt toàn bộ khối `HiSL` (`use_global=False`, `global_encoder params = 0`, giữ bộ giải mã cục bộ $2$L); `71,2 phút`, VRAM `1,60 GB`; nạp lại trọng số chạy `Drop/Swap` (`4.372,4 giây`). |
| **RQ2B - Inductive** | `LocalOnly`, `mz-only`, `mw-only` | `dm-part2b-inductive-lg` | `epochs=200`, `patience=6`, `eval_every=10`, `hidden_dim=200`, `2G+2L` (`LocalOnly` có `0` tham số global), `init_mask_rate=0.3`, `batch_size=512`, `lr=5e-4`, `num_sample_cand=50`, `eval_times=5`, `seed=42`. |

*Bảng A.2: Ánh xạ thuật ngữ giao thức lọc trong Chương 4 sang các khóa trường JSON gốc.*

| Thuật ngữ trong thân báo cáo | Khóa JSON gốc | Quy tắc lọc ứng viên dương |
| :--- | :--- | :--- |
| Lọc nghiêm ngặt theo đầy đủ ngữ cảnh | `strict_full` (`orig_strict` ở RQ2A) | Lọc ứng viên khớp chính xác đủ ngữ cảnh `((s, r, ?), Q)` trong `all.json` (dùng cho Bảng 4.3, 4.5, Hình 4.1, 4.3). |
| Lọc nghiêm ngặt theo chuẩn vị trí StarE | `strict_ent_pos` | Lọc vị trí thực thể trên đủ qualifier theo `StarE` (`64,20%` `GRAN-hete`, `63,70%` `UniHR` trên `WD50K(100)`). |
| Lọc lỏng theo chuẩn vị trí StarE | `relaxed_ent_pos` | Lọc ứng viên khớp `(s, r, ?)` theo chuẩn `StarE` (dùng cho cột "Lọc lỏng" ở Bảng 4.3, 4.5: `UniHR-Full Orig` `66,13%`, `Drop-All` `11,51%`). |
| Lọc lỏng theo bộ ba đầy đủ | `relaxed_full` | Lọc mọi ứng viên trùng `(s, r, ?)` trên tập dương đầy đủ (`UniHR-Full Orig` `65,63%`, `Drop-All` `9,86%`; `GRAN-hete Orig` `66,16%`, `Drop-All` `9,24%`). |

## A.3. Kiểm toán Tự động Tính nhất quán (`0` lỗi)

Kịch bản `parse_and_audit.py` chạy trên toàn bộ bốn bộ JSON kết quả gốc và tệp kiểm chứng phân rã nhóm con bổ sung, xác nhận **$0$ lỗi** trên năm bất biến: (1) `0` giá trị `NaN`/`Inf`; (2) sai số nạp lại trọng số RQ2A $\le 4 \times 10^{-6}$; (3) ở $n = 3$, `drop_1_qual == drop_all_qual` khớp $4$ chữ số thập phân ở cả $3$ mô hình (`0,1004`, `0,0380`, `0,0954`); (4) `mz_only` chỉ chứa `etype` $\in \{0..6\}$, `mw_only` chỉ chứa `etype` $\in \{7..15\}$, `LocalOnly` có `0` tham số global; (5) $\text{MRR}_{\text{50-Cand}} \ge \text{MRR}_{\text{Full-Vocab}}$ đúng $100\%$ trên cả $9$ lượt chạy và mọi phân nhóm.

---

# Phụ lục B. Kiểm toán Mã nguồn, Sai sót PDF Gốc và Các Bảng Phân rã Phụ

## B.1. Chi tiết Lỗi Bộ tối ưu hóa trong Mã nguồn Đối chiếu Gốc của MetaNIR

Tại tệp `MetaNIR/Code/meta_trainer.py` (dòng `225`-`252`), dòng `238` khởi tạo `self.optimizer = optim.Adam(self.model.parameters(), ...)`, bỏ sót các lớp trọng yếu (`self.layers`, `self.output_linear`, `self.e_conv_layers0`) khai báo ngoài `self.model` cho các baseline `i_gran`, `i_stare`, `i_hahe`. Hậu quả là các lớp này bị đóng băng ngẫu nhiên, kéo điểm `GRAN` trên `WD-Ext` xuống `0,066 / 0,103`. Khi đưa đủ tham số vào bộ tối ưu (cấu hình `2L, d=128`, khởi tạo tĩnh), `GRAN` trên `WD-Ext` đạt **`34,7% / 38,5%`** (Bảng 4.4).

## B.2. Danh sách 6 Sai sót Biên tập Kiểm chứng trực tiếp từ 6 PDF Gốc

*Bảng B.1: Tổng hợp sáu sai sót biên tập và số học kiểm chứng trực tiếp từ sáu bài báo gốc.*

| STT | Bài báo gốc & Vị trí | Nội dung in trong PDF gốc | Kết quả kiểm chứng trực tiếp |
| :---: | :--- | :--- | :--- |
| 1 | **UniHR** [6], Bảng 4 (tr. 6) | Cột `HKG` trong bảng Ablation in nhãn `DB15K (H)`. | `DB15K` không có trong $9$ tập dữ liệu (Bảng 8); cặp trị số `0,348 / 0,482` khớp **`WD50K` (`S/O`)** ở Bảng 1. |
| 2 | **UniHR** [6], tr. 7 & Phụ lục A, C | Đảo tham chiếu `Fig. 4(a)/4(b)`, đảo `Table 10/11`; Phụ lục A ghi mức tăng `FBHE` là `0,58 (6,4%)`. | Kiểm tra xác nhận đảo nhãn chéo; mức tăng từ `0,851` lên `0,909` là **`0,058` (`+6,8%`)**. |
| 3 | **MetaNIR** [5], Mục 6.2 (tr. 8891) | Ghi mức tăng tương đối `WIKI-Ext` so với `INGRAM` là `93,3%`; nhiều chỗ in `Table ??`. | Từ Bảng 2 (`0,591` vs. `0,354`), mức tăng đúng là **`66,95%`** (`JF-Ext` `51,05%`, `WD-Ext` `119,62%` đúng). |
| 4 | **MetaNIR** [5], Bảng 7-8 & Hình 3 | Bảng 7 lặp dòng `WIKI-Ext` của `NeuInfer` và `ShrinkE` (`0,346/35,0/33,5/31,7`); Bảng 8 lặp dòng `-Update` giữa `JF-Ext` và `WD-Ext`, in lỗi `.62.9`; Hình 3(a) sót tên cũ `MNKGE`. | Lỗi sao chép dòng khi dàn bảng phụ lục trong bản in hội nghị. |
| 5 | **Survey** [1], Bảng 11 (tr. 28566) | Trên `WikiAnimals`, `StarE` ghi `Hits@1 = 0,233 > Hits@10 = 0,215`; `HANCL` ghi `0,288 > 0,258`. | Vi phạm bất biến toán học $\text{Hits@1} \le \text{Hits@10}$. |
| 6 | **HINGE** [2], Bảng 1 & Mục 4.4 | Mục 4.4 viết test `JF17K` có `73,6%` siêu quan hệ; tổng `WikiPeople` ở Bảng 1 lệch `9` (train) và `18` (test). | Bảng 1 và Mục 4.3.1 xác nhận tỷ lệ đúng của `JF17K` test là $14.151 / 24.568 = \mathbf{57{,}6\%}$. |

## B.3. Danh mục 16 Mẫu Vị trí Đồ thị Vai trò và Độ phủ trên Ba Tập Quy nạp

*Bảng B.2: Danh mục $16$ mẫu vị trí ($s$: subject, $o$: object, $v$: other entity) và thống kê độ phủ cạnh trên tập hỗ trợ kiểm thử.*

| Kênh ngữ cảnh | Số lượng & Danh sách đầy đủ các mẫu vị trí có hướng | Cạnh giữ lại & Vai trò mới cô lập (`0-deg`) trên `JF-Ext` / `Wiki-Ext` / `WD-Ext` |
| :--- | :--- | :--- |
| **Kênh Local ($m^z$, `0..6`)** | **7 mẫu cùng sự kiện:** $m_{s-o}^z, m_{o-s}^z, m_{s-v}^z, m_{v-s}^z, m_{o-v}^z, m_{v-o}^z, m_{v-v}^z$ | `596/1.733 (34,4%)` ; `258/1.313 (19,6%)` ; `459/2.888 (15,9%)`; **`0,0%` cô lập trên cả $3$ tập** (`0/296`, `0/75`, `0/192`). |
| **Kênh Global ($m^w$, `7..15`)** | **9 mẫu khác sự kiện:** $m_{s-o}^w, m_{o-s}^w, m_{s-s}^w, m_{o-o}^w, m_{v-v}^w, m_{s-v}^w, m_{o-v}^w, m_{v-s}^w, m_{v-o}^w$ | `1.137 (65,6%)` ; `1.055 (80,4%)` ; `2.429 (84,1%)`; cô lập **`9,8%` / `2,7%` / `3,6%`** (`29/296`, `2/75`, `7/192`). |

## B.4. Các Bảng Phân rã Số liệu Chi tiết Hỗ trợ Chương 4

*Bảng B.3: Phân rã điểm MRR `Full-Vocab` (`%`) giữa phần tử đã thấy và phần tử mới trên ba tập quy nạp (phiên kiểm chứng nạp lại trọng số).*

| Tập dữ liệu | Phân nhóm mục tiêu (số truy vấn) | `UniHR-Full` (2G+2L) | `UniHR-LocalOnly` (0G+2L) | Chênh lệch (`Full - LocalOnly`) |
| :--- | :--- | :---: | :---: | :---: |
| **`JF-Ext`** | Thực thể đã thấy (`586`) / **Thực thể mới (`840`)** | `28,25` / **`9,62`** | `25,78` / `4,66` | `+2,47` / **`+4,96`** |
| | Vai trò đã thấy (`540`) / Vai trò mới (`236`) | `66,30` / `78,01` | **`86,31`** / **`81,54`** | `-20,01` / `-3,53` |
| **`Wiki-Ext`** | Thực thể đã thấy (`502`) / Thực thể mới (`1.314`) | `29,59` / `3,84` | **`43,85`** / **`3,98`** | `-14,26` / `-0,14` |
| | Vai trò đã thấy (`819`) / **Vai trò mới (`111`)** | `80,34` / **`57,58`** | **`85,32`** / `47,93` | `-4,98` / **`+9,65`** |
| **`WD-Ext`** | Thực thể đã thấy (`650`) / **Thực thể mới (`1.167`)** | **`34,94`** / **`10,87`** | `30,41` / `5,35` | `+4,53` / **`+5,52`** |
| | Vai trò đã thấy (`557`) / Vai trò mới (`384`) | `54,08` / `18,79` | **`70,24`** / **`20,10`** | `-16,16` / `-1,31` |

*(Ghi chú: Ngoại lệ duy nhất ở nhóm Vai trò mới của `Wiki-Ext` [`111` truy vấn], bật GNN toàn cục tăng `+9,65` điểm, song mức giảm ở `819` truy vấn vai trò đã thấy vẫn kéo trung bình toàn tập Vai trò thấp hơn `LocalOnly`.)*

*Bảng B.4: Phân rã chi tiết `Orig`, `Drop-1`, `Drop-All` (`unique/multi`) và `Swap-1` theo bậc sự kiện trên `WD50K(100)` (MRR lọc nghiêm ngặt `%`, hỗ trợ Hình 4.1 & 4.3).*

| Điều kiện / Phân nhóm | `UniHR-Full` (2G+2L) | `UniHR-LocalOnly` (0G+2L) | `GRAN-hete` (0G+12L) |
| :--- | :---: | :---: | :---: |
| `Orig` ($n = 3$ [`6.564`] / $n = 4$ [`3.596`] / $n \ge 5$ [`434`]) | `58,58 / 70,41 / 77,30` | `56,73 / 67,39 / 72,98` | **`59,59 / 70,45 / 77,82`** |
| `Drop-1` ($n = 3$ / $n = 4$ / $n \ge 5$) | **`10,04 / 34,22`** `/ 62,44` | `3,80 / 22,74 / 52,49` | `9,54 / 33,94 /` **`65,54`** |
| `Drop-All` ($n = 3$ / $n = 4$ / $n \ge 5$) | **`10,04 / 5,27 / 3,94`** | `3,80 / 2,91 / 1,68` | `9,54 / 4,61 / 3,50` |
| `Drop-All` theo đáp án (`unique` `1.307` / `multi` `9.287`) | **`21,30 / 6,32`** | `9,96 / 2,49` | - |
| `Swap-1` ($n = 3$ / $n = 4$ / $n \ge 5$) | `7,15 / 18,28 / 48,61` | `4,96 / 15,55 / 37,14` | **`8,23 / 36,55 / 60,67`** |

*Bảng B.5: Kiểm toán chi tiết `50-Cand` so với `Full-Vocab` và phân rã bậc trên ba tập quy nạp (hỗ trợ Hình 4.2).*

| Cấu hình & Tập dữ liệu | Ent `50-Cand` | Ent `Full-Vocab` ($\Delta$) | `50-Cand` (`u_ent / u_rel / u_both`) | `Full-Vocab` ($n=2$ vs. $n \ge 3$) |
| :--- | :---: | :---: | :---: | :---: |
| `UniHR` (tĩnh / huấn luyện) - `JF-Ext` | `22,31%` / `54,63%` | `6,81%` (`-15,50`) / `17,27%` (`-37,36`) | `31,90/-/2,82` ; `64,11/-/35,35` | `4,28/13,91` ; `11,77/32,75` |
| `UniHR` (tĩnh / huấn luyện) - `Wiki-Ext` | `51,90%` / `41,87%` | `16,76%` (`-35,14`) / `10,96%` (`-30,91`) | `55,97/9,93/25,57` ; `43,54/34,60/30,99` | `16,89/14,98` ; `11,17/8,03` |
| `UniHR` (tĩnh / huấn luyện) - `WD-Ext` | `42,18%` / `54,66%` | `14,44%` (`-27,74`) / `19,48%` (`-35,18`) | `57,08/8,38/24,97` ; `63,49/28,78/44,80` | `15,45/5,30` ; `20,91/6,57` |
| `GRAN` (tĩnh, sửa lỗi) - `WD-Ext` | `34,69%` | `14,37%` (`-20,32`) | `35,37 / 42,38 / 33,35` | `15,89%` vs. **`0,59%`** |

*Bảng B.6: Phân rã bổ sung Entity MRR `Full-Vocab` (`%`) theo `u_ent / u_rel / u_both` tương ứng với Bảng 4.6.*

| Tập dữ liệu | `UniHR-Full` (`u_ent / u_rel / u_both`) | `UniHR-LocalOnly` (`u_ent / u_rel / u_both`) | `UniHR-mz-only` (`u_ent / u_rel / u_both`) | `UniHR-mw-only` (`u_ent / u_rel / u_both`) |
| :--- | :---: | :---: | :---: | :---: |
| **`JF-Ext`** | `25,26 / - / 1,03` | `19,55 / - / 0,81` | `21,25 / - / 1,10` | **`37,48`** `/ - /` **`21,88`** |
| **`Wiki-Ext`** | `11,78 / 1,27 / 5,66` | `17,10 / 0,32 / 1,80` | **`20,14`** `/ 0,67 /` **`8,83`** | `9,83 / 0,21 / 4,79` |
| **`WD-Ext`** | **`26,72 / 4,92 / 11,00`** | `21,66 / 3,34 / 5,50` | `24,67 / 0,29 / 3,80` | `23,50 / 0,31 / 6,48` |

---

# Tài liệu tham khảo

[1] J. Wei, S. Guan, D. Li, Z. Hou, M. Su, Y. Guo, X. Jin, J. Guo, and X. Cheng, "A Survey of Link Prediction in N-ary Knowledge Graphs," *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP 2025)*, pp. 28545-28567, Nov. 2025.

[2] P. Rosso, D. Yang, and P. Cudré-Mauroux, "Beyond Triplets: Hyper-Relational Knowledge Graph Embedding for Link Prediction," *Proceedings of The Web Conference 2020 (WWW '20)*, pp. 1885-1896, Apr. 2020.

[3] M. Galkin, P. Trivedi, G. Maheshwari, R. Usbeck, and J. Lehmann, "Message Passing for Hyper-Relational Knowledge Graphs," *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP 2020)*, pp. 7346-7359, Nov. 2020.

[4] Q. Wang, H. Wang, Y. Lyu, and Y. Zhu, "Link Prediction on N-ary Relational Facts: A Graph-based Approach," *Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021*, pp. 396-407, Aug. 2021.

[5] J. Wei, S. Guan, X. Jin, J. Guo, and X. Cheng, "Inductive Link Prediction in N-ary Knowledge Graphs," *Proceedings of the 31st International Conference on Computational Linguistics (COLING 2025)*, pp. 8885-8896, 2025.

[6] Z. Liu, Y. Hua, M. Chen, Y. Zhang, Z. Chen, L. Liang, and W. Zhang, "UniHR: Hierarchical Representation Learning for Unified Knowledge Graph Link Prediction," *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2026)*, arXiv:2411.07019v8, Mar. 2026.

[7] J. Wen, J. Li, Y. Mao, S. Chen, and R. Zhang, "On the Representation and Embedding of Knowledge Bases beyond Binary Relations," *Proceedings of the 25th International Joint Conference on Artificial Intelligence (IJCAI 2016)*, pp. 1300-1307, 2016.

[8] S. Guan, X. Jin, Y. Wang, and X. Cheng, "Link Prediction on N-ary Relational Data," *Proceedings of The World Wide Web Conference (WWW 2019)*, pp. 583-593, 2019.

[9] R. Zhang, J. Li, J. Mei, and Y. Mao, "Scalable Instance Reconstruction in Knowledge Bases via Relatedness Affiliated Embedding," *Proceedings of the 2018 World Wide Web Conference (WWW 2018)*, pp. 1185-1194, 2018.

[10] B. Xiong, M. Nayyeri, S. Pan, and S. Staab, "Shrinking Embeddings for Hyper-Relational Knowledge Graphs," *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (ACL 2023, Volume 1: Long Papers)*, pp. 13306-13320, 2023.

[11] S. Guan, X. Jin, J. Guo, Y. Wang, and X. Cheng, "NeuInfer: Knowledge Inference on N-ary Facts," *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020)*, pp. 6141-6151, 2020.

[12] H. Luo, H. E, Y. Yang, Y. Guo, M. Sun, T. Yao, Z. Tang, K. Wan, M. Song, and W. Lin, "HAHE: Hierarchical Attention for Hyper-Relational Knowledge Graphs in Global and Local Level," *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (ACL 2023, Volume 1: Long Papers)*, pp. 8095-8107, 2023.

[13] B. Fatemi, P. Taslakian, D. Vázquez, and D. Poole, "Knowledge Hypergraphs: Prediction Beyond Binary Relations," *Proceedings of the 29th International Joint Conference on Artificial Intelligence (IJCAI 2020)*, pp. 2191-2197, 2020.

[14] Y. Liu, Q. Yao, and Y. Li, "Generalizing Tensor Decomposition for N-ary Relational Knowledge Bases," *Proceedings of The Web Conference 2020 (WWW '20)*, pp. 1104-1114, 2020.

[15] S. Di, Q. Yao, and L. Chen, "Searching to Sparsify Tensor Decomposition for N-ary Relational Data," *Proceedings of The Web Conference 2021 (WWW '21)*, pp. 4043-4054, 2021.

[16] S. M. Kazemi, R. Goel, S. Eghbali, J. Ramanan, J. Sahota, S. Thakur, S. Wu, C. Smyth, P. Poupart, and M. Brubaker, "Time2Vec: Learning a Vector Representation of Time," *arXiv preprint arXiv:1907.05321*, 2019.

[17] A. Bordes, N. Usunier, A. Garcia-Duran, J. Weston, and O. Yakhnenko, "Translating Embeddings for Modeling Multi-relational Data," *Advances in Neural Information Processing Systems (NeurIPS 2013)*, vol. 26, 2013.

[18] J. Wang, H. Chen, and W. Zhang, "Structure-Aware Transformer for hyper-relational knowledge graph completion," *Expert Systems with Applications*, vol. 277, 126992, 2025.

[19] B. Xiong, M. Nayyeri, L. Luo, Z. Wang, S. Pan, and S. Staab, "NestE: Modeling Nested Relational Structures for Knowledge Graph Reasoning," *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2024)*, vol. 38, pp. 9205-9213, 2024.
