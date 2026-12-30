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
