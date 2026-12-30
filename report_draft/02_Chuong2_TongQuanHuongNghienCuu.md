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
