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
