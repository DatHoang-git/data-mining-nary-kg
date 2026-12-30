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
