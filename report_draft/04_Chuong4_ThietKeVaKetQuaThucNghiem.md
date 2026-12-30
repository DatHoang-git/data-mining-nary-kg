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
