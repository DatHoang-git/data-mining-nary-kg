# Thiết kế Slide Chi tiết: Mở đầu, Phần 1 & Phần 2 (Blueprint cho Review)

Tài liệu này là bản thiết kế chi tiết từng slide cho phần **Mở đầu**, **Phần 1 (Giới thiệu)** và **Phần 2 (Tổng quan các hướng nghiên cứu & Dẫn dắt vào 5 bài báo)**. Bản thiết kế tuân theo nguyên tắc **visual-first** (tối giản chữ trên màn hình, tách diễn giải sâu xuống phần lời nói), chuẩn hóa hoàn toàn thuật ngữ theo [01_terminology_and_notation.md](/mnt/lamviec/PROJECTS/Data%20Mining/notes/01_terminology_and_notation.md) và bám sát mạch lập luận nhân quả trong [02_master_outline.md](/mnt/lamviec/PROJECTS/Data%20Mining/notes/02_master_outline.md).

---

## MỞ ĐẦU

### Slide 1: Trang bìa (Title Slide)

- **Mục tiêu slide (Purpose):** Xác lập chủ đề nghiên cứu, phạm vi học thuật (từ sự kiện đa nguyên đến đồ thị tri thức siêu quan hệ và biểu diễn thống nhất) và bối cảnh học phần ngay từ giây đầu tiên.

- **Nội dung hiển thị trên slide (Visual-first Layout):**
  - **Tiêu đề chính:** Dự đoán Liên kết trên Đồ thị Tri thức Đa nguyên và Siêu quan hệ (*Link Prediction in N-ary & Hyper-Relational Knowledge Graphs*)
  - **Tiêu đề phụ:** Từ Biểu diễn Cục bộ, Lan truyền Toàn đồ thị đến Quy nạp Thế giới mở và Biểu diễn Phân tầng Thống nhất (2020-2026)
  - **Minh họa nền tối giản (Hero Visual):** Đồ họa góc phải thu gọn từ biểu tượng một cạnh siêu quan hệ `(Einstein, educated_at, Uni. Zurich)` gắn kèm 2 nhãn qualifier `{degree: PhD, major: Physics}` (đồng bộ bảng màu với `FIG-01`).
  - **Thông tin hành chính (footer gọn 2 dòng):**
    - Môn học: Khai phá Dữ liệu (Data Mining)
    - Thành viên nhóm & Ngày báo cáo (chỗ trống điền tên nhóm).

- **Diễn giải miệng (Speaker Notes):**
  - Kính chào cô và các bạn. Hôm nay nhóm xin trình bày chủ đề **Dự đoán liên kết trên Đồ thị Tri thức Đa nguyên và Siêu quan hệ**.
  - Thay vì nhìn đồ thị tri thức chỉ như các cặp quan hệ hai ngôi đơn giản, báo cáo tập trung vào cách các công trình tiêu biểu giai đoạn 2020-2026 biểu diễn và suy luận trên các sự kiện nhiều thực thể giàu ngữ cảnh trong thế giới thực.

- **Câu nối (Transition):**
  - Để cô và các bạn dễ theo dõi mạch lập luận xuyên suốt, nhóm xin điểm qua cấu trúc 5 phần của bài trình bày.

---

### Slide 2: Lộ trình Trình bày (Outline / Agenda)

- **Mục tiêu slide (Purpose):** Cho người nghe thấy trước bản đồ tư duy 5 phần theo trình tự câu hỏi cốt lõi (Tại sao -> Ở đâu -> Như thế nào -> Bằng chứng gì -> Hướng mở nào), không phải danh sách tiêu đề khô cứng.

- **Nội dung hiển thị trên slide (Visual-first Layout):**
  - **Bố cục 5 bước nối tiếp nhau theo dòng ngang (chevron / stepper 5 khối):**
    1. **Phần 1 - Bài toán & Động lực:** Vì sao bộ ba nhị phân không đủ?
    2. **Phần 2 - Bản đồ Nghiên cứu:** 3 hình thức hóa, 3 trường phái & định vị 5 công trình.
    3. **Phần 3 - Tiến hóa 5 Phương pháp:** Mạch nhân quả theo 3 trục (`HINGE` -> `StarE` -> `GRAN` -> `MetaNIR` & `UniHR`).
    4. **Phần 4 - Thực nghiệm & Phản biện:** Dữ liệu, tính khả so sánh & kiểm chứng luận điểm.
    5. **Phần 5 - Kết luận & Khoảng trống:** Quy luật phát triển và bài toán còn mở.
  - **Dải nhãn chân trang (1 dòng):** Nền tảng khung tham chiếu: **Survey Wei et al. (EMNLP 2025)** + 5 công trình hạng A* (WWW, EMNLP, ACL Findings, COLING, AAAI).

- **Diễn giải miệng (Speaker Notes):**
  - Bài trình bày của nhóm được thiết kế thành 5 phần liên kết chặt chẽ với nhau.
  - Phần 1 làm rõ bản chất bài toán và lý do phải vượt ra khỏi giới hạn của bộ ba nhị phân. Phần 2 dựa trên bài khảo sát EMNLP 2025 để dựng bản đồ toàn cảnh và định vị chính xác 5 mô hình nhóm lựa chọn.
  - Trọng tâm lớn nhất nằm ở Phần 3 và Phần 4: nhóm không tóm tắt rời rạc từng bài báo, mà phân tích sự tiến hóa có chủ đích qua 3 trục thiết kế, sau đó kiểm chứng thẳng tính khả so sánh của các kết quả thực nghiệm. Cuối cùng, Phần 5 đúc kết xu hướng và các khoảng trống nghiên cứu còn bỏ ngỏ.

- **Câu nối (Transition):**
  - Chúng ta bắt đầu ngay với Phần 1: bản chất bài toán dự đoán liên kết trên đồ thị tri thức đa nguyên.

---

## PHẦN 1: GIỚI THIỆU BÀI TOÁN VÀ CHIẾN LƯỢC LỰA CHỌN CÔNG TRÌNH

### Slide 3: Bối cảnh Thực tế và Định nghĩa Hình thức Bài toán

- **Mục tiêu slide (Purpose):** Thiết lập định nghĩa toán học rõ ràng (Đầu vào, Đầu ra, Arity) và đưa bằng chứng định lượng rằng sự kiện đa nguyên chiếm tỷ trọng lớn trong KG thực tế.

- **Nội dung hiển thị trên slide (Visual-first Layout):**
  - **Bố cục 2 cột (Trái: Bằng chứng quy mô; Phải: Định nghĩa hình thức):**
  - **Cột trái - Thực tế dữ liệu (Freebase, trích từ Survey Wei et al., EMNLP 2025):**
    - Con số nổi bật 1: **> 1/3** số thực thể tham gia vào sự kiện đa nguyên *(Wen et al., 2016)*.
    - Con số nổi bật 2: **> 61%** tổng số sự kiện là sự kiện đa nguyên *(Fatemi et al., 2021)*.
    - Hình tham chiếu xu hướng nghiên cứu (nếu cần chèn nhỏ góc dưới trái): xu hướng tăng trưởng công trình từ 2016 trong Figure 1 của Survey ([00_Survey_Wei2025_EMNLP_p2.png](/mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/00_Survey_Wei2025_EMNLP_p2.png)).
  - **Cột phải - Định nghĩa bài toán (Survey §2.1):**
    - **Triple KG (Binary, $n = 2$):** tập các bộ ba $(h, r, t)$.
    - **N-ary KG ($n \ge 2$):** tập các sự kiện đa nguyên chứa $n$ thực thể (*arity* $= n$).
    - **Link Prediction (Dự đoán liên kết):**
      - *Đầu vào:* Đồ thị $\mathcal{G}$ đã biết + sự kiện truy vấn khuyết 1 phần tử (`[MASK]`).
      - *Đầu ra:* Xếp hạng các ứng viên thực thể / quan hệ sao cho đáp án đúng đạt hạng cao nhất.
      - *Ví dụ ngắn:* *"Einstein học Vật lý và nhận bằng PhD tại **`[MASK]`**?"* ($n = 4$) $\rightarrow$ **`Uni. Zurich`**.

- **Diễn giải miệng (Speaker Notes):**
  - Đồ thị tri thức truyền thống biểu diễn tri thức bằng các bộ ba nhị phân `(h, r, t)` gồm hai thực thể và một quan hệ. Tuy nhiên, tri thức thực tế hiếm khi dừng ở hai thực thể.
  - Có hai con số đáng chú ý được tổng hợp trong Survey EMNLP 2025: trên kho tri thức Freebase, hơn một phần ba số thực thể tham gia vào các sự kiện nhiều hơn hai thực thể, và hơn 61% tổng số sự kiện thực chất là sự kiện đa nguyên (*n-ary facts*).
  - Trong báo cáo này, *arity* ($n$) được hiểu thống nhất là tổng số thực thể tham gia trong một sự kiện. Chẳng hạn, câu *"Einstein học Vật lý và nhận bằng Tiến sĩ tại Đại học Zurich"* có 4 thực thể nên là một sự kiện 4-ary.
  - Bài toán **Dự đoán liên kết (Link Prediction)** nhận đầu vào là các sự kiện đã tồn tại trong đồ thị cùng một sự kiện đang bị khuyết một phần tử, và yêu cầu mô hình xếp hạng toàn bộ tập ứng viên để khôi phục chính xác thành phần bị thiếu đó.

- **Câu nối (Transition):**
  - Một câu hỏi tự nhiên đặt ra là: nếu sự kiện đa nguyên phổ biến như vậy, tại sao ta không đơn giản chuyển nó về dạng bộ ba nhị phân để dùng lại các mô hình KG cũ?

---

### Slide 4: Tại sao Bộ ba Nhị phân Không Đủ? (Ví dụ Xuyên suốt Albert Einstein)

- **Mục tiêu slide (Purpose):** Chứng minh trực quan qua một ví dụ duy nhất (Albert Einstein) rằng ép sự kiện đa nguyên về bộ ba nhị phân gây mất ngữ nghĩa không thể phục hồi hoặc phá vỡ cấu trúc đồ thị.

- **Nội dung hiển thị trên slide (Visual-first Layout):**
  - **Khu vực trung tâm (70% diện tích): Sơ đồ tự vẽ `FIG-01`** (*Albert Einstein Running Example*, xây dựng từ Survey Fig. 2 & StarE Fig. 1):
    - *Vế trái (Triple KG - Mất ngữ cảnh):* Hai cạnh tách rời `(Einstein, educated_at, ETH Zurich)` và `(Einstein, educated_at, Uni. Zurich)` $\rightarrow$ không phân biệt được bằng **PhD Physics** thuộc trường nào, **Bachelor Math** thuộc trường nào.
    - *Vế phải (Hyper-Relational KG - Bảo toàn ngữ cảnh):* Hai sự kiện siêu quan hệ hoàn chỉnh $F_1$ (Uni. Zurich + `{degree: PhD, major: Physics}`) và $F_1'$ (ETH Zurich + `{degree: Bachelor, major: Mathematics}`), kèm nhánh mở rộng $F_2$ (`Nobel Prize in Physics`, `{time: 1921, place: Switzerland}`) làm cầu nối sang kịch bản quy nạp và đa loại KG.
  - **Dải tổng kết đáy slide (3 nhãn ngắn - Nhược điểm khi hạ cấp về bộ ba, Survey §1 & HINGE §2.1):**
    - **Basic (Bỏ qualifiers):** Mất ngữ cảnh phân biệt.
    - **Reification (Đỉnh ảo CVT):** Tăng đỉnh/cạnh nhân tạo, gây nhiễu học biểu diễn.
    - **Star-to-Clique / Relation Path:** Phá vỡ ngữ cảnh thống nhất, sinh quan hệ nhân tạo.

- **Diễn giải miệng (Speaker Notes):**
  - Để xuyên suốt toàn bộ bài trình bày mà không phải đổi ví dụ liên tục giữa 6 bài báo gốc, nhóm chuẩn hóa một ví dụ duy nhất về Albert Einstein, lấy trực tiếp từ Survey EMNLP 2025 và bài báo StarE.
  - Nhìn sang bên trái: khi chỉ biểu diễn bằng bộ ba nhị phân, ta chỉ biết Einstein từng học ở ETH Zurich và Đại học Zurich. Nếu hệ thống cần trả lời ông nhận bằng Tiến sĩ Vật lý ở đâu, thông tin liên kết giữa ngôi trường, bậc học và chuyên ngành đã bị cắt đứt hoàn toàn.
  - Cộng đồng từng thử ba cách ép sự kiện bậc cao về bộ ba cũ, nhưng đều gặp đánh đổi lớn:
    - Một là **Basic** (vứt bỏ toàn bộ phần bổ nghĩa) dẫn đến mất thông tin không thể phục hồi.
    - Hai là **Reification** (tạo thực thể ảo như nút CVT trong Freebase) giữ được cấu trúc nhưng sinh thêm hàng loạt đỉnh và cạnh nhân tạo, làm tăng tham số và gây nhiễu quá trình nhúng.
    - Ba là **Star-to-Clique hoặc Relation Path** (nối trực tiếp mọi cặp thực thể) không thêm đỉnh ảo nhưng làm mờ ranh giới ngữ nghĩa của từng sự kiện riêng biệt.
  - Do đó, xu hướng tất yếu là mô hình hóa trực tiếp cấu trúc đa nguyên và siêu quan hệ như minh họa ở vế phải.

- **Câu nối (Transition):**
  - Nhưng mô hình hóa trực tiếp sự kiện đa nguyên lại mở ra những thách thức kỹ thuật mới nào, và nhóm đã chọn 6 công trình nào để giải mã trọn vẹn bài toán này?

---

### Slide 5: Ba Thách thức Cốt lõi và Chiến lược Lựa chọn 6 Bài báo

- **Mục tiêu slide (Purpose):** Tóm gọn 3 bài toán con then chốt và chứng minh chiến lược lựa chọn 6 bài báo có tính hệ thống (hội nghị uy tín, nối tiếp nhân quả, không trùng lặp).

- **Nội dung hiển thị trên slide (Visual-first Layout):**
  - **Phần trên (3 trụ thách thức ngang hàng):**
    1. **Cấu trúc biến thiên & Hai tầng ngữ cảnh:** Arity thay đổi tự do ($n = 2 \dots 67$ trên WD50K); vừa cần tương tác cục bộ giữa các qualifiers, vừa cần ngữ cảnh toàn đồ thị.
    2. **Thế giới mở (Inductive):** Thực thể mới và vai trò mới liên tục xuất hiện ngoài tập huấn luyện.
    3. **Phân mảnh lược đồ KG:** Dữ liệu thực trộn lẫn **HKG**, **TKG** (thời gian) và **Nested KG** (sự kiện lồng nhau), đòi hỏi khung thống nhất.
  - **Phần dưới (Bảng gọn 6 công trình lựa chọn - 1 Khung Survey + 5 Bài Kỹ thuật):**

| Vai trò | Công trình | Hội nghị / Năm | Đóng góp trục tiến hóa |
| :--- | :--- | :--- | :--- |
| **Khung bản đồ** | **Wei et al. (Survey)** | EMNLP 2025 | Hệ thống hóa gần 50 phương pháp & >10 benchmark |
| **Trục 1A** | **HINGE** (Rosso et al.) | WWW 2020 | CNN trên bộ ba gốc + các bộ năm siêu quan hệ |
| **Trục 1B** | **StarE** (Galkin et al.) | EMNLP 2020 | GNN toàn đồ thị cho HKG + chuẩn hóa WD50K |
| **Trục 1C** | **GRAN** (Wang et al.) | ACL Findings 2021 | Đồ thị sự kiện 4 loại cạnh + Edge-biased Attention |
| **Trục 2** | **MetaNIR** (Wei et al.) | COLING 2025 | Quy nạp thế giới mở (unseen entity & role) |
| **Trục 3** | **UniHR** (Liu et al.) | AAAI 2026 | Biểu diễn phân tầng HiDR thống nhất đa loại KG |

- **Diễn giải miệng (Speaker Notes):**
  - Khi đi thẳng vào mô hình hóa sự kiện đa nguyên, nghiên cứu đối mặt với ba thách thức cốt lõi:
    - Một là cấu trúc biến thiên rất mạnh (trên bộ dữ liệu WD50K, arity dao động từ 2 đến tận 67) và mô hình phải cân bằng giữa tương tác tinh tế bên trong một sự kiện với thông tin lân cận trên toàn đồ thị.
    - Hai là giả định thế giới đóng bị phá vỡ trong thực tế khi thực thể và quan hệ mới liên tục phát sinh.
    - Ba là sự phân mảnh: đồ thị thực không chỉ có qualifiers (HKG), mà còn có yếu tố thời gian (TKG) và sự kiện lồng nhau (Nested KG).
  - Xuất phát từ ba thách thức đó, nhóm xây dựng chiến lược lựa chọn gồm **1 bài khảo sát mới nhất tại EMNLP 2025** làm bản đồ định vị, kết hợp với **5 bài báo kỹ thuật đều đăng ở các hội nghị hạng A*** (WWW, EMNLP, ACL Findings, COLING và AAAI 2026). Năm bài này không rời rạc mà đại diện cho ba trục tiến hóa trực tiếp từ năm 2020 đến 2026.
  - Lưu ý nhỏ về ký hiệu: trong các bài gốc, chữ `NKG` bị dùng trùng cho cả *N-ary KG* (Survey, MetaNIR) lẫn *Nested KG* (UniHR). Xuyên suốt báo cáo, nhóm tách bạch hoàn toàn thành **N-ary KG**, **HKG**, **TKG** và **Nested KG** để tránh mọi nhầm lẫn.

- **Câu nối (Transition):**
  - Giờ chúng ta bước vào Phần 2 để xem bức tranh tổng quan các hướng nghiên cứu và định vị chính xác vị trí của 5 công trình này.

---

## PHẦN 2: TỔNG QUAN CÁC HƯỚNG NGHIÊN CỨU VÀ DẪN DẮT VÀO 5 BÀI BÁO

### Slide 6: Ba Dạng Hình thức hóa Sự kiện Đa nguyên (Formalizations)

- **Mục tiêu slide (Purpose):** So sánh trực quan 3 cách biểu diễn toán học chuẩn trong Survey EMNLP 2025 trên cùng một sự kiện Albert Einstein và lý giải vì sao dạng **Hyper-Relational** được cả 5 bài kỹ thuật lựa chọn hoặc kế thừa.

- **Nội dung hiển thị trên slide (Visual-first Layout):**
  - **Khu vực chính (65% diện tích): Sơ đồ tự vẽ `FIG-02`** (*So sánh song song 3 dạng hình thức hóa trên sự kiện $F_1$ của Einstein*, đối chiếu trực tiếp với Survey Fig. 2 tại [00_Survey_Wei2025_EMNLP_p3.png](/mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/00_Survey_Wei2025_EMNLP_p3.png)):
    - **Cột 1 - Hyperedge:** `(educated_with_degree_major, Einstein, Uni. Zurich, PhD, Physics)`
    - **Cột 2 - Role-Value Pair:** `{person: Einstein, institution: Uni. Zurich, degree: PhD, major: Physics}`
    - **Cột 3 - Hyper-Relational (Nổi bật viền đậm):** `((Einstein, educated_at, Uni. Zurich), {degree: PhD, major: Physics})`
  - **Bảng đối chiếu 3 dòng cực gọn bên dưới (Survey §2.2 & Table 6):**

| Dạng hình thức hóa | Ký hiệu toán học | Điểm mạnh cốt lõi | Giới hạn chính |
| :--- | :--- | :--- | :--- |
| **1. Hyperedge** | $(H, e_1, \dots, e_n)$ | Nối trực tiếp nhiều thực thể | Khóa cứng thứ tự và số lượng thực thể theo $H$ |
| **2. Role-Value Pair** | $\{r_i : v_i\}_{i=1}^n$ | Không phụ thuộc thứ tự, số lượng tùy ý | Cào bằng mọi cặp, mất phân cấp chính - phụ |
| **3. Hyper-Relational** | $((h, r, t), \{q_i : v_i\}_{i=1}^m)$ | Giữ bộ ba chính + qualifiers linh hoạt | Cần chủ thể/tân ngữ chính rõ ràng |

- **Diễn giải miệng (Speaker Notes):**
  - Theo bài khảo sát Wei et al. (EMNLP 2025), toàn bộ lĩnh vực dự đoán liên kết trên N-ary KG dựa trên ba dạng hình thức hóa sự kiện. Ta quan sát ngay trên cùng sự kiện Tiến sĩ của Albert Einstein.
  - Dạng thứ nhất là **Hyperedge** (khởi xướng từ Wen et al., 2016): gom toàn bộ thực thể vào một siêu cạnh có tên phức hợp như `educated_with_degree_major`. Điểm yếu chí mạng là thứ tự và số lượng thực thể bị khóa cứng theo loại siêu cạnh; hễ thêm một thuộc tính mới như năm tốt nghiệp thì phải định nghĩa một loại siêu cạnh hoàn toàn mới.
  - Dạng thứ hai là **Role-Value Pair** (Guan et al., 2019): phá bỏ thứ tự cố định bằng tập các cặp vai trò - giá trị. Tuy nhiên, nó đánh đồng mọi thực thể là bình đẳng, làm mất cấu trúc xương sống chủ thể - tân ngữ vốn có của đồ thị tri thức.
  - Dạng thứ ba là **Hyper-Relational** (Rosso et al., 2020; Guan et al., 2020): tách rạch ròi **bộ ba chính** `(Einstein, educated_at, Uni. Zurich)` và **tập các cặp bổ nghĩa (qualifiers)** `{degree: PhD, major: Physics}`. Dạng này vừa phản ánh đúng phân cấp tầm quan trọng, vừa tương thích hoàn hảo với các kho tri thức hiện đại như Wikidata nên đã trở thành chuẩn mực chủ đạo.

- **Câu nối (Transition):**
  - Từ ba dạng hình thức hóa dữ liệu này, cộng đồng đã phát triển những trường phái mô hình học biểu diễn nào, và 5 bài báo nhóm chọn nằm chính xác ở đâu trên bản đồ đó?

---

### Slide 7: Phân loại Phương pháp (Taxonomy) và Định vị 5 Công trình Trọng tâm

- **Mục tiêu slide (Purpose):** Hiển thị sạch sẽ bản đồ phân loại của Wei et al. (EMNLP 2025) gồm 3 hình thức hóa và 3 trường phái phương pháp, định vị chính xác **HINGE, StarE, GRAN, MetaNIR** trong Survey và **UniHR (AAAI 2026)** ở vùng mở rộng hậu-survey.

- **Nội dung hiển thị trên slide (Visual-first Layout):**
  - *(Tuân thủ nghiêm ngặt quy tắc thiết kế: KHÔNG đưa lý do loại trừ Spatial Mapping và Tensor Decomposition lên thân slide; phần lý giải đó nằm hoàn toàn trong Speaker Notes.)*
  - **Dải tiêu đề phụ nhỏ phía trên (3 Hình thức hóa nền tảng):**
    - `[Hyperedge]` | `[Role-Value Pair]` | **`[Hyper-Relational]`** *(nhấn đậm - nền tảng của nhánh trọng tâm)*
  - **Sơ đồ cây phân loại 3 trường phái (trích lược trực quan từ Survey Fig. 3 tại [00_Survey_Wei2025_EMNLP_p4.png](/mnt/lamviec/PROJECTS/Data%20Mining/figures/raw/00_Survey_Wei2025_EMNLP_p4.png)):**
    - **1. Spatial Mapping-based (§3.1):**
      - Euclidean (`m-TransH`, `RAE`, `RETA`) | Hyperbolic (`HYPER2`, `PolygonE`) | Complex (`ShrinkE`, `HYPERMONO`)
    - **2. Tensor Decomposition-based (§3.2):**
      - High-order Tensor (`HSimplE`, `HypE`, `GETD`, `S2S`)
    - **3. Neural Network-based (§3.3 - Khung tô nổi bật):**
      - FCN-based (§3.3.1): `NaLP`, `t-NaLP`, `NeuInfer`
      - CNN-based (§3.3.2): **`[HINGE (WWW 2020)]`**, `RAM`, `HyConvE`
      - Transformer-based (§3.3.3): **`[GRAN (ACL Findings 2021)]`**, `HyTransformer`, `HyNT`
      - GNN-based - General Scenario (§3.3.4): **`[StarE (EMNLP 2020)]`**, `HAHE`, `QUAD`
      - GNN-based - Special Scenario (§3.4):
        - Inductive (§3.4.2): `QBLP`, **`[MetaNIR (COLING 2025)]`**, `HART`
        - Temporal (§3.4.1): `NE-Net`, `HypeTKG` | Few-shot (§3.4.3): `HANCL`, `MetaRH`
  - **Khung nét đứt nổi bật ngoài biên Survey (Post-Survey 2026):**
    - **Mở rộng Hậu-Survey (chưa xuất hiện trong EMNLP 2025):** **`[UniHR (AAAI 2026)]`** - *Unified Hierarchical GNN (HiSL) + Masked Transformer trên biểu diễn HiDR* (bao trùm HKG + TKG + Nested KG + HTKG).

- **Diễn giải miệng (Speaker Notes):**
  - Hình trên tái hiện cây phân loại gần 50 công trình trong Survey của Wei et al. (EMNLP 2025), chia bài toán thành ba trường phái lớn: **Spatial Mapping**, **Tensor Decomposition** và **Neural Network**.
  - Nhóm tập trung toàn bộ phân tích sâu vào nhánh **Neural Network** với 4 đại diện nằm trực tiếp trong cây phân loại này: **HINGE** ở nhánh CNN, **StarE** ở nhánh GNN kịch bản tổng quát, **GRAN** ở nhánh Transformer, và **MetaNIR** ở nhánh GNN kịch bản đặc biệt (quy nạp). Ngoài ra, nhóm bổ sung công trình hậu-survey **UniHR (AAAI 2026)** nằm ngoài phạm vi biên soạn của bài EMNLP 2025 để cập nhật biên giới thống nhất đa loại KG.
  - **Lý do súc tích không chọn đi sâu vào Spatial Mapping và Tensor Decomposition (dựa trên Table 1, §3.5-3.6 và Table 4 của Survey):**
    - Một là nhóm **Spatial Mapping** (như m-TransH, RAE) dù có độ phức tạp thời gian thấp và ít tham số nhưng năng lực biểu diễn tương tác bậc cao rất hạn chế, luôn cho độ chính xác thấp nhất trên các benchmark (m-TransH chỉ đạt MRR 0.102, RAE đạt 0.310 trên JF17K); chính bài khảo sát cũng khuyến nghị không dùng trừ khi yêu cầu tốc độ cực đoan.
    - Hai là nhóm **Tensor Decomposition** (như HypE, GETD, S2S) có nền tảng toán học chặt chẽ và khả năng diễn giải cấu trúc tốt, nhưng độ phức tạp tính toán tăng rất nhanh khi arity lớn, nhiều phương pháp như GETD chỉ chạy được trên tập arity cố định, và điểm tốt nhất (S2S đạt MRR 0.528 trên JF17K) vẫn tụt lại khá xa so với các mô hình Neural Network (GRAN 0.656, HAHE 0.668).
  - Chính vì vậy, việc đào sâu vào nhánh Neural Network phản ánh đúng xu hướng chủ đạo và mang lại chiều sâu kỹ thuật cao nhất.

- **Câu nối (Transition):**
  - Tuy cùng thuộc nhánh Neural Network, nhưng 5 bài báo nhóm chọn không đứng rời rạc ở 5 ô trên cây phân loại. Slide tiếp theo sẽ kết nối chúng thành một lộ trình tiến hóa nhân quả theo 3 trục.

---

### Slide 8: Cầu nối sang Phần 3 - Lộ trình Tiến hóa 5 Phương pháp theo 3 Trục (Bridge Slide)

- **Mục tiêu slide (Purpose):** Chuyển hóa cây phân loại tĩnh (Slide 7) thành **lộ trình tiến hóa nhân quả động** theo 3 trục (Cục bộ vs. Toàn cục -> Thế giới đóng vs. Thế giới mở -> Đơn lược đồ vs. Thống nhất phân tầng), tạo khung định vị cho toàn bộ Phần 3.

- **Nội dung hiển thị trên slide (Visual-first Layout):**
  - **Khu vực trung tâm (80% diện tích): Sơ đồ tự vẽ `FIG-03`** (*Taxonomy Positioning + 3-Axis Evolutionary Roadmap*):
    - **Trục 1 (Ngang - Ngữ cảnh Cục bộ vs. Toàn đồ thị, Transductive HKG):**
      `HINGE (2020)` $\xrightarrow{\text{+ Ngữ cảnh toàn đồ thị, 1-N scoring}}$ `StarE (2020)` $\xrightarrow{\text{- GNN nặng, + Cấu trúc 4 loại cạnh cục bộ}}$ `GRAN (2021)`
    - **Trục 2 (Rẽ nhánh trên - Thế giới đóng $\rightarrow$ Thế giới mở Inductive):**
      `GRAN (2021)` $\xrightarrow{\text{+ Role Graph 16 mẫu + Meta-learning (kế thừa GRAN scorer)}}$ `MetaNIR (2025)`
    - **Trục 3 (Rẽ nhánh dưới - Đơn lược đồ $\rightarrow$ Thống nhất Phân tầng Post-Survey):**
      `StarE (2020)` + `GRAN (2021)` $\xrightarrow{\text{+ HiDR lossless + HiSL (Intra-fact + Inter-fact)}}$ `UniHR (2026)`
  - **Góc phải dưới (Ghi chú trực quan):** Ký hiệu bản thu nhỏ **`FIG-03-mini`** sẽ xuất hiện ở góc trên phải của từng slide trong Phần 3 để người nghe luôn biết mình đang đứng ở đâu trên lộ trình.

- **Diễn giải miệng (Speaker Notes):**
  - Trước khi đi vào chi tiết từng mô hình ở Phần 3, slide này tóm gọn sợi chỉ đỏ kết nối cả 5 bài báo theo ba trục tiến hóa.
  - Ở **Trục 1**, cả ba bài đầu tiên đều giải bài toán HKG trong thế giới đóng nhưng liên tục giải quyết điểm yếu của nhau: **HINGE** đặt nền móng giữ bộ ba chính nhưng tách rời qualifiers và thiếu ngữ cảnh đồ thị; **StarE** đưa GNN toàn đồ thị vào nhưng lại quá nặng và dùng decoder tuyến tính; **GRAN** đảo ngược bằng cách bỏ hẳn GNN nặng để tối ưu chú ý cục bộ 4 loại cạnh ngay trong từng sự kiện.
  - Từ nền tảng của GRAN, lĩnh vực tách ra hai biên giới SOTA lớn trong hai năm gần đây:
    - Trên **Trục 2**, **MetaNIR (2025)** giữ nguyên GRAN làm bộ chấm điểm cốt lõi và xây dựng tầng học quy nạp phía trước để phá vỡ rào cản thế giới đóng cho cả thực thể lẫn vai trò chưa thấy.
    - Trên **Trục 3**, **UniHR (2026)** giải quyết đồng thời hai khoảng trống còn lại: khôi phục ngữ cảnh liên sự kiện mà GRAN bỏ qua, và thống nhất các loại đồ thị vốn bị phân mảnh (HKG, TKG, Nested KG) bằng biểu diễn phân tầng không mất mát HiDR.

- **Câu nối (Transition):**
  - Hãy bắt đầu đi dọc theo Trục 1 với viên gạch nền tảng đầu tiên: mô hình HINGE (WWW 2020).

---

## ĐẶC TẢ CHI TIẾT 3 SƠ ĐỒ TỰ VẼ (CHỜ DUYỆT TRƯỚC KHI VẼ SVG/PNG)

Dưới đây là bản phác thảo cấu trúc và thông số thiết kế của 3 sơ đồ vector tự vẽ cho Phần 1 và Phần 2 (sẽ xuất đồng thời SVG/PNG độ phân giải cao cho slide và PDF vector cho báo cáo khi được duyệt). Bảng màu thống nhất chuẩn học thuật: Xanh navy đậm (`#1B365D`) cho thành phần chính / bộ ba cốt lõi, Xanh teal (`#008080`) cho qualifiers / ngữ cảnh bổ trợ, Cam đậm (`#D95F02`) cho điểm nhấn lỗ hổng / thành phần chưa thấy (*unseen*) / mở rộng hậu-survey, Xám trung tính (`#5A6772`) cho phần nền / nhóm tham chiếu.

### 1. Đặc tả Hình 1 (`FIG-01`, dùng ở Slide 4 - Phần 1): Albert Einstein Running Example
- **Mục đích trực quan:** Chứng minh tức thì trong 3 giây sự khác biệt giữa thất thoát thông tin ở Triple KG và sự đầy đủ ngữ nghĩa ở Hyper-Relational KG, đồng thời gieo mầm cho mở rộng quy nạp & đa loại KG.
- **Bố cục tổng thể (Tỷ lệ 16:9 ngang, chia 2 khung chính + 1 dải mở rộng dưới):**
  - **Khung trái (~42% chiều rộng) - "Triple KG (Nhị phân, $n=2$)":**
    - Nút trung tâm `Albert Einstein` nối bằng 2 cạnh `educated_at` tới 2 nút `ETH Zurich` và `Uni. Zurich`.
    - Bên dưới đặt 2 thẻ rời rạc bị đứt kết nối (viền đỏ nét đứt, icon cảnh báo): `{PhD, Physics}` và `{Bachelor, Math}` kèm dấu `?` lớn ở giữa với nhãn ngắn: *"Mất liên kết bằng cấp - trường học"*.
  - **Mũi tên chuyển đổi ở giữa:** Biểu tượng chuyển hóa từ đồ thị phẳng sang cấu trúc siêu quan hệ.
  - **Khung phải (~54% chiều rộng) - "Hyper-Relational KG ($n=4$)":**
    - Nút `Albert Einstein` nối tới `Uni. Zurich` bằng cạnh đậm `educated_at` (xanh navy), trên thân cạnh treo khung qualifier bo góc (xanh teal): `degree: PhD`, `major: Physics` (nhãn $F_1$).
    - Nút `Albert Einstein` nối tới `ETH Zurich` bằng cạnh đậm `educated_at`, trên thân cạnh treo khung qualifier: `degree: Bachelor`, `major: Mathematics` (nhãn $F_1'$).
  - **Dải mở rộng tinh gọn ở đáy khung phải (nét đứt cam, chiếm ~22% chiều cao):**
    - Một sự kiện đồng hành $F_2$: `(Einstein, won, Nobel Prize in Physics)` gắn `{time: 1921, place: Switzerland}`, có 2 thẻ chú thích siêu gọn: `Unseen entity/role -> Inductive (MetaNIR)` và `Timestamp 1921 + Nested -> Unified (UniHR)`.
- **Nguyên tắc sạch chữ:** Mọi nhãn chỉ là tên thực thể, quan hệ và cụm <= 5 từ; không viết câu văn dài trong hộp.

### 2. Đặc tả Hình 2 (`FIG-02`, dùng ở Slide 6 - Phần 2): So sánh 3 Dạng Hình thức hóa trên Cùng Sự kiện Einstein
- **Mục đích trực quan:** Đặt 3 cấu trúc đồ thị (Hyperedge, Role-Value Pair, Hyper-Relational) cạnh nhau trên cùng sự kiện $F_1$ để người nghe tự nhìn thấy khác biệt hình học và vai trò phân cấp.
- **Bố cục tổng thể (3 bảng thẻ bằng nhau đặt song song theo chiều ngang, tỷ lệ 16:7):**
  - **Thẻ 1 - Hyperedge Formalization:**
    - Hình một đường bao khép kín (hyperedge màu xám xanh) bao quanh 4 nút ngang hàng: `Einstein`, `Uni. Zurich`, `PhD`, `Physics`, gắn nhãn tổng phía trên: `educated_with_degree_major`.
    - Đánh số thứ tự khóa cứng `(1), (2), (3), (4)` ngay trên 4 nút để trực quan hóa nhược điểm *fixed order & fixed arity*.
    - Chân thẻ (1 dòng ký hiệu): $(H, e_1, e_2, e_3, e_4)$.
  - **Thẻ 2 - Role-Value Pair Formalization:**
    - Hình một nút sự kiện trung tâm rỗng (vòng tròn nét đứt trung tính) tỏa ra 4 cạnh đối xứng bằng nhau tới 4 nút thực thể, với 4 nhãn cạnh bình đẳng: `person`, `institution`, `degree`, `major`.
    - Biểu tượng cân bằng (`=`) nhỏ nhấn mạnh không phân biệt chính - phụ.
    - Chân thẻ (1 dòng ký hiệu): $\{r_i : v_i\}_{i=1}^4$.
  - **Thẻ 3 - Hyper-Relational Formalization (Khung viền xanh navy đậm + nhãn góc "Chuẩn mực chọn dùng"):**
    - Tầng trên (đậm): mũi tên chính `Einstein` $\xrightarrow{\text{educated\_at}}$ `Uni. Zurich` (bộ ba chính nổi bật màu xanh navy).
    - Tầng dưới (nhẹ hơn, màu xanh teal): 2 nhánh qualifier móc trực tiếp vào thân mũi tên `educated_at` gồm `degree -> PhD` và `major -> Physics`.
    - Chân thẻ (1 dòng ký hiệu): $((h, r, t), \{q_i : v_i\}_{i=1}^2)$.

### 3. Đặc tả Hình 3 (`FIG-03` & biến thể `FIG-03-mini`, dùng ở Slide 8 - Bridge Slide & góc slide Phần 3)
- **Mục đích trực quan:** Kết nối vị trí trên Taxonomy với lộ trình tiến hóa nhân quả theo đúng 3 trục, làm bản đồ dẫn đường cho toàn bộ Phần 3.
- **Bố cục tổng thể của `FIG-03` (Tỷ lệ 16:8, dòng chảy từ trái sang phải):**
  - **Cột trái (Khối neo ~18% chiều rộng):** Khung dọc nền nhạt ghi **Wei et al. (EMNLP 2025 Survey)** với 3 ô nhỏ xếp dọc (`Spatial Mapping`, `Tensor Decomp.`, **`Neural Networks`** tô đậm) và mũi tên mở rộng đi ra từ riêng ô **`Neural Networks`**.
  - **Khu vực giữa (Trục 1 - Ngang, ~46% chiều rộng, nền xanh nhạt phân vùng "Trục 1: Local vs. Global - Transductive HKG"):**
    - 3 thẻ mô hình nối tiếp nhau từ trái sang phải kèm nhãn mũi tên siêu gọn (<= 4 từ):
      - Thẻ `HINGE (WWW 2020)` [nhãn nhỏ: `CNN`]: *Bộ ba + Bộ năm rời*.
      - Mũi tên $\rightarrow$ `+ GNN toàn đồ thị`.
      - Thẻ `StarE (EMNLP 2020)` [nhãn nhỏ: `GNN`]: *Lan truyền thông điệp + WD50K*.
      - Mũi tên $\rightarrow$ `- GNN nặng, + 4 loại cạnh`.
      - Thẻ `GRAN (ACL-F 2021)` [nhãn nhỏ: `Transformer`]: *Edge-biased Attention cục bộ*.
  - **Khu vực phải (Chia 2 phân vùng trên/dưới, ~34% chiều rộng):**
    - **Phân vùng trên (viền xanh teal - "Trục 2: Thế giới mở Inductive"):**
      - Mũi tên từ `GRAN` chỉ lên thẻ `MetaNIR (COLING 2025)` [nhãn nhỏ: `GNN + GRAN scorer`]: *Role Graph 16 mẫu + Meta-learning*.
    - **Phân vùng dưới (viền cam nét đứt - "Trục 3: Thống nhất Phân tầng - Hậu Survey"):**
      - Mũi tên hội tụ từ `StarE` (đường đứt mờ - kế thừa inter-fact GNN) và `GRAN` (đường liền - kế thừa intra-fact) chỉ vào thẻ `UniHR (AAAI 2026)` [nhãn nhỏ: `Post-Survey`]: *HiDR lossless + HiSL (HKG/TKG/Nested)*.
- **Đặc tả biến thể thu gọn `FIG-03-mini` (gắn góc trên phải các slide Phần 3):**
  - Kích thước dải nhỏ (tỷ lệ ~5:1), chỉ gồm 5 nút tròn/viên thuốc (`HINGE` -> `StarE` -> `GRAN` -> tách 2 nhánh `MetaNIR` và `UniHR`) nối bằng mũi tên đơn giản.
  - Ở mỗi slide của Phần 3, chỉ tô màu đậm cho mô hình đang trình bày và để mờ 35% opacity cho 4 mô hình còn lại để tạo hiệu ứng định vị vị trí trực quan không tốn diện tích.
