# Playbook Thiết kế Slide & Mạch Thuyết trình - Phần 3: Chi tiết và Tiến hóa của 5 Mô hình

> **Nguyên tắc thiết kế:**
> 1. **Tối ưu logic, chiều sâu và tính súc tích (Purpose-first):** Không gò bó theo đồng hồ 20 phút; mỗi slide tồn tại để trả lời đúng một câu hỏi kiến trúc hoặc chuyển tiếp nhân quả sang bài kế tiếp.
> 2. **Nhìn hình mà nói (Visual-first):** Slide 1 của mỗi mô hình dùng nguyên sơ đồ kiến trúc gốc từ `figures/raw/`. Các slide sau chặt nhỏ / zoom từng khối dày đặc và dán **text-box nhãn siêu ngắn (tối đa 5-8 từ/nhãn)** ngay cạnh khối trên hình gốc - tuyệt đối không chép văn xuôi hay vẽ lại hộp chữ thừa thãi.
> 3. **Mạch nói chuẩn 2 bước ("Một là / Hai là") + Câu nối:**
>    - *Một là:* Xử lý vấn đề gì (mới hoặc tồn đọng từ bài trước) + Input biểu diễn ra sao.
>    - *Hai là:* Các mục tiêu thiết kế kiến trúc (`2.1`, `2.2`, `2.3`...) và cách từng mục tiêu thể hiện trực tiếp trên từng khối của hình gốc.
>    - *Chuyển tiếp:* Giới hạn thực tế bộc lộ và lý do bài sau ra đời.
> 4. **Chuẩn hóa thuật ngữ:** Không dùng viết tắt `NKG` gây nhập nhằng. Luôn ghi rõ **N-ary KG** (đồ thị tri thức đa nguyên), **HKG** (Hyper-relational KG), **TKG** (Temporal KG), **HTKG** (Hyper-relational TKG), và **Nested KG** (Nested Factual KG).

---

## Slide 3.0 - Mở đầu Phần 3: Bản đồ Tiến hóa Kiến trúc (2020 - 2026)

- **Mục tiêu slide (Purpose):** Tạo khung định hướng trực quan cho toàn bộ Phần 3, giúp người nghe nắm ngay mạch nhân quả *"vấn đề cũ -> thiết kế mới -> nút thắt mới"* xuyên suốt 5 mô hình trước khi đi vào từng kiến trúc.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - Không dùng ảnh giấy; vẽ 1 sơ đồ luồng ngang 5 mốc (timeline mũi tên nhân quả) kèm 2 trục tiến hóa: Trục cấu trúc (Local <-> Global) và Trục tổng quát hóa (Closed-vocab / Single-schema -> Open-vocab / Multi-schema).
- **Text-box nhãn dán cạnh khối (Callout labels):**
  - `HINGE (WWW '20)`: *2D CNN tách nhánh + min-pool*
  - `StarE (EMNLP '20)`: *GNN toàn đồ thị + Transformer*
  - `GRAN (ACL '21)`: *Bỏ GNN, Edge-biased Attention nội bộ*
  - `MetaNIR (COLING '25)`: *Role Graph + Meta-GNN + GRAN scorer*
  - `UniHR (AAAI '26)`: *HiDR phân cấp + HiSL 2 tầng*
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Bức tranh chung):** Năm mô hình này không phải năm mảnh ghép rời rạc mà là một chuỗi phản biện trực tiếp kéo dài 6 năm. Mỗi bài báo chỉ ra đúng một điểm mù của bài trước và sửa nó bằng một cơ chế kiến trúc mới.
  - **Hai là (Trục tiến hóa 3 chặng):**
    - `2.1` Chặng 1 (*Transductive HKG*, `HINGE -> StarE -> GRAN`): Đi từ học từng sự kiện độc lập bằng CNN, sang truyền tin toàn đồ thị bằng GNN, rồi quay lại tối ưu cấu trúc cục bộ nội bộ sự kiện bằng Attention có bias cạnh.
    - `2.2` Chặng 2 (*Phá vỡ giả định từ vựng đóng*, `MetaNIR`): Kế thừa trực tiếp GRAN làm bộ chấm điểm, nhưng gắn thêm Meta-learning và Role Graph để suy luận trên thực thể/vai trò chưa từng thấy.
    - `2.3` Chặng 3 (*Phá vỡ phân mảnh schema*, `UniHR`): Hồi sinh Reification phân cấp để hợp nhất HKG, TKG, Nested KG và kết hợp cả truyền tin nội bộ lẫn toàn đồ thị trong cùng một khung duy nhất.
  - **Chuyển tiếp:** Ta bắt đầu từ điểm khởi phát của biểu diễn siêu quan hệ hiện đại: **HINGE (WWW 2020)**.

---

## MÔ HÌNH 1: HINGE (Rosso et al., WWW 2020)

### Slide 3.1 - HINGE: Kiến trúc Tổng quan

- **Mục tiêu slide (Purpose):** Giới thiệu toàn cảnh kiến trúc 3 mô-đun của HINGE để người nghe thấy ngay cách HINGE bảo vệ cấu trúc bộ ba gốc `(h, r, t)` trong khi vẫn tận dụng số lượng cặp `(k, v)` tùy ý.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/01_HINGE_Rosso2020_WWW_p5.png`
  - **Vùng crop:** Toàn bộ **Figure 2** (*"Figure 2: Overview of our proposed method HINGE"*), cắt bỏ phần văn bản thân bài bên dưới caption.
  - **Ghi chú đối chiếu ảnh gốc:** Hình chia rõ bằng đường nét đứt ngang bên trái (Nhánh 1 ở trên, Nhánh 2 ở dưới) và dấu ngoặc gom sang Nhánh 3 bên phải.
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh đầu vào nhánh trên `(h, r, t)`: `Nhánh 1: Giữ nguyên lõi bộ ba`
  - Cạnh đầu vào nhánh dưới `(h, r, t, k_i, v_i)`: `Nhánh 2: Ghép từng cặp (k, v)`
  - Cạnh chữ `min` ở nhánh phải: `Gộp min: Xử lý n tùy ý`
  - Cạnh `Predicted score sigma`: `Chấm điểm 1-1 từng sự kiện`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Vấn đề & Input):**
    - *Vấn đề tồn đọng:* Trước năm 2020, để xử lý sự kiện đa nguyên có 2 lối đi đều lỗi: (i) ép về bộ ba qua *Basic* (xóa qualifier -> mất thông tin), *Reification* (thêm nút ảo -> nhiễu không gian nhúng), hay *Relation Path* (tạo quan hệ nhân tạo); hoặc (ii) dùng biểu diễn n-ary phẳng như `m-TransH`, `RAE`, `NaLP` xem mọi cặp vai trò bình đẳng, phá vỡ cấu trúc bộ ba vốn là xương sống của các KG hiện đại. Ngoài ra, `NaLP` còn dính lỗi negative sampling khi làm nhiễu khóa `r_h` nhưng giữ nguyên `r_t`.
    - *Input của HINGE:* Sự kiện siêu quan hệ gồm 1 bộ ba nền `(h, r, t)` kèm tập `n` cặp bổ trợ `{(k_i, v_i)}` (ví dụ: `(Marie Curie, educated at, University of Paris)` kèm `{academic major: Physics}`, `{academic degree: Master of Science}`). Nếu `n = 0`, sự kiện rút gọn thành triple fact thuần túy.
  - **Hai là (Mục tiêu thiết kế thể hiện trên Figure 2):**
    - `2.1` *Học tốt cả triple lẫn hyper-relational mà qualifier không làm nhiễu bộ ba chính:* Thể hiện ở **đường phân tách nét đứt** thành 2 nhánh CNN độc lập. Khi gặp triple thuần (`n = 0`), chỉ Nhánh 1 hoạt động, Nhánh 2 tắt hoàn toàn.
    - `2.2` *Dùng qualifier để thẩm định độ hợp lý của bộ ba chính:* Thể hiện ở **Nhánh 2** (luôn ghép cặp `(k_i, v_i)` đi cùng toàn bộ `(h, r, t)`) và bước **gộp `min`** bên phải.
    - `2.3` *Xử lý số lượng cặp `(k, v)` tùy ý `n`:* Thể hiện ở dòng ghi chú *"Repeat for all (k, v) pairs"* và phép lấy cực tiểu theo cột `min` giúp nén `(n + 1)` vector về đúng 1 vector độ dài cố định.
  - **Chuyển tiếp:** Ta phóng to từng nhánh để thấy rõ cơ chế lọc đặc trưng và giả định toán học đằng sau phép toán `min`.

### Slide 3.2 - HINGE: Chặt nhỏ 3 Module (CNN Tách nhánh & Phép gộp Min)

- **Mục tiêu slide (Purpose):** Giải phẫu chi tiết 3 khối xử lý trong HINGE (kích thước ma trận, bộ lọc 2D CNN, cơ chế `element-wise min` và hàm mất mát Softplus).
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/01_HINGE_Rosso2020_WWW_p5.png`
  - **Vùng crop (chia 3 ô zoom ngang từ Figure 2):**
    - *Zoom A (trên-trái):* Nhánh 1 `1. Learning from the base triplet (h, r, t)`.
    - *Zoom B (dưới-trái):* Nhánh 2 `2. Learning from key-value pairs ... together with (h, r, t)`.
    - *Zoom C (bên phải):* Nhánh 3 `3. Merging relatedness feature vectors for prediction`.
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh ma trận `h, r, t` (Zoom A): `Ma trận 3 x K -> Filter 3x3`
  - Cạnh vector `phi` (Zoom A): `Vector tương quan bộ ba`
  - Cạnh ma trận `h, r, t, k_i, v_i` (Zoom B): `Ma trận 5 x K -> Filter 5x3`
  - Cạnh vector `psi_i` (Zoom B): `Từng bộ năm tính độc lập`
  - Cạnh khối `Concatenate -> min` (Zoom C): `Min theo cột: 1 cặp sai -> tụt điểm`
  - Cạnh `Predicted score sigma` (Zoom C): `Softplus loss (1 mẫu dương / 1 âm)`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Input từng khối):** Các thực thể và quan hệ được ánh xạ thành vector chiều `K = 100`, xếp chồng thành ma trận đầu vào dạng ảnh 2D: `3 x K` cho Nhánh 1 và `5 x K` cho Nhánh 2.
  - **Hai là (Cơ chế chi tiết của 3 module):**
    - `2.1` *Module 1 (Triple-wise CNN):* Quét `n_f = 400` bộ lọc `3 x 3` dọc chiều embedding, qua BatchNorm + ReLU rồi Flatten thu vector tương quan `phi` có chiều `n_f(K - 2)`.
    - `2.2` *Module 2 (Quintuple-wise CNN):* Lặp cho từng cặp `(k_i, v_i)`, ghép với `(h, r, t)` thành ma trận `5 x K`, quét `400` bộ lọc `5 x 3` -> thu `n` vector `psi_i` cùng kích thước `n_f(K - 2)`. Lưu ý quan trọng: mọi cặp `(k_i, v_i)` đi qua độc lập, **không tương tác trực tiếp với nhau**.
    - `2.3` *Module 3 (Element-wise Min & Scoring):* Xếp chồng `phi` và `n` vector `psi_i` thành ma trận `(n + 1) x n_f(K - 2)` rồi lấy `min` theo từng cột, sau đó chiếu qua lớp FC ra điểm `sigma(omega)`. Giả định logic: một sự kiện đúng thì đồng thời bộ ba chính và mọi bộ năm phải có độ tương quan cao; chỉ cần một cặp `(k_i, v_i)` lạc quẻ, giá trị `min` sẽ kéo điểm tổng xuống ngay lập tức. Huấn luyện bằng Softplus loss với 1 mẫu âm ngẫu nhiên (làm nhiễu 1 phần tử bất kỳ), giúp HINGE dự đoán được cả `h/t`, `r`, `k`, và `v`.
  - **Chuyển tiếp:** Thiết kế này mang lại kết quả thực nghiệm thế nào, và đâu là 3 nút thắt khiến HINGE nhanh chóng bị vượt qua ngay trong cùng năm 2020?

### Slide 3.3 - HINGE: Bằng chứng Thực nghiệm & Nút thắt mở đường sang StarE

- **Mục tiêu slide (Purpose):** Trình bày bằng chứng HINGE bác bỏ biểu diễn n-ary phẳng và Reification kiểu cũ (tạo nền phản biện cho UniHR ở cuối Phần 3), đồng thời chỉ rõ 3 điểm nghẽn mở đường sang StarE.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc 1:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/01_HINGE_Rosso2020_WWW_p2.png` -> Crop **Figure 1** (bên trái-trên: `(a) A hyper-relational fact` vs `(b) N-ary representation` của Marie Curie).
  - **File gốc 2:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/01_HINGE_Rosso2020_WWW_p10.png` -> Crop **Figure 3 & Figure 4** (nhạy cảm siêu tham số `n_f = 400`, `K = 100`), đặt nhỏ ở góc dưới phải hoặc thay bằng bảng trích gọn kết quả Null Model vs Basic & Reification.
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh Fig. 1(a) vs 1(b): `Basic thắng Null: +77.5% / +125.2%`
  - Cạnh ghi chú Reification: `Reification 2020 giảm hiệu năng (-2.2% H/T)`
  - Cạnh nút thắt 1: `Thiếu ngữ cảnh đồ thị đa bước`
  - Cạnh nút thắt 2: `Chấm 1-1 + Curriculum learning chậm`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Phát hiện nền tảng của HINGE):** Bằng kiểm định thống kê trên 9 baseline (paired t-test `p << 0.01`), HINGE chứng minh dùng đúng base triplet (Basic) vượt rút bộ ba ngẫu nhiên từ biểu diễn phẳng (Null Model) tới **+77.5%** (WikiPeople) và **+125.2%** (JF17K) cho Head/Tail. Ngược lại, **Reification kiểu cổ điển làm giảm hiệu năng** (-2.2% H/T và -5.7% Relation trên WikiPeople) vì thêm thực thể ảo làm nhiễu cấu trúc gốc. *(Ghi nhớ kết luận này: ở cuối Phần 3, UniHR 2026 sẽ trực tiếp lật ngược nó.)*
  - **Hai là (Bản chất hiệu năng & 3 nút thắt bộc lộ):**
    - `2.1` HINGE thắng áp đảo `NaLP-Fix` (+84.1% H/T trên JF17K), đạt đỉnh ổn định tại `n_f = 400, K = 100` (Fig. 3-4). Tuy nhiên trên WikiPeople (chỉ 2.6% sự kiện có qualifier), `ConvE Basic` vẫn đạt MRR `0.4781` nhỉnh hơn HINGE `0.4763`.
    - `2.2` *Nút thắt 1 (Mù lân cận đồ thị):* HINGE chỉ nhìn từng sự kiện đơn lẻ qua bảng embedding tĩnh, không lan truyền thông tin qua các bước nối lân cận (multi-hop neighborhood) trên toàn đồ thị.
    - `2.3` *Nút thắt 2 & 3 (Cấu trúc & Tốc độ):* Tách rời từng bộ năm làm mất liên kết giữa các qualifier với nhau; đồng thời huấn luyện 1-1 scoring kết hợp **curriculum learning** (phải xếp sự kiện theo số qualifier tăng dần) tốn kém khi mở rộng đồ thị lớn.
  - **Chuyển tiếp:** Để đưa thông tin ngữ cảnh toàn đồ thị vào từng thực thể và chấm điểm 1-N tốc độ cao trên tập dữ liệu sạch hơn, **StarE (EMNLP 2020)** ra đời với kiến trúc GNN Message Passing đầu tiên cho HKG.

---

## MÔ HÌNH 2: StarE (Galkin et al., EMNLP 2020)

### Slide 3.4 - StarE: Kiến trúc Tổng quan (Encoder - Decoder)

- **Mục tiêu slide (Purpose):** Cho người nghe nắm kiến trúc 2 giai đoạn tách biệt (GNN Encoder trên toàn đồ thị + Transformer Decoder cho truy vấn) và cơ chế chấm điểm 1-N của StarE.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/02_StarE_Galkin2020_EMNLP_p4.png`
  - **Vùng crop:** Toàn bộ **Figure 3** (nửa trên-phải trang 4: *"Figure 3: Architecture of a STARE based link prediction model..."*).
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh `Initial Embedding Matrices (V, R)`: `Khởi tạo toàn bộ đỉnh & quan hệ`
  - Cạnh khối `StarE Encoder`: `2 lớp GNN lan truyền toàn đồ thị`
  - Cạnh `Index Select` & dãy `[s, r, q_r1, ..., PAD]`: `Tuyến tính hóa truy vấn thành chuỗi`
  - Cạnh `Transformer + Pooling + Fully Connected`: `2 lớp Trf (4 heads, dim 512)`
  - Cạnh `sigmoid(QUERY . V_bar)`: `Chấm điểm 1-N + BCE Label Smoothing`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Vấn đề & Input):**
    - *Vấn đề tồn đọng:* `HINGE` học từng sự kiện rời rạc không tận dụng cấu trúc lân cận toàn đồ thị, lại phải chạy curriculum learning theo độ dài qualifier. Trong khi đó, các GNN cho KG như `R-GCN` hay `CompGCN` chỉ xử lý cạnh nhị phân `(s, r, o)`, chưa biết cách truyền tin khi trên cạnh có gắn thêm tập qualifier.
    - *Input của StarE:* Đồ thị siêu quan hệ $G = (V, R, E)$ nơi mỗi cạnh là $(s, r, o, Q)$ với $Q = \{(qr_i, qv_i)\}$, bổ sung cạnh nghịch đảo $(o, r^{-1}, s, Q)$ và self-loop. Toàn bộ đồ thị được lưu bằng 2 ma trận COO thưa nối qua chỉ số sự kiện $k$ (bộ nhớ $O(|E| + |Q|)$).
  - **Hai là (Các mục tiêu thiết kế trên Figure 3):**
    - `2.1` *Cập nhật biểu diễn giàu ngữ cảnh đa bước:* Khối **StarE Encoder** chạy message passing trên toàn đồ thị biến `(V, R)` thành `(V_bar, R_bar)` đã thẩm thấu thông tin lân cận và qualifiers.
    - `2.2` *Tách rời biểu diễn đồ thị khỏi bộ giải mã truy vấn:* Khối **Index Select** lấy ra chuỗi `[s, r, qr_1, qv_1, ..., PAD]` (tối đa 15 token trên WD50K/JF17K) đưa vào **Transformer Decoder** + Average Pooling + FC tạo vector `QUERY`.
    - `2.3` *Tăng tốc huấn luyện & đánh giá bằng 1-N scoring:* Nhân vô hướng `QUERY` với toàn bộ `V_bar` qua `sigmoid` cùng lúc (BCE loss + label smoothing `0.1`), loại bỏ hoàn toàn kiểu chấm cặp 1-1 và curriculum learning của HINGE.
  - **Chuyển tiếp:** Phần cốt lõi nhất tạo nên tên tuổi của StarE nằm bên trong khối **StarE Encoder** - làm sao nhét số lượng qualifier tùy ý vào hàm truyền tin của cạnh chính?

### Slide 3.5 - StarE: Zoom Cơ chế Message Passing gắn Qualifier (Encoder)

- **Mục tiêu slide (Purpose):** Giải phẫu chính xác từng phép toán bên trong 1 cạnh message passing của StarE (`phi_q`, `Sigma`, `W_q`, `gamma`, `phi_r`, `W_{lambda(r)}`) theo ví dụ thực tế Albert Einstein.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/02_StarE_Galkin2020_EMNLP_p4.png`
  - **Vùng crop:** Toàn bộ **Figure 2** (nửa trên-trái trang 4: *"Figure 2: The mechanism in which STARE encodes a hyper-relational fact from Fig. 1.B..."*).
  - **Cảnh báo lỗi in ấn của bài báo gốc (nêu ngắn khi thuyết trình để thể hiện độ kỹ):** Ở ô `q_v2` trên ảnh gốc Figure 2, tác giả in nhầm mã Wikidata `Q853077` (*Mathematics*) thay vì `Q413` (*Physics*) đối với sự kiện Einstein học tại `Q206702` (*University of Zurich*).
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh 2 nút `phi_q` (dưới `q_r, q_v`): `Hợp thành cặp qualifier (RotatE)`
  - Cạnh nút `Sigma -> W_q`: `Cộng bất biến thứ tự -> h_q (Eq. 7)`
  - Cạnh nút `gamma`: `Trộn 0.8*h_r + 0.2*h_q (Eq. 6)`
  - Cạnh nút `phi_r -> W_{lambda(r)}`: `Hợp thành với o, nhân hướng cạnh`
  - Cạnh nút `Sigma -> s (Q937)`: `Cập nhật nút đích s (Eq. 5)`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Input của 1 bước truyền tin):** Xét sự kiện Einstein (`Q937`) học (`P69`) tại ĐH Zurich (`Q206702`) với 2 cặp qualifier: bằng cấp (`P512: Q849697`) và chuyên ngành (`P812: Physics` - lưu ý hình gốc in nhầm mã `Q853077`). Bài toán đặt ra là: truyền thông điệp từ nút `o` qua cạnh `r` có mang theo tập qualifier về cập nhật nút `s` như thế nào?
  - **Hai là (3 bước thiết kế thể hiện từ trên xuống dưới trên Figure 2):**
    - `2.1` *Tổng hợp số lượng qualifier tùy ý và bất biến thứ tự (Eq. 7):* Mỗi cặp `(qr, qv)` đi qua phép hợp thành `phi_q` (chọn `RotatE`), cộng tổng tại nút `Sigma` rồi chiếu qua `W_q` để thu 1 vector cố định `h_q`.
    - `2.2` *Giữ vai trò chủ đạo của quan hệ chính so với qualifier (Eq. 6):* Nút `gamma` trộn `h_r` với `h_q` theo tổng có trọng số $\alpha \mathbf{h}_r + (1 - \alpha)\mathbf{h}_q$ với $\alpha = 0.8$ (ưu tiên 80% quan hệ chính, 20% ngữ cảnh bổ trợ). Thử nghiệm ở Fig. 8 chứng minh `sum`, `concat`, `mul` đều ổn định tương đương.
    - `2.3` *Truyền tin có hướng kiểu CompGCN (Eq. 5):* Vector cạnh đã làm giàu được hợp thành với thực thể `o` tại `phi_r`, nhân ma trận theo hướng cạnh $\mathbf{W}_{\lambda(r)}$ (vào / ra / self-loop), rồi cộng dồn cùng các cạnh lân cận khác tại `Sigma` để cập nhật nút `s`.
  - **Chuyển tiếp:** StarE không chỉ đóng góp kiến trúc GNN mà còn phanh phui lỗi dữ liệu lịch sử - đồng thời bộc lộ hai điểm yếu chí mạng về chi phí và cấu trúc giải mã.

### Slide 3.6 - StarE: Bằng chứng WD50K, Rò rỉ JF17K & Nút thắt mở đường sang GRAN

- **Mục tiêu slide (Purpose):** Nêu đóng góp làm sạch benchmark (`WD50K` 33/66/100 & phát hiện 44.5% rò rỉ JF17K), hiện tượng bão hòa qualifier (Figure 4), và chỉ ra 3 hạn chế thúc đẩy GRAN ra đời.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/02_StarE_Galkin2020_EMNLP_p8.png`
  - **Vùng crop 1 (trên):** **Figure 4** (*"Statement length experiment..."*, 4 biểu đồ đường MRR/H@1/H@5/H@10 theo số cặp qualifier `1..6`).
  - **Vùng crop 2 (phải-giữa):** **Table 4** (*JF17K original vs cleaned*: MRR tụt `0.574 -> 0.376`).
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh đường liền `StarE` trên Fig. 4: `Ổn định nhưng bão hòa sau 2 qualifiers`
  - Cạnh đường đứt `Trf(S)` trên Fig. 4: `Bỏ Encoder -> Trf tụt khi nhiều qualifier`
  - Cạnh Table 4 (`0.574 -> 0.376`): `Xóa 44.5% rò rỉ JF17K -> tụt ~20 MRR`
  - Khung tổng kết nút thắt dưới phải: `Chi phí V100: 48h (WD50K), 4 ngày (WikiPeople)`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Bằng chứng giá trị của StarE):**
    - StarE chỉ ra hai benchmark cũ bị lỗi: `WikiPeople` sau lọc literal chỉ còn `< 3%` (2.6%) sự kiện có qualifier, còn `JF17K` có tới **~44.5%** test facts trùng main triple với train (xóa rò rỉ làm MRR rơi tự do ~20 điểm trên Table 4).
    - Trên bộ dữ liệu sạch **WD50K(100)** tự xây dựng, H@1 của `StarE (H)` đạt **0.588**, vượt cả H@10 của baseline triple-only `StarE (T)` (`0.584`). Trên Figure 4, có StarE Encoder giúp đường cong ổn định khi tăng số qualifier, thay vì suy giảm như Transformer đơn lẻ.
  - **Hai là (3 nút thắt lớn bộc lộ từ kiến trúc StarE):**
    - `2.1` *Bão hòa sau 2 qualifier & mất cấu trúc nội bộ ở Decoder:* Phép cộng tổng `Sigma` trong Encoder nén mọi qualifier vào 1 vector duy nhất, còn Transformer Decoder tuyến tính hóa chuỗi `[s, r, qr_1, qv_1, ...]` bằng vanilla self-attention nên **không phân biệt rõ cặp `qr_i` nào gắn với `qv_i` nào** ở tầng giải mã.
    - `2.2` *Chi phí GNN toàn đồ thị quá đắt:* Trên 1 GPU Tesla V100, StarE tốn **2 ngày (48h)** cho WD50K và tới **4 ngày** cho WikiPeople.
    - `2.3` *Phạm vi dự đoán hẹp:* Chỉ dự đoán Subject/Object của main triple, không dự đoán được qualifier value hay relation.
  - **Chuyển tiếp:** Câu hỏi phản biện trực diện của **GRAN (ACL-IJCNLP 2021)** là: *"Nếu bộ giải mã đủ thông minh để hiểu cấu trúc nội bộ của sự kiện, liệu ta có thể vứt bỏ hoàn toàn GNN Encoder nặng nề của StarE không?"*

---

## MÔ HÌNH 3: GRAN (Wang et al., Findings of ACL-IJCNLP 2021)

### Slide 3.7 - GRAN: Kiến trúc Tổng quan (Biểu diễn Đồ thị Cục bộ & Graph Learning)

- **Mục tiêu slide (Purpose):** Trình bày cú xoay trục táo bạo của GRAN: bỏ hoàn toàn GNN trên toàn KG, biến mỗi sự kiện n-ary thành một đồ thị không đồng nhất nhỏ (`2m + 3` đỉnh, 4 loại cạnh) và giải mã trực tiếp bằng cơ chế `[MASK]`.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc 1 (trái):** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/03_GRAN_Wang2021_ACLFindings_p1.png` -> Crop **Figure 1** (góc trên-phải trang 1: đồ thị không đồng nhất 4 loại cạnh).
  - **File gốc 2 (phải):** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/03_GRAN_Wang2021_ACLFindings_p3.png` -> Crop **nửa trái của Figure 2** (luồng `r, ?, o, a_1..a_m, v_1..v_m` -> `Input Embedding` -> `L x` Graph Attention -> `Linear & Softmax` -> `s`).
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh đỉnh vuông `r` & `a_i` (Fig. 1): `Quan hệ / Thuộc tính cũng là đỉnh`
  - Cạnh 4 kiểu đường nối (Fig. 1): `4 loại cạnh giữ trọn cấu trúc cục bộ`
  - Cạnh đầu vào dấu `?` (Fig. 2 trái): `Che bất kỳ đỉnh nào bằng [MASK]`
  - Cạnh khối `L x` (Fig. 2 trái): `12 lớp Attention (không cần GNN toàn KG)`
  - Cạnh `Linear & Softmax -> s` (Fig. 2 trái): `Dự đoán đủ: S/O, Value, Relation`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Vấn đề & Input):**
    - *Vấn đề tồn đọng:* `HINGE` tách rời các cặp auxiliary nên bỏ qua tương tác trực tiếp giữa chúng; `StarE` lại gánh GNN toàn đồ thị cực nặng (4 ngày trên WikiPeople) nhưng dùng vanilla Transformer decoder tuyến tính nên mất cấu trúc cục bộ của sự kiện, lại chỉ dự đoán được S/O.
    - *Input của GRAN:* Mỗi sự kiện n-ary $F = ((s, r, o), \{(a_i: v_i)\}_{i=1}^m)$ (ví dụ 5-ary về Marie Curie nhận giải Nobel 1903 cùng Pierre Curie và Becquerel) được dựng thành một **đồ thị không đồng nhất nhỏ** `G = (V, L)` gồm `2m + 3` đỉnh (cả entity và relation đều là đỉnh) và `2m + 2` cạnh vô hướng thuộc đúng **4 loại cạnh**: `subject-relation (s, r)`, `object-relation (o, r)`, `relation-attribute (r, a_i)` và `attribute-value (a_i, v_i)`.
  - **Hai là (Mục tiêu thiết kế trên Figure 1 & Figure 2 trái):**
    - `2.1` *Bỏ GNN toàn đồ thị để giải phóng tốc độ:* GRAN không truyền tin toàn KG mà đưa thẳng đồ thị sự kiện vào stack `L = 12` lớp Graph Attention (`H = 4` heads, `d = 256`).
    - `2.2` *Dự đoán toàn diện mọi vị trí trong 1 cơ chế thống nhất:* Từ 1 sự kiện huấn luyện, GRAN sinh đủ `2m + 3` mẫu bằng cách thay lần lượt từng đỉnh bằng `[MASK]`, lấy đúng vector đầu ra tại vị trí `[MASK]` đi qua `Linear & Softmax` (chia sẻ trọng số `W_2` với embedding đầu vào) và tối ưu Cross-Entropy có Label Smoothing tách biệt cho entity (`epsilon^(e)`) và relation (`epsilon^(r)`).
  - **Chuyển tiếp:** Vậy làm sao 12 lớp Transformer này vừa bắt được tương tác giữa mọi cặp đỉnh (kể cả hai qualifier không nối trực tiếp), vừa không bị "phẳng hóa" cấu trúc 4 loại cạnh như vanilla Transformer của StarE?

### Slide 3.8 - GRAN: Zoom Cơ chế Edge-Biased Fully-Connected Attention

- **Mục tiêu slide (Purpose):** Giải phẫu ma trận attention `(2m+3) x (2m+3)` - trái tim toán học giúp GRAN kết hợp được *universal interaction* (mọi đỉnh thấy nhau) và *local structural bias* (4 loại cạnh).
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/03_GRAN_Wang2021_ACLFindings_p3.png`
  - **Vùng crop:** **Nửa phải của Figure 2** (ma trận attention vuông có 4 họa tiết cạnh + chú thích legend bên dưới), đặt cạnh công thức gọn Eq. 1-3.
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh các ô trắng trên ma trận: `Normal attention (bias = 0): mọi đỉnh thấy nhau`
  - Cạnh 2 ô chéo `(r, s)` & `(r, o)`: `Bias riêng cho subject / object-relation`
  - Cạnh dải sọc dọc `(r, a_i)`: `Gắn kết quan hệ chính với thuộc tính`
  - Cạnh dải sọc ngang `(a_i, v_i)`: `Khóa chặt đúng cặp attribute-value`
  - Cạnh công thức `e_{ij}^K, e_{ij}^V`: `Chỉ 4 cặp vector bias, chia sẻ mọi lớp/head`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Bài toán bên trong lớp Attention):** Nếu chỉ cho các đỉnh kề nhau attention (như GAT thuần), thì hai cặp qualifier `(a_1, v_1)` và `(a_2, v_2)` không nhìn thấy nhau trực tiếp. Ngược lại, nếu dùng self-attention đầy đủ kiểu vanilla Transformer (như StarE Decoder), mô hình lại không biết `v_1` đi với `a_1` hay `a_2`.
  - **Hai là (Cách ma trận trên Figure 2 phải giải quyết đồng thời cả hai vế):**
    - `2.1` *Fully-connected cho tương tác toàn cục nội bộ fact (các ô trắng):* Mọi cặp đỉnh $(i, j)$ dù không có cạnh nối vẫn tính dot-product attention bình thường với bias bằng `0`, giúp mọi qualifier tương quan trực tiếp với nhau và với bộ ba chính.
    - `2.2` *Edge-biased cho cấu trúc dị biệt 4 loại cạnh (các ô có họa tiết):* Trong công thức Eq. 1-2, GRAN cộng thêm cặp vector bias học được $(\mathbf{e}_{ij}^K, \mathbf{e}_{ij}^V)$ vào cả Key và Value tùy theo loại cạnh $\psi(i, j) \in \{1, 2, 3, 4\}$. Điểm cực kỳ tinh gọn: tổng cộng toàn mô hình chỉ học đúng **4 cặp vector bias** này và chia sẻ xuyên suốt cả 12 lớp và 4 heads.
    - `2.3` *Dễ dàng kiểm chứng bằng Ablation 3 nấc:* `GRAN-hete` (đủ 4 bias) > `GRAN-homo` (gộp về 1 bias chung, bỏ loại cạnh) > `GRAN-complete` (bias = 0, suy biến về vanilla Transformer).
  - **Chuyển tiếp:** Tác động thực tế của 4 cặp vector bias nhỏ bé này lớn đến đâu, và cái giá phải trả khi GRAN bỏ hoàn toàn GNN toàn đồ thị là gì?

### Slide 3.9 - GRAN: Phân tích Ablation theo Arity, Tốc độ & Nút thắt mở đường sang MetaNIR

- **Mục tiêu slide (Purpose):** Chứng minh vai trò quyết định của 4 loại cạnh trên các sự kiện `n > 2` (đặc biệt dự đoán Values), xác nhận ưu thế tốc độ 9-10x so với StarE, và chốt ra 2 giới hạn cốt tử (mù ngữ cảnh đa bước + hoàn toàn bất lực trước thực thể chưa thấy).
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - Bài báo GRAN chỉ có 2 hình gốc (Fig. 1 & Fig. 2 đã dùng ở Slide 3.7-3.8). Slide này thiết kế dạng **2 bảng đối chiếu súc tích** trích trực tiếp từ **Table 5 (tr. 403)** và **Appendix C (tr. 407)**:
    - *Khung trái:* Bảng Ablation MRR trên `n = 2` vs `n > 2` (`GRAN-hete` vs `GRAN-homo` vs `GRAN-complete`) trên JF17K, WikiPeople, WikiPeople-.
    - *Khung phải:* Biểu đồ thanh ngang so sánh tốc độ 1 GPU V100 với StarE (`JF17K: 3h vs 10h`; `WikiPeople-: 10h vs 96h [4 ngày]`).
- **Text-box nhãn dán cạnh bảng/biểu đồ (Callout labels):**
  - Cạnh dòng `Values (n>2)`: `Chênh lớn nhất: +0.053 (JF17K), +0.056 (WikiPeople)`
  - Cạnh cột tốc độ WikiPeople-: `Nhanh gấp 9-10 lần StarE trên cùng V100`
  - Cạnh nút thắt 1: `Thiếu multi-hop context + chưa chạy WD50K`
  - Cạnh nút thắt 2 (mũi tên đậm sang MetaNIR): `Transductive cứng: bảng embedding tĩnh E, R`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Chứng minh hiệu quả của thiết kế GRAN):**
    - Trên Table 5, khi `n = 2` (triple), chênh lệch giữa `GRAN-hete` và `GRAN-complete` rất nhỏ. Nhưng khi `n > 2`, đặc biệt ở bài toán dự đoán **Values**, `GRAN-hete` vượt `GRAN-complete` tới **+0.053 MRR** (JF17K), **+0.056** (WikiPeople) và **+0.048** (WikiPeople-) - bằng chứng trực tiếp rằng mã hóa đúng 4 loại cạnh là chìa khóa cho sự kiện bậc cao.
    - Nhờ bỏ GNN toàn đồ thị, GRAN chạy chỉ mất **~3 giờ** trên JF17K và **~10 giờ** trên WikiPeople- (nhanh gấp **9-10 lần** so với 4 ngày của StarE trên cùng dòng GPU V100), đồng thời vượt StarE về MRR trên cả hai tập (JF17K S/O: `0.617` vs `0.574`; WikiPeople- S/O: `0.503` vs `0.491`).
  - **Hai là (Giới hạn bộc lộ từ GRAN và toàn bộ thế hệ Transductive):**
    - `2.1` *Hạn chế nội tại:* Vì bỏ GNN toàn đồ thị, GRAN chỉ nhìn cục bộ từng sự kiện (sau này trên WD50K theo giao thức strict ở bảng UniHR, GRAN đạt `0.329` s/o MRR, bị các mô hình kết hợp ngữ cảnh toàn cục như HAHE/UniHR vượt qua). Bản thân tác giả GRAN cũng bỏ ngỏ đánh giá trên WD50K.
    - `2.2` *Giới hạn nền tảng chung của cả HINGE, StarE và GRAN:* Cả 3 đều là **Transductive** - hoàn toàn phụ thuộc bảng tra cứu embedding cố định học từ tập train. Khi một đồ thị tri thức thực tế phát sinh thực thể mới hoặc vai trò mới (unseen entities/roles), bảng tra cứu không có hàng tương ứng -> toàn bộ mô hình sụp đổ (trên WD-Ext inductive, MRR của StarE rơi về `0.079`, GRAN rơi về `0.066`!).
  - **Chuyển tiếp:** Làm sao giữ lại năng lực chấm điểm sự kiện xuất sắc của GRAN, nhưng thay bảng tra cứu tĩnh bằng một bộ máy sinh embedding động cho thực thể và vai trò chưa từng thấy? Đó chính là lời giải của **MetaNIR (COLING 2025)**.

---

## MÔ HÌNH 4: MetaNIR (Wei et al., COLING 2025)

### Slide 3.10 - MetaNIR: Bài toán Inductive (ILPN) & Kiến trúc Tổng quan

- **Mục tiêu slide (Purpose):** Định nghĩa rõ bối cảnh Inductive mới trên N-ary KG (có cả unseen entities và unseen roles, không dùng mô tả văn bản) và phác họa luồng 3 mô-đun của MetaNIR trước khi đổ sang bộ chấm điểm GRAN.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc 1 (trái, ~35% chiều ngang):** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p2.png` -> Crop **Figure 1** (*"An example of NKGs in the inductive setting"* - ghi chú nhỏ: hình gốc gõ nhầm chữ `dirctor` thay vì `director`).
  - **File gốc 2 (phải, ~65% chiều ngang):** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p4.png` -> Crop toàn bộ **Figure 2** (*"The overview of the proposed MetaNIR model"*).
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh `Emerging (Testing) NKG` (Fig. 1): `Support Facts -> Suy luận Query Facts`
  - Cạnh nút đứt nét (Fig. 1): `Cả Unseen Entity lẫn Unseen Role`
  - Cạnh khối 1 (Fig. 2): `1. Trích xuất 16 mẫu vị trí vai trò`
  - Cạnh khối 2 (Fig. 2): `2. Khởi tạo động unseen role -> entity`
  - Cạnh khối 3 (Fig. 2): `3. GNN phân tầng cập nhật biểu diễn`
  - Mũi tên thoát bên phải Fig. 2: `-> Nạp vào GRAN làm Fact Scorer`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Vấn đề mới & Input):**
    - *Vấn đề tồn đọng:* Cả HINGE, StarE, GRAN chỉ chạy transductive. Các mô hình inductive cho KG nhị phân (`MaKEr`, `INGRAM`) phải phá n-ary fact bằng thực thể ảo nên mất cấu trúc; còn mô hình inductive cho N-ary KG trước đó (`QBLP`, Ali et al. 2021) đòi hỏi mô tả văn bản thực thể và chỉ xử lý unseen ở vị trí subject/object.
    - *Bài toán ILPN & Input:* Dự đoán phần tử khuyết (entity hoặc role) trên **Emerging N-ary KG** chứa đồng thời **unseen entities** (vd. `Sean Penn`, `Milk`, `English`) và **unseen roles** (vd. `language`, `person`), chỉ dựa vào một tập **Support Facts** kết cấu đồ thị mà **không cần text descriptions**. Mỗi sự kiện viết dạng cặp vai trò - thực thể: $t = ((r_s: e_s), (r_o: e_o), \{(r_i: e_i)\}_{i=1}^{n-2})$.
  - **Hai là (Mục tiêu thiết kế trên Figure 2):**
    - `2.1` *Tìm đặc trưng bất biến chuyển giao được qua các đồ thị mới:* Khối 1 (**Role Graph Export**) rút trích 16 mẫu vị trí tương đối giữa các vai trò - hoàn toàn độc lập với ID thực thể cụ thể.
    - `2.2` *Khởi tạo biểu diễn không cần bảng tra cứu tĩnh:* Khối 2 (**Feature Representation**) khởi tạo unseen roles từ mẫu vị trí, rồi khởi tạo unseen entities từ chính các vai trò mà nó tham gia.
    - `2.3` *Tinh chỉnh theo cấu trúc đa nguyên & Chấm điểm sự kiện:* Khối 3 (**Representation Update**) dùng Role-Aware Hierarchical GNN cập nhật chung cả seen và unseen elements, rồi **tái sử dụng nguyên vẹn GRAN** làm bộ chấm điểm query fact. Toàn bộ huấn luyện qua **Episodic Meta-learning** (lấy mẫu 10,000 task, ngẫu nhiên ẩn 30%-80% phần tử thành unseen để mô phỏng kịch bản kiểm thử).
  - **Chuyển tiếp:** Chìa khóa để không cần văn bản mà vẫn "đoán" được ngữ nghĩa của một vai trò hoàn toàn lạ nằm ở Khối 1 và Khối 2.

### Slide 3.11 - MetaNIR: Zoom Module 1 & 2 (16 Mẫu Vị trí & Khởi tạo Không cần Text)

- **Mục tiêu slide (Purpose):** Giải thích rõ cơ chế chuyển giao cấu trúc (transferable position patterns) giúp khởi tạo vector cho unseen role và unseen entity chỉ từ Support Facts.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc 1 (chính, phía trên):** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p4.png` -> Crop **Khối 1 (Role Graph Export Module)** và **Khối 2 (Feature Representation Module)** của Figure 2.
  - **File gốc 2 (minh họa nhỏ, phía dưới):** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p12.png` -> Crop **Figure 5** (*Examples of obtaining position patterns*; ghi chú nhỏ lỗi bản gốc: Fact 1 in nhầm năm `1902` thay vì `2002`, phần (a) đôi chỗ ký hiệu $m$ thay cho $v$).
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh ô trên Khối 1 ($m^z$): `7 mẫu cùng fact (không có s-s, o-o)`
  - Cạnh ô dưới Khối 1 ($m^w$): `9 mẫu khác fact (cầu nối đa sự kiện)`
  - Cạnh nhánh trên Khối 2 (`Role Feature`): `Unseen role = TB mẫu vị trí đi vào (Eq. 3)`
  - Cạnh mũi tên đứt xuống `Entity Feature`: `Unseen entity = TB các role kề (Eq. 4)`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Bài toán khởi tạo lạnh - Cold-start):** Khi gặp vai trò lạ `performer` hay thực thể lạ `Sean Penn` lần đầu tiên ở pha test, ta không có vector embedding nào từ lúc train. Lấy tín hiệu từ đâu để khởi tạo?
  - **Hai là (Cơ chế 2 bước trên Khối 1 & Khối 2):**
    - `2.1` *Trích xuất 16 Position Patterns phổ quát (Khối 1):* Dù tên vai trò thay đổi, mối quan hệ vị trí giữa 2 vai trò trong N-ary KG chỉ có đúng 16 dạng bất biến: **7 dạng trong cùng 1 sự kiện ($m^z$)** giữa các vị trí Subject ($s$), Object ($o$), Other ($v$) (không có $s\text{-}s$ và $o\text{-}o$ vì mỗi sự kiện chỉ có 1 subject và 1 object), và **9 dạng giữa 2 sự kiện khác nhau ($m^w$)** khi hai sự kiện dùng chung thực thể. MetaNIR dựng thành **Role Graph** với đỉnh là vai trò, cạnh có hướng là nhãn trong 16 mẫu này.
    - `2.2` *Khởi tạo nối tiếp Role -> Entity (Khối 2):* 16 mẫu vị trí có 16 vector embedding $\mathbf{m}$ được học xuyên suốt quá trình meta-learning. Khi gặp **unseen role** $r$, biểu diễn ban đầu của nó là trung bình các vector mẫu vị trí đi vào $r$ trong Role Graph (Eq. 3). Sau khi mọi role đã có vector, **unseen entity** $e$ được khởi tạo bằng trung bình biểu diễn các role $N_r(e)$ mà nó tham gia trong Support Facts (Eq. 4). Nhờ đó, trên WD-Ext (Table 5), unseen role `performer` tự động đạt cosine similarity `0.417` với seen role `cast member`, nhưng âm `-0.164` với `tributary`!
  - **Chuyển tiếp:** Khởi tạo trung bình chỉ mới phản ánh ngữ cảnh 1 bước rất thô; làm sao tinh chỉnh lại toàn bộ thực thể, sự kiện và vai trò trước khi đưa cho GRAN chấm điểm?

### Slide 3.12 - MetaNIR: Zoom Module 3 (Hierarchical GNN) & Cầu nối Kế thừa GRAN

- **Mục tiêu slide (Purpose):** Giải phẫu tầng cập nhật GNN 2 bước (Fact Generation -> Entity Update) và làm nổi bật mắt xích kiến trúc nối trực tiếp với Phần trước: **MetaNIR dùng chính GRAN làm Fact Scorer** trong vòng lặp Meta-learning.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p4.png` -> Crop **Khối 3 (Representation Update Module)** bên phải của Figure 2.
  - **Ghi chú lỗi in ấn trên ảnh gốc:** Nhãn bên trái Khối 3 in nhầm chữ `Step (1) fact representatioin generation` (thừa chữ `i`).
  - **Sơ đồ ghép nối bên phải hình crop:** Vẽ 1 mũi tên rõ ràng từ đầu ra `Updated (e, r)` sang khối **[GRAN Fact Scorer (Wang et al., 2021)]** -> `Softmax(X_hat_p . C^T)` -> `Meta-training Loss (10,000 tasks)`.
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh `Step (1)` (nửa dưới Khối 3): `Gom (r, e) qua phép trừ -> Fact h^l (Eq. 5)`
  - Cạnh `Step (2)` (nửa trên Khối 3): `Gom (h^l, r) + self-loop -> Entity e^{l+1} (Eq. 6)`
  - Cạnh mũi tên nối sang khối phải: `Kế thừa trực tiếp GRAN làm Fact Scorer`
  - Cạnh vòng lặp ngoài: `Episodic Meta-learning: ẩn 30-80% làm unseen`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Vấn đề sau khởi tạo):** Vector khởi tạo ở Module 2 mới chỉ là phép lấy trung bình đơn giản và chưa hòa trộn thông tin giữa seen elements và unseen elements trong cấu trúc đa nguyên của Support Facts.
  - **Hai là (Cơ chế Cập nhật 2 bước & Tái sử dụng GRAN):**
    - `2.1` *Step (1) - Sinh biểu diễn sự kiện (Eq. 5):* Ở mỗi tầng GNN $l$, từng sự kiện hỗ trợ tổng hợp toàn bộ các cặp `(role, entity)` thuộc nó qua phép trừ $\phi(\mathbf{r}^l, \mathbf{e}^l)$, nhân ma trận $\mathbf{W}_h^l$ và lấy trung bình tạo vector sự kiện $\mathbf{h}^l$.
    - `2.2` *Step (2) - Cập nhật ngược lại thực thể & vai trò (Eq. 6-7):* Mỗi thực thể $e$ tổng hợp ngược thông tin từ mọi sự kiện chứa nó qua $\phi(\mathbf{h}^l, \mathbf{r}^l)$ cộng với nhánh tự thân $\mathbf{W}_{self}^l \mathbf{e}^l$ -> thu $\mathbf{e}^{l+1}$; đồng thời vai trò cập nhật qua $\mathbf{r}^{l+1} = \sigma(\mathbf{W}_r^l \mathbf{r}^l)$. (Theo Fig. 4, 2 tầng GNN với `dim = 512` cho hiệu năng tối ưu.)
    - `2.3` *Cầu nối kế thừa GRAN & Meta-learning (Eq. 8-10):* Khi đã có biểu diễn động cho mọi thực thể và vai trò (cả seen lẫn unseen), MetaNIR đưa query fact đã che 1 phần tử `[MASK]` vào **chính mô hình GRAN** làm fact scorer $f(t_{que})$ để dự đoán vector $\hat{\mathbf{X}}_p$ và tính Softmax trên tập ứng viên $C$. Toàn bộ hệ thống được huấn luyện trên **10,000 meta-tasks** (mỗi task lấy $d \in \{5, 10, 15, 30\}$ support facts và gán nhãn giả 30%-80% phần tử thành unseen) để ép mô hình học *năng lực suy diễn biểu diễn cho phần tử mới* thay vì học thuộc ID.
  - **Chuyển tiếp:** Thiết kế này mạnh đến mức nào trên không gian nhúng thực tế, thành phần nào đóng góp lớn nhất, và còn khoảng trống nào mà cả 4 mô hình vừa rồi vẫn chưa chạm tới?

### Slide 3.13 - MetaNIR: Phân tích t-SNE, Ablation & Nút thắt mở đường sang UniHR

- **Mục tiêu slide (Purpose):** Chứng minh bằng trực quan hóa t-SNE và bảng Ablation rằng tầng Hierarchical GNN Update quyết định sự sống còn của biểu diễn inductive, đồng thời dẫn mạch sang vấn đề cuối cùng: sự phân mảnh schema KG.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc 1 (trên-trái):** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p7.png` -> Crop **Figure 3** (*t-SNE embeddings of MetaNIR vs INGRAM* - lưu ý nhỏ trên ảnh gốc: ô (a) còn sót tên cũ `MNKGE`).
  - **File gốc 2 (dưới-trái):** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/04_MetaNIR_Wei2025_COLING_p8.png` -> Crop **Figure 4** (*dim = 512, 2 GNN layers*).
  - **Bảng trích gọn (bên phải):** Trích 5 dòng từ **Table 4 (tr. 8892)** cho MRR trên `JF-Ext / WIKI-Ext / WD-Ext` (`MetaNIR` vs `-Meta-learning`, `-Role feature`, `-Entity feature`, `-Update`).
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh Fig. 3(a) `MNKGE`: `Unseen (x) khớp sát cụm Seen (o)`
  - Cạnh Fig. 3(b) `INGRAM`: `Trộn lẫn cụm film và human`
  - Cạnh dòng `-Update` (Table 4): `Bỏ GNN Update: WD-Ext rơi 0.582 -> 0.166`
  - Cạnh khung chuyển tiếp dưới phải: `4 mô hình vẫn tách rời theo loại schema KG`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Bằng chứng từ t-SNE & Ablation):**
    - Trên Figure 3, `MetaNIR` tách rõ 3 nhóm thực thể (`human`, `film`, `city`) và kéo chính xác các thực thể chưa thấy ($\times$) về đúng cụm thực thể đã thấy ($\circ$) tương ứng, trong khi `INGRAM` (phải phá n-ary thành binary qua nút ảo) bị trộn lẫn `film` và `human`.
    - Bảng Ablation (Table 4) cho thấy mọi thành phần đều cần thiết, trong đó **Representation Update Module (`-Update`) là mắt xích tối quan trọng**: bỏ đi làm MRR sụp đổ từ `0.716 -> 0.151` (JF-Ext) và `0.582 -> 0.166` (WD-Ext). Bỏ Meta-learning cũng kéo MRR giảm mạnh (`0.582 -> 0.449`).
  - **Hai là (Nhìn thẳng vào 2 nút thắt mở đường sang bước tiếp theo):**
    - `2.1` *Hạn chế nội tại & cảnh báo thực nghiệm:* MetaNIR mới xử lý kịch bản thêm sự kiện (chưa xóa sự kiện sai), chưa tận dụng dữ liệu đa phương thức, và đánh giá bằng giao thức **50 negative candidates** trên `WIKI-Ext`/`WD-Ext` vốn có tới 97-98% là bộ ba nhị phân (sẽ mổ xẻ sâu ở Phần 4).
    - `2.2` *Bức tường lớn chưa bị phá vỡ (Schema Fragmentation):* Xuyên suốt 4 mô hình (`HINGE`, `StarE`, `GRAN`, `MetaNIR`), mỗi mô hình vẫn chỉ sống trong một "ốc đảo" định dạng duy nhất (HKG / N-ary KG). Nhưng một KG thực tế như Wikidata đồng thời chứa **sự kiện siêu quan hệ (HKG)**, **sự kiện có mốc thời gian (TKG)**, **sự kiện lồng nhau (Nested KG)**, và **sự kiện tổ hợp (HTKG)** cùng chia sẻ chung thực thể!
  - **Chuyển tiếp:** Làm sao phá vỡ bức tường ốc đảo đó để học biểu diễn thống nhất trên 5 loại KG trong cùng một mô hình duy nhất - mà không phải lặp lại sai lầm Reification mà HINGE từng chỉ trích năm 2020? Ta đến với mảnh ghép cuối cùng: **UniHR (AAAI 2026)**.

---

## MÔ HÌNH 5: UniHR (Liu et al., AAAI 2026)

### Slide 3.14 - UniHR: Bài toán Thống nhất Đa loại KG & Kiến trúc Tổng quan

- **Mục tiêu slide (Purpose):** Làm rõ động lực phá bỏ sự phân mảnh giữa HKG / TKG / Nested KG bằng một khung thống nhất duy nhất và giới thiệu pipeline 3 giai đoạn (`HiDR -> HiSL -> Decoder`) của UniHR.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc 1 (trên-trái, nhỏ):** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/05_UniHR_Liu2026_AAAI_p1.png` -> Crop **Figure 1** (*3 mô hình tách biệt vs Unified Oppenheimer*).
  - **File gốc 2 (chính, phía dưới hoặc bên phải):** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/05_UniHR_Liu2026_AAAI_p4.png` -> Crop **toàn bộ Figure 3** (*The overview of UniHR, including HiSL module*), nhấn mạnh dải pipeline 5 khối ở đáy hình.
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh `KG IN REALITY` (Oppenheimer): `1 thực thể mang đồng thời HKG + TKG + Nested`
  - Cạnh khối `HiDR`: `1. Chuẩn hóa không mất mát về bộ ba 2 tầng`
  - Cạnh khối `Node Embedding Init`: `2. Sinh động fact/relation node (tiết kiệm tham số)`
  - Cạnh khối `HiSL`: `3. Intra-fact (cục bộ) + Inter-fact (toàn cục)`
  - Cạnh `Transformer Decoder`: `4. Giải mã [M] thống nhất (hoặc ConvE)`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Vấn đề mới & Input):**
    - *Vấn đề tồn đọng:* Các KG hiện đại không thuần một kiểu. Như ví dụ `Oppenheimer` trên Figure 1 & Figure 3: cùng một thực thể vừa có **Hyper-relational fact** (học tại Harvard, bằng cử nhân, ngành hóa), vừa có **Temporal fact** (nhận giải Fermi năm 1963), vừa có **Nested fact** (*sinh ở New York* suy ra *quốc tịch Mỹ*). Việc ép xây 3 mô hình chuyên biệt cho 3 loại KG vừa tốn kém vừa cắt đứt khả năng chia sẻ tri thức giữa chúng.
    - *Input của UniHR:* Bất kỳ loại KG nào trong 5 loại: Triple KG, HKG, Nested KG, TKG, HTKG, và cả đồ thị lai ghép thực tế (`wikimix`).
  - **Hai là (3 mục tiêu thiết kế xuyên suốt Figure 3):**
    - `2.1` *Thống nhất dữ liệu không mất mát thông tin:* Giai đoạn **HiDR** quy mọi loại sự kiện vượt-bộ-ba về cùng một đồ thị chuẩn hóa chỉ dùng bộ ba phân thành 2 mặt phẳng (`atomic-level` và `fact-level`).
    - `2.2` *Học đồng thời ngữ cảnh nội bộ sự kiện và cấu trúc toàn đồ thị:* Giai đoạn **HiSL** kết hợp trực tiếp 2 dòng tư duy tưởng đối lập của `GRAN` (intra-fact local attention) và `StarE` (inter-fact global message passing), đồng thời giải bài toán phình tham số khi tạo nút mới.
    - `2.3` *Giải mã linh hoạt theo tác vụ:* Tuần tự hóa biểu diễn sau HiSL qua **Masked Transformer Decoder** (mặc định) hoặc **ConvE Decoder** tùy chọn cho Nested KG.
  - **Chuyển tiếp:** Điểm gây tò mò nhất của UniHR chính là Giai đoạn 1 (**HiDR**): nó dùng nút sự kiện $f$ - nghe cực giống *Reification* từng bị HINGE bác bỏ năm 2020. Tại sao 6 năm sau, Reification phiên bản UniHR lại không còn làm nhiễu mô hình nữa?

### Slide 3.15 - UniHR: Zoom Giai đoạn 1 (HiDR) - Cuộc Hồi sinh của Reification Phân cấp

- **Mục tiêu slide (Purpose):** Giải phẫu cách HiDR chuyển đổi không mất mát cả HKG, TKG, Nested KG về 1 định dạng duy nhất, và thực hiện **cú đối chiếu phản biện trung tâm của toàn bài báo cáo**: HINGE (2020) vs UniHR (2026) về Reification.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/05_UniHR_Liu2026_AAAI_p3.png`
  - **Vùng crop:** Toàn bộ **Figure 2** (*"Diverse beyond-triple facts are translated into the HiDR form"*), gồm đủ 3 khung `HKG`, `TKG`, `NKG` và dòng công thức $\mathcal{F}^{\text{HiDR}}$ bên dưới mỗi khung.
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh khung `HKG` (mũi tên xanh đậm `(h, r, t)`): `Giữ nguyên bộ ba gốc (h, r, t) ở tầng atomic`
  - Cạnh 3 cạnh xám nối lên nút đỏ `f`: `Chỉ thêm 3 connected relations cố định`
  - Cạnh khung `TKG` (`begin`, `end`): `TKG = HKG đặc biệt + Time2Vec`
  - Cạnh khung `NKG` (cạnh đỏ `f_1 -> f_2`): `Nested fact nối trực tiếp trên tầng fact`
  - Khung đối chiếu dưới đáy: `Khác Reification 2020: Không xóa (h,r,t) & không tạo bảng tham số cho f`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Vấn đề của biểu diễn đồng nhất):** Làm sao viết chung 3 cấu trúc khác hẳn nhau (HKG có qualifiers, TKG có khoảng $[\tau_b, \tau_e]$, Nested KG có quan hệ giữa 2 sự kiện) thành một cấu trúc duy nhất mà không làm mất thông tin?
  - **Hai là (Cách HiDR chuyển đổi trên Figure 2 & Lý do lật ngược kết luận năm 2020 của HINGE):**
    - `2.1` *Cấu trúc 3 lớp đỉnh - 3 lớp cạnh:* Đỉnh gồm **Atomic nodes** (thực thể, kể cả mốc thời gian dạng nút số), **Relation nodes** ($e_r$), và **Abstract fact nodes** ($f$). Cạnh gồm **Atomic facts** $\mathcal{F}_a$, **Connected facts** $\mathcal{F}_c$ dùng đúng 3 quan hệ kết nối cố định (`has_relation`, `has_head_entity`, `has_tail_entity`), và **Nested facts** $\mathcal{F}_n$.
    - `2.2` *Quy nạp 3 loại KG:* Với **HKG**, nối thêm `(f, k_i, v_i)`; với **TKG**, coi như trường hợp đặc biệt của HKG bằng cách thêm `(f, begin, \tau_b)` và `(f, end, \tau_e)` (mã hóa bằng Time2Vec); với **Nested KG**, thêm cạnh `(f_1, R, f_2)` trực tiếp trên mặt phẳng `fact-level`.
    - `2.3` *Tại sao HiDR hóa giải được 2 tử huyệt của Reification mà HINGE (2020) từng phê phán?*
      - Thứ nhất, Reification cổ điển **thay thế** bộ ba gốc `(h, r, t)` bằng 3 bộ ba nối qua nút ảo nên làm đứt đường nối trực tiếp giữa `h` và `t`; ngược lại, **HiDR giữ nguyên `(h, r, t)` trong $\mathcal{F}_a$** song song với các cạnh kết nối lên $f$.
      - Thứ hai, Reification cổ điển tạo hàng trăm nghìn embedding độc lập cho nút ảo gây bùng nổ tham số và nhiễu; ngược lại, **HiSL không lưu bảng tham số cho $e_r$ và $f$**, mà suy ra trực tiếp từ bảng atomic qua ma trận chiếu $\mathbf{H}_r = \mathbf{E}_a \mathbf{W}_r$ và 1-layer MLP $\mathbf{h}_f = f_m([\mathbf{h}_h; \mathbf{h}_r; \mathbf{h}_t])$ (Eq. 1). Toàn hệ thống chỉ tăng đúng **3 vector embedding** cho 3 connected relations!
  - **Chuyển tiếp:** Khi đã dựng xong đồ thị phân tầng $\mathcal{G}^{\text{HiDR}}$ mà không bị phình tham số, UniHR khai thác đồng thời tầng cục bộ và tầng toàn cục bằng mô-đun **HiSL** như thế nào?

### Slide 3.16 - UniHR: Zoom Giai đoạn 2 & 3 (HiSL Hai Tầng + Decoder)

- **Mục tiêu slide (Purpose):** Giải phẫu cơ chế truyền tin 2 tầng của HiSL (Intra-fact GAT + Inter-fact Circular Correlation) - nơi tinh hoa của GRAN (cục bộ) và StarE (toàn cục) hội tụ trong cùng một kiến trúc.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/05_UniHR_Liu2026_AAAI_p4.png`
  - **Vùng crop (2 khung trên-phải của Figure 3):**
    - *Zoom A (giữa-phải):* Khung `intra-fact subgraph` (nút đỏ `f` ở trung tâm nối tới `h, e_r, t, v` với các trọng số chú ý $\alpha_{h,f}, \alpha_{e_r,f}, \alpha_{t,f}, \alpha_{v,f}$).
    - *Zoom B (ngoài cùng bên phải):* Khung `G^{HiDR}` (inter-fact message passing với bảng legend `forward/reverse` và `atomic/connected/nested`).
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh `intra-fact subgraph` (Zoom A): `Tầng 1 (Intra): GAT 1-hop quanh fact f (Eq. 2-3)`
  - Cạnh các trọng số $\alpha_{*,f}$ (Zoom A): `Chắt lọc ngữ nghĩa nội bộ (vai trò như GRAN)`
  - Cạnh `Aggregation` (Zoom B): `Tầng 2 (Inter): Tương quan vòng h_j * e_r (Eq. 4)`
  - Cạnh legend `forward/reverse` & 3 loại cạnh (Zoom B): `Phân hướng W_{lambda(r)} + trọng số loại cạnh omega_{tau(r)}`
  - Cạnh mũi tên đầu ra (đáy): `Masked Transformer [M] (Eq. 6) / ConvE tùy chọn`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Vấn đề truyền tin trên đồ thị 2 tầng):** Trên đồ thị $\mathcal{G}^{\text{HiDR}}$, nếu chỉ chạy một bộ GNN phẳng thì thông tin bên trong từng sự kiện sẽ bị pha loãng với hàng xóm toàn cục; còn nếu bỏ truyền tin liên-sự-kiện như GRAN thì lại mất hoàn toàn cấu trúc đa bước giữa các sự kiện.
  - **Hai là (Thiết kế HiSL hai pha trên 2 khung zoom của Figure 3):**
    - `2.1` *Pha 1 - Intra-Fact Message Passing (Zoom A, Eq. 2-3):* Với mỗi nút sự kiện $f_k$, cắt đúng đồ thị con 1-hop gồm các thành phần cấu thành nó (`h, e_r, t, v_i` và các mốc thời gian đã mã hóa bằng Time2Vec) rồi chạy **Graph Attention (GAT)** với LeakyReLU để dồn ngữ nghĩa nội bộ chính xác vào từng nút.
    - `2.2` *Pha 2 - Inter-Fact Message Passing (Zoom B, Eq. 4-5):* Truyền tin trên toàn bộ đồ thị $\mathcal{G}^{\text{HiDR}}$ bằng toán tử **tương quan vòng (circular-correlation)** $\mathbf{h}_j \star \mathbf{e}_r$ (không tốn thêm tham số tổng hợp), phân biệt rạch ròi 2 trục: **hướng cạnh** (`forward / reverse` qua ma trận $\mathbf{W}_{\lambda(r)}^l$) và **bản chất loại cạnh** (`atomic / connected / nested` qua trọng số vô hướng học được $\omega_{\tau(r)}^l$).
    - `2.3` *Pha 3 - Decoder (Eq. 6):* Tuần tự hóa các đỉnh/cạnh đã cập nhật và thay vị trí cần hỏi bằng token `[M]`, đưa qua **Masked Transformer Decoder** dự đoán đồng thời trên không gian hợp nhất $|\mathcal{R}| + |\mathcal{V}|$ (với label smoothing). Riêng trên Nested KG (như FBHE), có thể đổi sang **ConvE Decoder** để đạt hiệu năng cao hơn (`0.909` vs `0.793` MRR).
  - **Chuyển tiếp:** Thiết kế 2 tầng này hoạt động ra sao trên từng loại KG, liệu Joint Training đa loại KG có thực sự giúp chúng bổ trợ nhau không, và chi phí thực tế thế nào?

### Slide 3.17 - UniHR: Bằng chứng Ablation, Joint Training, Hiệu quả & Khoảng trống Còn lại

- **Mục tiêu slide (Purpose):** Khép lại Phần 3 bằng 3 bằng chứng định lượng mạnh nhất của UniHR (Ablation tách vai trò intra vs inter-fact, lợi ích Joint Training trên `wikimix`, và hiệu quả tham số/thời gian), đồng thời mở câu hỏi dẫn thẳng sang Phần 4 & Phần 5.
- **Hình gốc & Vùng crop/zoom (Visual Spec):**
  - **File gốc:** `/mnt/lamviec/PROJECTS/Data Mining/figures/raw/05_UniHR_Liu2026_AAAI_p7.png`
  - **Vùng crop 1 (trên):** **Figure 4(a)-(b)** (*Joint training trên hybrid tasks & `wikimix`*) + **Figure 5** (*t-SNE phân cụm thực thể chia sẻ trên `wikimix`*).
  - **Vùng crop 2 (dưới-phải):** **Figure 6** (*Efficiency analysis: `#Params (M)` và `Training Time (h)` trên `WD50K`, `wikidata12k`, `YAGO-hy`*).
  - **Bảng trích gọn (trái):** 3 dòng mấu chốt từ **Table 4 (tr. 6)**: `UniHR` vs `w/o intra-fact MP` vs `w/o inter-fact MP` trên `FBHE (Nested)`, `WD50K s/o (HKG)` *(ghi chú rõ lỗi in ấn cột gốc `DB15K (H)`)*, và `wikidata12k (TKG)`.
- **Text-box nhãn dán cạnh khối trên hình (Callout labels):**
  - Cạnh `w/o intra-fact` (Table 4): `Nested KG tụt mạnh nhất (0.793 -> 0.754)`
  - Cạnh `w/o inter-fact` (Table 4): `HKG & TKG tụt mạnh nhất (0.348 -> 0.338)`
  - Cạnh Fig. 4(b) & Fig. 5 (`wikimix`): `Joint Training giảm Mean Rank 17.1% (HKG) & 39.7% (TKG)`
  - Cạnh Fig. 6 (`WD50K`): `10.55M params / 23.4h (nhẹ hơn StarE 48h, HyperSAT >80h)`
- **Mạch nói chuẩn "Một là / Hai là" (Speaker Notes):**
  - **Một là (Kiểm chứng 2 giả thuyết kiến trúc của UniHR):**
    - *Giả thuyết 1 - Hai tầng truyền tin bổ trợ theo loại KG (Table 4):* Bỏ `intra-fact MP` làm **Nested KG (`FBHE`)** sụt mạnh nhất (`0.793 -> 0.754`), trong khi bỏ `inter-fact MP` lại đánh mạnh nhất vào **HKG (`WD50K s/o`: `0.348 -> 0.338`)** và **TKG (`wikidata12k`: `0.334 -> 0.319`)**. Điều này giải thích tại sao kiến trúc chỉ có 1 tầng (như GRAN hay StarE) không thể tối ưu đồng đều trên nhiều loại KG.
    - *Giả thuyết 2 - Thống nhất tạo ra giá trị cộng hưởng (Fig. 4-5):* Khi huấn luyện chung trên đồ thị lai `wikimix` (gộp WikiPeople + wikidata12k, đã lọc bỏ rò rỉ dữ liệu), **Mean Rank giảm tới 17.1% trên HKG và 39.7% trên TKG**, đồng thời hình t-SNE (Fig. 5) cho thấy các cụm thực thể tách biệt rõ rệt nhất.
  - **Hai là (Hiệu quả tính toán & Giới hạn còn bỏ ngỏ):**
    - `2.1` *Hiệu quả vượt trội (Fig. 6):* Nhờ không lưu bảng tham số cho nút $f$ và $e_r$ kết hợp subgraph sampling, trên `WD50K`, UniHR chỉ tốn **10.55M tham số và 23.4 giờ** - gọn nhẹ hơn rất nhiều so với `StarE` (`10.81M / 48.0h`), `HAHE` (`42.35M / 29.2h`), và `HyperSAT` (`41.03M / >80h`).
    - `2.2` *Giới hạn thực tế của UniHR:* Cần đóng băng entity embeddings và đặt $\omega_{\text{nested}} = 0$ để tránh overfitting khi chạy Triple Prediction trên tập Nested nhỏ; nhạy với lựa chọn Decoder trên `FBHE`; và **quan trọng nhất: UniHR quay lại giả định Transductive** (chưa xử lý được thực thể/quan hệ chưa thấy như MetaNIR).
  - **Chuyển tiếp sang Phần 4:** Ta vừa đi hết kiến trúc của cả 5 mô hình từ 2020 đến 2026. Trước khi đọc các bảng điểm số, câu hỏi sống còn của Phần 4 là: *trong rừng số liệu giữa 5 bài báo, những con số nào thực sự so sánh trực tiếp được với nhau, và những cặp nào là "bẫy" tuyệt đối không được ghép chéo?*
