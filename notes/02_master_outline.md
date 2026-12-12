# Đề cương Tổng thể: Dự đoán Liên kết trên Đồ thị Tri thức Đa nguyên & Siêu quan hệ (Master Outline)

Tài liệu này xác lập kiến trúc lập luận xuyên suốt cho cả **Bài trình bày 5 phần** và **Báo cáo cuối kỳ 5 chương (>= 30 trang)** theo yêu cầu tại [lecturer_req.txt](/home/dathoang/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/7554c5ba-23a7-4671-aadf-bfdee0dde7bd/scratch/lecturer_req.txt). Thiết kế tối ưu hoàn toàn cho **tính mạch lạc nhân quả, chiều sâu kỹ thuật, độ súc tích và tư duy hướng mục đích (purpose-first)**, không gò bó theo phân bổ phút trình bày.

Quy ước thuật ngữ thống nhất theo [01_terminology_and_notation.md](/mnt/lamviec/PROJECTS/Data%20Mining/notes/01_terminology_and_notation.md): luôn phân biệt tường minh **N-ary KG**, **HKG**, **TKG**, **Nested KG** và **HTKG**; tuyệt đối không dùng viết tắt `NKG` gây nhập nhằng.

---

## 1. Mạch Tự sự Nhân quả & Ba Trục Tiến hóa (Narrative Arc)

Thay vì tóm tắt rời rạc 6 bài báo độc lập, toàn bộ nghiên cứu được tổ chức thành một **dòng chảy giải quyết lỗ hổng liên hoàn**:
- **Bài Survey (Wei et al., EMNLP 2025)** đóng vai trò khung tham chiếu (bản đồ 3 hình thức hóa + 3 trường phái phương pháp + các kịch bản đặc biệt).
- **5 bài báo kỹ thuật** đại diện cho sự tiến hóa có chủ đích của nhóm **Neural Network-based** dọc theo **3 trục thiết kế cốt lõi**:
  1. **Trục 1 - Phạm vi mô hình hóa ngữ cảnh (Local vs. Global Context):** `HINGE` (CNN cục bộ trên từng bộ năm rời rạc) -> `StarE` (GNN lan truyền thông điệp toàn đồ thị, mở rộng từ CompGCN) -> `GRAN` (đồ thị sự kiện không đồng nhất với edge-biased attention cục bộ, bỏ GNN nặng nhưng hy sinh ngữ cảnh liên sự kiện).
  2. **Trục 2 - Giả định thế giới đóng sang thế giới mở (Closed-world Transductive -> Open-world Inductive):** Từ giới hạn phụ thuộc bảng tra cứu cố định của bộ ba transductive (`HINGE`, `StarE`, `GRAN`) -> `MetaNIR` (COLING 2025: học quy nạp cho cả thực thể và vai trò chưa thấy thông qua Role Graph 16 mẫu vị trí, Episodic Meta-learning và tái sử dụng GRAN làm bộ chấm điểm).
  3. **Trục 3 - Từ một lược đồ đơn lẻ sang biểu diễn phân tầng thống nhất (Single-schema HKG -> Unified Hierarchical Beyond-Triple KG):** Từ các mô hình chuyên biệt riêng rẽ cho HKG -> `UniHR` (AAAI 2026, công trình hậu-survey: tái định nghĩa reification không mất mát qua HiDR giữ nguyên bộ ba gốc $(h, r, t)$, kết hợp cả intra-fact GAT lẫn inter-fact circular-correlation GNN để thống nhất HKG, TKG, Nested KG, HTKG và Hybrid KG `wikimix`).

```mermaid
flowchart TD
    S["Survey: Wei et al. (EMNLP 2025)\nKhung 3 Hình thức hóa & 3 Trường phái"]
    S -->|"Định vị nhánh trọng tâm:\nHyper-Relational + Neural Networks"| A1

    subgraph AXIS1 ["Trục 1: Ngữ cảnh Cục bộ vs. Toàn đồ thị (Transductive HKG)"]
        A1["HINGE (WWW 2020)\nCNN 2D tách bộ ba + các bộ năm rời rạc\n(1-1 scoring, element-wise min)"]
        A2["StarE (EMNLP 2020)\nGNN toàn đồ thị + Transformer Decoder\n(+ chuẩn hóa benchmark WD50K)"]
        A3["GRAN (ACL Findings 2021)\nĐồ thị sự kiện 4 loại cạnh + Edge-biased Attention\n(bỏ GNN nặng, 1-N scoring cho mọi đỉnh)"]
        A1 -->|"Lỗ hổng: tách rời qualifier,\nthiếu ngữ cảnh toàn đồ thị,\n1-1 scoring & curriculum chậm"| A2
        A2 -->|"Lỗ hổng: GNN toàn đồ thị nặng,\ndecoder tuyến tính làm mờ cấu trúc cục bộ,\nchỉ dự đoán S/O"| A3
    end

    subgraph AXIS2 ["Trục 2: Thế giới đóng -> Thế giới mở (Inductive)"]
        B1["MetaNIR (COLING 2025)\nRole Graph 16 mẫu vị trí + Episodic Meta-learning\n+ GNN phân tầng + kế thừa GRAN scorer"]
    end

    subgraph AXIS3 ["Trục 3: Lược đồ đơn lẻ -> Thống nhất phân tầng (Post-Survey)"]
        C1["UniHR (AAAI 2026 - Hậu Survey)\nHiDR lossless giữ nguyên (h, r, t)\n+ HiSL (Intra-fact GAT & Inter-fact GNN)\nThống nhất HKG, TKG, Nested KG, HTKG"]
    end

    A3 -->|"Lỗ hổng thế giới đóng:\nkhông xử lý được unseen entity & unseen role\n(nhưng kiến trúc GRAN làm scorer rất mạnh)"| B1
    A2 -.->|"Kế thừa nhu cầu inter-fact GNN\nvà bài toán sạch hóa benchmark"| C1
    A3 -->|"Lỗ hổng phân mảnh & thiếu inter-fact MP:\nchỉ xử lý riêng HKG và bỏ qua lân cận liên sự kiện"| C1
    B1 -.->|"Hai biên giới SOTA song song:\nQuy nạp thế giới mở vs. Thống nhất đa dạng KG"| C1
```

---

## 2. Bản thiết kế Chi tiết 5 Phần (Bài trình bày -> Báo cáo Cuối kỳ >= 30 trang)

Báo cáo cuối kỳ tuân thủ nghiêm ngặt quy định hình thức trong [lecturer_req.txt](/home/dathoang/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/7554c5ba-23a7-4671-aadf-bfdee0dde7bd/scratch/lecturer_req.txt): viết bằng tiếng Việt học thuật chuẩn, font Times New Roman cỡ 13, giãn dòng 1.3, có mục lục, tối thiểu 30 trang nội dung, bám sát cấu trúc 5 phần của bài trình bày nhưng đào sâu toán học, bảng đối chiếu thực nghiệm đầy đủ và trích dẫn kiểm chứng trực tiếp từ PDF gốc.

### Phần 1 / Chương 1: Giới thiệu Bài toán và Chiến lược Lựa chọn Công trình

- **Mục tiêu cốt lõi:** Trả lời thuyết phục câu hỏi *vì sao đồ thị tri thức nhị phân không còn đủ, dự đoán liên kết trên sự kiện đa nguyên khó ở đâu, và vì sao nhóm chọn đúng 6 bài báo này*.
- **Nội dung trong Bài trình bày (Slide):**
  1. **Mở đầu (Title + Outline):** Tên đề tài, thành viên, cấu trúc 5 phần.
  2. **Bối cảnh & Định nghĩa bài toán:** Số liệu thực tế từ Freebase (> 1/3 thực thể và > 61% sự kiện là n-ary facts); định nghĩa hình thức KG nhị phân $(h, r, t)$, N-ary KG, arity $n$, đầu vào / đầu ra của bài toán Link Prediction.
  3. **Hạn chế của biểu diễn bộ ba nhị phân qua Ví dụ Albert Einstein (Hình tự vẽ `FIG-01`):** Đối chiếu $F_1$ (PhD Physics tại Uni. Zurich) và $F_1'$ (Bachelor Math tại ETH Zurich) để chứng minh thất thoát ngữ nghĩa khi hạ cấp về bộ ba, đồng thời chỉ ra nhược điểm của Reification (tăng đỉnh/cạnh ảo gây nhiễu) và Star-to-Clique (mờ ngữ cảnh thống nhất).
  4. **Các thách thức cốt lõi & Chiến lược chọn 6 bài báo:** Tổng kết 3 bài toán con (mô hình hóa cấu trúc bậc cao biến thiên arity, tổng quát hóa quy nạp thế giới mở, thống nhất nhiều dạng KG vượt bộ ba) -> giải thích chiến lược chọn 1 Survey làm khung + 5 bài đại diện 3 trục tiến hóa (đều đăng ở hội nghị hạng A*: WWW, EMNLP, ACL Findings, COLING, AAAI).
- **Mở rộng sang Báo cáo Cuối kỳ (Chương 1, ~4-5 trang):**
  - Trình bày đầy đủ định nghĩa toán học (Definitions 1-3 từ Survey §2.1), phân tích chi tiết cơ chế thất bại của 3 phương pháp hạ cấp về bộ ba trong HINGE (Basic, Reification, Relation Path) và S2C trong Survey (Appendix A).
  - Đưa bảng quy ước thuật ngữ và ký hiệu thống nhất (loại bỏ nhập nhằng `NKG`) cùng toàn bộ chuỗi ví dụ Albert Einstein xuyên suốt làm nền cho các chương sau.

### Phần 2 / Chương 2: Tổng quan các Hướng Nghiên cứu và Định vị 5 Công trình

- **Mục tiêu cốt lõi:** Dựng bức tranh toàn cảnh khoa học dựa trên Wei et al. (EMNLP 2025) để người nghe thấy rõ vị trí chính xác của từng mô hình nhóm phân tích, thay vì cảm giác chọn ngẫu nhiên.
- **Nội dung trong Bài trình bày (Slide):**
  1. **Ba dạng Hình thức hóa Sự kiện Đa nguyên (Hình tự vẽ `FIG-02`):** So sánh trực quan **Hyperedge**, **Role-Value Pair**, và **Hyper-Relational** trên cùng sự kiện $F_1$ của Einstein (đối chiếu ưu/nhược điểm từ Survey §2.2 & Table 6); giải thích vì sao Hyper-Relational trở thành chuẩn mực chiếm ưu thế.
  2. **Cây Phân loại 3 Trường phái Phương pháp (Survey Fig. 3 + định vị 5 bài):** Hiển thị gọn 3 nhánh (**Spatial Mapping**, **Tensor Decomposition**, **Neural Networks**) và các nhánh con của Neural (FCN, CNN, Transformer, GNN - General & Special Scenarios), đánh dấu nổi bật vị trí của **HINGE** (CNN), **StarE** (GNN General), **GRAN** (Transformer), **MetaNIR** (GNN Special - Inductive) và vùng mở rộng hậu-survey của **UniHR (AAAI 2026)**. *(Lý do súc tích không đi sâu vào Spatial Mapping & Tensor Decomposition được trình bày trong phần diễn giải miệng / Speaker Notes, không đưa lên thân slide).*
  3. **Slide Cầu nối sang Phần 3 (Hình tự vẽ `FIG-03`):** Bản đồ 3 trục tiến hóa kết nối 5 bài báo theo quan hệ nhân quả (cùng bản thu gọn góc slide cho Phần 3).
- **Mở rộng sang Báo cáo Cuối kỳ (Chương 2, ~6-7 trang):**
  - Tái hiện đầy đủ bảng so sánh 3 hình thức hóa (công thức, ưu, nhược, ngữ cảnh áp dụng) và cây phân loại đầy đủ gần 50 công trình từ Wei et al. (2025).
  - Phân tích định lượng ưu/nhược điểm và độ phức tạp không gian/thời gian (Table 1 & Table 2 của Survey) của cả 3 trường phái, dùng dữ liệu Table 4 của Survey làm bằng chứng vì sao nhánh Neural Network vượt trội và được chọn làm trọng tâm nghiên cứu sâu.

### Phần 3 / Chương 3: Phân tích và So sánh Tiến hóa 5 Phương pháp Trọng tâm

- **Mục tiêu cốt lõi:** Mổ xẻ cơ chế hoạt động (đầu vào -> kiến trúc -> hàm chấm điểm/mất mát -> phạm vi dự đoán) của 5 mô hình theo đúng mạch *lỗ hổng cũ -> đổi mới kiến trúc -> đánh đổi mới*, tuyệt đối không tóm tắt rời rạc từng bài.
- **Nội dung trong Bài trình bày (Slide):**
  1. **Trục 1A - HINGE (WWW 2020):** Đặt nền móng cho Hyper-Relational KG. Cơ chế CNN 2D song song (bộ ba $3 \times K$ và các bộ năm $5 \times K$) + `element-wise min` + Softplus loss (1-1 scoring). Chỉ ra điểm sáng (chứng minh giá trị của base triplet qua kiểm định Basic vs. Null Model) và 3 giới hạn (tách rời các qualifier, thiếu ngữ cảnh toàn đồ thị, 1-1 scoring + curriculum learning chậm).
  2. **Trục 1B - StarE (EMNLP 2020):** Chuyển sang ngữ cảnh toàn đồ thị. Cơ chế GNN lan truyền thông điệp mở rộng từ CompGCN (gộp qualifiers $\mathbf{h}_q$, trộn $\gamma$ vào $\mathbf{h}_r$, cập nhật nút theo hướng cạnh) + Transformer Decoder (1-N scoring). Chỉ ra đóng góp kép (kiến trúc GNN siêu quan hệ + phát hiện rò rỉ dữ liệu JF17K và tạo WD50K) và 2 giới hạn (encoder quá nặng 2-4 ngày trên V100; decoder tuyến tính bỏ qua cấu trúc cục bộ và chỉ dự đoán S/O).
  3. **Trục 1C - GRAN (ACL Findings 2021):** Đảo ngược đánh đổi bằng cách bỏ GNN toàn đồ thị. Biểu diễn sự kiện thành đồ thị không đồng nhất $2m+3$ đỉnh với đúng 4 loại cạnh và Edge-biased Fully-Connected Attention ($L=12$ tầng, `[MASK]` dự đoán mọi đỉnh). Chỉ ra bước nhảy (nhanh hơn StarE 9-10 lần, tương tác trực tiếp giữa mọi qualifier) và 2 giới hạn (mất ngữ cảnh liên sự kiện multi-hop; vẫn bị khóa trong thế giới đóng transductive).
  4. **Trục 2 - MetaNIR (COLING 2025):** Phá vỡ rào cản thế giới đóng (*Inductive*). Quy trình 4 bước: lấy mẫu Episode (relabel 30%-80% unseen) -> Role Graph Export (16 mẫu vị trí: 7 $m^z$ cùng sự kiện, 9 $m^w$ khác sự kiện) -> Khởi tạo phân tầng Unseen Role -> Unseen Entity -> GNN phân tầng 2 bước -> **tái sử dụng trực tiếp GRAN làm bộ chấm điểm**. Đánh đổi: hiệu năng trên `u_rel` vẫn khó nhất và mới giải quyết kịch bản thêm mới, chưa xử lý xóa sự kiện.
  5. **Trục 3 - UniHR (AAAI 2026 - Hậu Survey):** Phá vỡ rào cản phân mảnh lược đồ và kết hợp lại cả cục bộ lẫn toàn cục. Biểu diễn phân tầng không mất mát **HiDR** (3 lớp đỉnh $\mathcal{V}_a, \mathcal{V}_r, \mathcal{V}_f$, giữ nguyên bộ ba gốc $(h, r, t)$ trong $\mathcal{F}_a$, 3 lớp cạnh $\mathcal{F}_a, \mathcal{F}_c, \mathcal{F}_n$, Time2Vec cho mốc thời gian) + **HiSL** hai tầng (**Intra-fact GAT** + **Inter-fact Circular-correlation GNN** có trọng số hướng $\mathbf{W}_{\lambda(r)}$ và loại cạnh $\omega_{\tau(r)}$) + Masked Transformer / ConvE Decoder.
  6. **Bảng Tổng hợp Đối chiếu 5 Mô hình:** So sánh 1 trang trên 7 tiêu chí (Đầu vào, Mã hóa cục bộ, Mã hóa toàn cục, Bộ giải mã & Scoring, Phạm vi dự đoán, Thế giới đóng/mở, Phạm vi loại KG).
- **Mở rộng sang Báo cáo Cuối kỳ (Chương 3, ~10-12 trang):**
  - Trình bày đầy đủ toàn bộ hệ phương trình toán học đã kiểm chứng của từng mô hình (HINGE Softplus; StarE Eq. 5-7 & 2 ma trận COO; GRAN Eq. 1-5 & ma trận bias 4 loại cạnh; MetaNIR Eq. 1-10 & danh sách đầy đủ 16 mẫu vị trí; UniHR Eq. 1-6, Time2Vec & 2 chiến lược ConvE $s_h / s_f$).
  - Phân tích minh họa bước-qua-bước trên cùng chuỗi ví dụ Albert Einstein và kèm hình sơ đồ kiến trúc gốc đã đối chiếu (`figures/raw/*.png`).

### Phần 4 / Chương 4: Đánh giá Thực nghiệm và Phân tích Phản biện

- **Mục tiêu cốt lõi:** Không chỉ chép bảng điểm, mà trả lời sắc bén các câu hỏi của giảng viên: *độ đo là gì, dữ liệu có bẫy gì, các con số giữa các bài báo có so sánh trực tiếp được không, và thực nghiệm có thực sự chứng minh được luận điểm tác giả hay không*.
- **Nội dung trong Bài trình bày (Slide):**
  1. **Độ đo & Bộ dữ liệu - "Cú sốc Benchmark":** Trình bày ngắn gọn MRR, Hits@K, MR; thống kê trọng tâm JF17K, WikiPeople, WD50K (và biến thể 33/66/100), các tập mở rộng Inductive (`JF-Ext`, `WIKI-Ext`, `WD-Ext`) và đa loại KG của UniHR (`FBH/FBHE/DBHE`, `wikidata12k`, `WiKi-hy/YAGO-hy`, `wikimix`). Nhấn mạnh 2 phát hiện chất lượng dữ liệu: WikiPeople chỉ còn 2.6% hyper-relational sau lọc literal; JF17K có ~44.5% rò rỉ main triple ở tập test (khi làm sạch trong StarE Table 4, MRR giảm ~20 điểm).
  2. **Cảnh báo Tính Khả so sánh (Comparability Audit):** Chỉ rõ 3 rào cản khiến không thể ghép cơ học số liệu giữa các bài báo:
     - *Khác biệt giao thức lọc:* Strict Context-Aware Filtering (UniHR / HyperSAT 2025) vs. lọc theo main triple cũ -> giải thích vì sao StarE trên WD50K là `0.349` ở bài gốc nhưng là `0.309` trong bảng UniHR.
     - *Khác biệt tập ứng viên xếp hạng:* Full-ranking (HINGE, StarE, GRAN, UniHR) vs. 50 negative candidates (MetaNIR) -> không thể so sánh trực tiếp MRR `0.582` trên `WD-Ext` với `0.348` trên `WD50K`.
     - *Khác biệt mật độ n-ary:* `WD-Ext` (1.0% train / 2.0% test) và `WIKI-Ext` (2.1% / 2.9%) rất thưa sự kiện n-ary so với `JF-Ext` (54.0% / 21.0%).
  3. **Đối chiếu Kết quả trong Điều kiện Tương đương & Kiểm chứng Luận điểm Tác giả:**
     - *Transductive HKG (cùng strict filtering từ UniHR Table 1 + kết quả GRAN trên JF17K/WikiPeople-):* Xác nhận xu hướng tiến bộ HINGE -> StarE -> GRAN -> UniHR; hiệu năng StarE tách biệt ngày càng rõ khi tỷ lệ qualifier tăng trên WD50K(33 -> 66 -> 100); GRAN nhanh gấp 9-10x StarE nhưng chưa kiểm chứng trên WD50K.
     - *Inductive ILPN (MetaNIR Tables 2-4):* MetaNIR vượt mạnh toàn bộ LPN và ILP baselines trên cả Entity & Role prediction; Ablation chứng minh `-Update` làm sụp đổ nặng nhất (`0.582 -> 0.166` trên WD-Ext), tiếp theo là `-Meta-learning` và `-Role feature`.
     - *Unified Beyond-Triple & Hiệu quả (UniHR Tables 1-5, 10-11 & Fig. 6):* UniHR đạt SOTA/cạnh tranh trên cả HKG, Nested KG, TKG, HTKG; huấn luyện chung trên `wikimix` giảm MR `17.1%` (WikiPeople*) và `39.7%` (wikidata12k*); tham số gọn (`10.55M` trên WD50K, thời gian `23.4h` so với StarE `48.0h` và HyperSAT `>80h`).
  4. **Đánh giá Phản biện Độc lập của Nhóm:** Nêu rõ 4 nhận định có căn cứ (nhạy với decoder trên FBHE của UniHR; `u_rel` yếu của MetaNIR; hiệu ứng bão hòa >2 qualifiers của StarE; phát hiện sai sót biên tập nhỏ trong PDF gốc như nhãn `DB15K (H)` ở UniHR Table 4 hay phép tính `93.3%` thay vì `66.95%` ở MetaNIR Sec. 6.2).
- **Mở rộng sang Báo cáo Cuối kỳ (Chương 4, ~8-9 trang):**
  - Trình bày đầy đủ các bảng thống kê dữ liệu, bảng kết quả chính, bảng ablation study (GRAN-hete/homo/complete; MetaNIR Tables 3-4-7-8; UniHR Tables 1-5 & 10-11), bảng phân tích phần cứng/thời gian/tham số, kèm phần kiểm chứng sai số biên tập của từng bài báo gốc.

### Phần 5 / Chương 5: Kết luận, Xu hướng và Khoảng trống Nghiên cứu

- **Mục tiêu cốt lõi:** Đúc kết tri thức rút ra từ hành trình 2020-2026 và chỉ rõ những bài toán thực sự còn bỏ ngỏ cho nghiên cứu tương lai.
- **Nội dung trong Bài trình bày (Slide):**
  1. **Tổng kết 3 Quy luật Tiến hóa:** (1) Bảo toàn bộ ba chính nhưng không tách rời cấu trúc nội bộ qualifiers; (2) Kết hợp hài hòa hai tầng cục bộ (*intra-fact*) và toàn đồ thị (*inter-fact*) với chi phí hợp lý; (3) Dịch chuyển từ mô hình khép kín đơn lược đồ sang quy nạp thế giới mở và thống nhất đa loại KG.
  2. **Các Khoảng trống Nghiên cứu Chưa được Giải quyết (từ Survey §6 & 5 bài):**
     - *Chưa có mô hình "Inductive + Unified":* MetaNIR giải quyết quy nạp nhưng chỉ cho N-ary KG tĩnh; UniHR thống nhất đa dạng KG nhưng vẫn là transductive.
     - *LLM cho N-ary / Hyper-Relational KG:* Survey §6.1 chỉ ra hai rào cản lớn là tuần tự hóa cấu trúc bậc cao và giới hạn độ dài ngữ cảnh khi xếp hạng toàn tập ứng viên.
     - *Đồ thị biến động hai chiều (Continual / Dynamic + Deletion):* Cả Survey §6.2 và MetaNIR §8 đều nhấn mạnh chưa xử lý việc xóa/chỉnh sửa sự kiện sai lệch và học liên tục chống quên thảm khốc.
     - *Tính diễn giải (Explainability) & Dữ liệu đa phương thức / Literals:* Hầu hết 5 bài vẫn lọc bỏ literals (số, văn bản, ảnh) và dựa vào mạng nơ-ron hộp đen (Survey §6.3 gợi mở causal attribution & counterfactual analysis).
     - *Chuẩn hóa Benchmark:* Cần các bộ benchmark inductive có mật độ n-ary thực sự cao, đánh giá full-ranking với strict context-aware filtering.
- **Mở rộng sang Báo cáo Cuối kỳ (Chương 5, ~3-4 trang):**
  - Tổng hợp ma trận năng lực hiện tại vs. yêu cầu thực tiễn; đề xuất hướng nghiên cứu kế thừa cụ thể (ví dụ ghép cơ chế Role Graph quy nạp của MetaNIR vào đồ thị phân tầng HiDR của UniHR) và danh mục tài liệu tham khảo chuẩn học thuật.

---

## 3. Hệ thống Câu nối Nhân quả (Explicit Causal Transitions)

### 3.1. Chuyển tiếp giữa 5 Phần của Bài trình bày & Báo cáo
- **Phần 1 -> Phần 2:** *"Khi đã thấy rõ biểu diễn bộ ba nhị phân đánh mất ngữ cảnh quan trọng của các sự kiện đa nguyên, câu hỏi đầu tiên đặt ra là: cộng đồng nghiên cứu đã hình thức hóa các sự kiện bậc cao như thế nào, và có những trường phái mô hình nào để dự đoán liên kết trên chúng?"*
- **Phần 2 -> Phần 3:** *"Từ bản đồ tổng quan của Wei et al. (2025), nhánh Neural Network trên nền tảng Hyper-Relational nổi lên vượt trội về độ chính xác. Tuy nhiên, ngay trong nhánh này, các kiến trúc không ra đời độc lập mà kế thừa và khắc phục lỗ hổng trực tiếp của nhau dọc theo 3 trục tiến hóa."*
- **Phần 3 -> Phần 4:** *"Các đổi mới kiến trúc từ HINGE, StarE, GRAN cho tới MetaNIR và UniHR đều rất thuyết phục về mặt cơ chế. Nhưng liệu các cải tiến đó có thực sự tạo ra bước nhảy về hiệu năng trên dữ liệu thực, và những con số công bố giữa các bài báo có thực sự so sánh sòng phẳng với nhau được không?"*
- **Phần 4 -> Phần 5:** *"Nhìn xuyên suốt các con số thực nghiệm và những giới hạn lộ diện qua kiểm định chặt chẽ, ta có thể rút ra những quy luật phát triển cốt lõi của lĩnh vực trong giai đoạn 2020-2026 và những khoảng trống mở lớn nhất còn đang chờ lời giải."*

### 3.2. Chuyển tiếp Nhân quả giữa 5 Mô hình Trọng tâm (trong Phần 3)
- **HINGE -> StarE:** *"HINGE chứng minh được việc giữ nguyên bộ ba chính tốt hơn hẳn biểu diễn phẳng, nhưng lại tách từng cặp qualifier thành các bộ năm độc lập rồi lấy min, đồng thời bỏ qua hoàn toàn ngữ cảnh từ các sự kiện lân cận trên đồ thị. StarE ra đời để đưa cơ chế lan truyền thông điệp GNN trực tiếp lên đồ thị siêu quan hệ."*
- **StarE -> GRAN:** *"StarE bổ sung thành công ngữ cảnh toàn đồ thị và làm sạch benchmark bằng WD50K, nhưng phải trả giá bằng bộ mã hóa GNN rất nặng và một Transformer decoder tuyến tính hóa làm mờ cấu trúc cục bộ của từng cặp qualifier. GRAN đặt câu hỏi ngược lại: nếu bỏ hẳn GNN toàn đồ thị và tập trung mô hình hóa sắc nét đồ thị không đồng nhất ngay bên trong từng sự kiện thì sao?"*
- **GRAN -> MetaNIR:** *"GRAN vượt StarE cả về độ chính xác lẫn tốc độ (nhanh gấp 9-10 lần) và dự đoán được mọi đỉnh, nhưng cùng với HINGE và StarE, cả ba đều bất lực khi thực thể hoặc vai trò mới xuất hiện ngoài tập huấn luyện. MetaNIR tận dụng chính GRAN làm bộ chấm điểm cốt lõi, đồng thời xây dựng tầng trích xuất Role Graph 16 mẫu vị trí và Episodic Meta-learning phía trước để mở khóa bài toán quy nạp thế giới mở."*
- **StarE & GRAN -> UniHR (nhánh song song với MetaNIR):** *"Trong khi MetaNIR mở rộng theo chiều thế giới mở trên N-ary KG, thì thế giới thực còn đối mặt với một phân mảnh khác: các sự kiện siêu quan hệ (HKG), thời gian (TKG) và lồng nhau (Nested KG) vốn phải dùng các mô hình rời rạc, và chính GRAN cũng bỏ qua ngữ cảnh liên sự kiện. Công trình hậu-survey UniHR (AAAI 2026) quay lại giải bài toán gốc bằng biểu diễn phân tầng không mất mát HiDR và học hai tầng HiSL kết hợp cả intra-fact lẫn inter-fact."*

---

## 4. Bộ 10 Câu hỏi Chuẩn bị Phản biện (QA Defense Preparation)

Mọi câu trả lời dưới đây đều bám sát tuyệt đối số liệu và lập luận đã xác minh từ 6 bài báo gốc.

1. **Tại sao nhóm chỉ chọn đi sâu vào 5 mô hình thuộc nhánh Neural Network mà không phân tích chi tiết Spatial Mapping hay Tensor Decomposition?**
   - *Căn cứ (Survey Wei et al. 2025, Table 1, §3.5-3.6 & Table 4):* Spatial Mapping (như m-TransH, RAE) có độ phức tạp thấp nhưng năng lực biểu diễn hạn chế và đạt điểm thấp nhất (m-TransH chỉ đạt MRR `0.102`, RAE `0.310` trên JF17K; survey khuyến nghị không nên dùng trừ khi ưu tiên tốc độ cực đoan). Tensor Decomposition (như HypE, S2S, GETD) có nền tảng lý thuyết đẹp và diễn giải cấu trúc tốt nhưng độ phức tạp bùng nổ theo arity, nhiều tham số và nhiều phương pháp như GETD chỉ xử lý được arity cố định (MRR tốt nhất S2S là `0.528` trên JF17K, vẫn thua xa nhóm Neural như GRAN `0.656` và HAHE `0.668`). Do đó, đi sâu vào Neural Network mang lại giá trị học thuật và thực tiễn cao nhất.

2. **HINGE (2020) khẳng định Reification tạo thực thể ảo làm nhiễu và giảm hiệu năng, vậy tại sao UniHR (2026) lại dùng HiDR có đỉnh sự kiện trừu tượng $f$ mà vẫn đạt SOTA?**
   - *Căn cứ (HINGE §2.1, Table 3 vs. UniHR Def. 1, §3.1-3.2):* Reification cổ điển mà HINGE phê phán (như CVT trong Freebase) **xóa bỏ** bộ ba gốc $(h, r, t)$ để thay bằng các bộ ba nhân tạo xoay quanh đỉnh ảo, đồng thời cấp phát vector nhúng độc lập cho hàng trăm nghìn đỉnh ảo khiến tham số phình to và phá vỡ đường đi ngắn 1 bước giữa $h$ và $t$. Ngược lại, **HiDR của UniHR** khắc phục trọn vẹn cả 3 điểm yếu này: (a) **giữ nguyên vẹn bộ ba gốc** $(h, r, t)$ trong $\mathcal{F}_a$; (b) **không cấp bảng embedding riêng** cho $\mathcal{V}_f$ hay $\mathcal{V}_r$ mà suy trực tiếp $\mathbf{h}_f$ qua 1-layer MLP từ $[\mathbf{h}_h; \mathbf{h}_r; \mathbf{h}_t]$ (chỉ tăng thêm đúng 3 vector quan hệ kết nối); (c) phân biệt tường minh 3 loại cạnh (`atomic`, `connected`, `nested`) bằng trọng số học được $\omega_{\tau(r)}$ khi lan truyền thông điệp.

3. **Tại sao kết quả của StarE trên WD50K trong bài StarE gốc (MRR `0.349`, H@1 `0.271`, H@10 `0.496`) lại cao hơn khá nhiều so với bảng kết quả của UniHR (`0.309`, `0.234`, `0.452`)?**
   - *Căn cứ (UniHR Experiment Settings, tr. 5 & Table 1):* Do sự khác biệt về **giao thức lọc (filtering setting)**. Với truy vấn $((h, r, ?), \{(k_i: v_i)\})$, các bài báo đời cũ thường lọc lỏng theo toàn bộ sự kiện khớp bộ ba chính $(h, r, ?)$ trong tập huấn luyện (bất kể qualifiers khác nhau), khiến nhiều ứng viên gây nhiễu bị loại sớm và điểm xếp hạng bị nâng lên. UniHR (và HyperSAT 2025 mà UniHR tái trích kết quả) áp dụng **Strict Context-Aware Filtering**: chỉ lọc các ứng viên khớp đồng thời cả bộ ba chính lẫn toàn bộ tập qualifiers (hoặc timestamp).

4. **MetaNIR đạt MRR `0.582` và Hits@10 `90.1%` trên WD-Ext, cao hơn hẳn `0.348` của UniHR trên WD50K. Có thể kết luận MetaNIR dự đoán chính xác hơn UniHR không?**
   - *Căn cứ (MetaNIR §6.1, Table 1 & Table 2):* **Tuyệt đối không thể so sánh trực tiếp**, vì hai nguyên nhân then chốt: (1) **Giao thức xếp hạng khác nhau:** UniHR xếp hạng trên toàn bộ tập thực thể (full-ranking trên 47,155 thực thể của WD50K), còn MetaNIR chỉ xếp hạng đáp án đúng trong **50 ứng viên âm lấy mẫu ngẫu nhiên** (50-negative ranking), khiến MRR và Hits@10 dễ đạt mức rất cao; (2) **Bản chất dữ liệu khác nhau:** `WD-Ext` có tỷ lệ sự kiện n-ary thực sự rất thấp (chỉ `1.0%` ở tập train và `2.0%` ở tập test query, chủ yếu là binary triples), trong khi WD50K có `13.6%` hyper-relational facts với arity tới 67.

5. **Trong bảng kết quả gốc của HINGE (Table 2), trên WikiPeople (Head/Tail), mô hình triple-only ConvE (Basic - bỏ sạch qualifiers) đạt MRR `0.4781` và H@10 `0.6533`, nhỉnh hơn cả HINGE (`0.4763` và `0.5846`). Vậy qualifiers có thực sự hữu ích không?**
   - *Căn cứ (HINGE Table 1-3 & StarE §5):* Hiện tượng này phản ánh **khiếm khuyết của bộ dữ liệu WikiPeople**, không phải sự vô dụng của qualifiers. Sau khi lọc bỏ literals, WikiPeople chỉ còn đúng **2.6%** sự kiện có qualifiers (971/37,568 ở tập test), và ~80% trong số ít ỏi đó chỉ có đúng 1 qualifier, nên điểm trung bình bị chi phối gần như hoàn toàn bởi triple-only facts. Ngược lại, trên **JF17K** (nơi 57.6% tập test là hyper-relational), HINGE vượt ConvE Basic tới **+41.45%** trung bình; và trên chuỗi **WD50K(33 -> 66 -> 100)** của StarE, khoảng cách H@1 giữa mô hình dùng qualifiers và bỏ qualifiers tăng mạnh từ `+4.1` lên `+6.8` và `+8.9`, thậm chí H@1 của StarE (H) trên WD50K(100) là `0.588` vượt cả H@10 của StarE (T) (`0.584`).

6. **GRAN chứng minh rằng bỏ hẳn GNN encoder trên toàn đồ thị vẫn vượt StarE về độ chính xác và nhanh gấp 9-10 lần. Vậy GNN toàn đồ thị (inter-fact message passing) có thực sự thừa thãi không?**
   - *Căn cứ (GRAN §6, Appendix C vs. UniHR Table 4):* Không thừa thãi. Thứ nhất, GRAN chỉ báo cáo trên JF17K (chứa 44.5% test leakage theo StarE) và WikiPeople/WikiPeople- (chỉ 2.6% hyper-relational), **chưa hề đánh giá trên WD50K** trong bài gốc (khi UniHR/HyperSAT đánh giá lại GRAN trên WD50K dưới strict filtering, GRAN đạt s/o MRR `0.329`, thấp hơn UniHR `0.348`). Thứ hai, kiểm định ablation của **UniHR (Table 4)** chứng minh trực tiếp vai trò bổ trợ của hai tầng: bỏ `inter-fact MP` gây suy giảm mạnh nhất trên HKG WD50K (`0.348 -> 0.338`) và TKG wikidata12k (`0.334 -> 0.319`), trong khi bỏ `intra-fact MP` gây suy giảm mạnh nhất trên Nested KG FBHE (`0.793 -> 0.754`).

7. **Trong thí nghiệm độ dài sự kiện của StarE (Fig. 4), hiệu năng bão hòa sau 2 qualifiers. Nguyên nhân do mô hình hay do dữ liệu?**
   - *Căn cứ (StarE §6.3, Fig. 4 & Appendix A):* Có sự đóng góp của cả hai yếu tố. Về dữ liệu, `99.9%` sự kiện của WD50K có `<= 5` qualifiers và phân bố tập trung áp đảo ở 1-2 qualifiers (chỉ 114 sự kiện có > 5 qualifiers). Về mô hình, StarE cộng gộp (`sum`) toàn bộ vector cặp qualifier thành một vector duy nhất $\mathbf{h}_q$ trước khi trộn với $\mathbf{h}_r$, nên khi số lượng qualifier tăng cao, thông tin chi tiết của từng cặp dễ bị hòa loãng; tuy vậy StarE vẫn ổn định hơn nhiều so với Transformer thuần (bị suy giảm hiệu năng khi $n$ tăng).

8. **MetaNIR không dùng văn bản mô tả thực thể, vậy làm sao nó suy ra được ngữ nghĩa của unseen entity và unseen role? Đâu là điểm yếu lớn nhất của cơ chế này?**
   - *Căn cứ (MetaNIR §4.2, Table 3, Table 5 & §8):* MetaNIR dựa vào giả định rằng các mẫu vị trí cấu trúc (*position patterns*) giữa các vai trò trong đồ thị hỗ trợ $\mathcal{T}_{sup}$ mang tính phổ quát bất biến giữa đồ thị huấn luyện và đồ thị mới. Ví dụ trên WD-Ext (Table 5), cơ chế này tự đưa unseen role `performer` lại gần seen role `cast member` (cosine `0.417`) và xa `tributary` (`-0.164`). Điểm yếu lớn nhất lộ rõ ở **Table 3 (WD-Ext)**: khi truy vấn rơi vào trường hợp chỉ khuyết vai trò mới (`u_rel`), MRR của MetaNIR chỉ đạt `0.283` (so với `0.633` ở `u_ent` và `0.549` ở `u_both`), cho thấy suy luận thuần cấu trúc vẫn khó phân biệt tinh tế các unseen roles hiếm kết nối; ngoài ra tác giả cũng ghi nhận chưa xử lý việc xóa sự kiện sai lệch và dữ liệu đa phương thức.

9. **Trong UniHR, tại sao kết quả Triple Prediction trên FBHE của UniHR + Transformer (MRR `0.793`) lại thua NestE (`0.851`), và điều đó nói lên gì về kiến trúc UniHR?**
   - *Căn cứ (UniHR tr. 6 & Appendix A, Table 7):* Đây là minh chứng cho độ nhạy với lựa chọn decoder và nguy cơ overfitting trên tập Nested KG nhỏ (FBHE chỉ có 34,941 nested facts). Ở bài toán Triple Prediction, nhóm tác giả đã phải đóng băng entity embeddings từ Base LP và đặt $\omega_{\text{nested relation}} = 0$ để chống overfitting; và khi thay Masked Transformer Decoder bằng **ConvE Decoder** (Appendix A, Table 7), `UniHR + ConvE` lập tức đạt MRR **`0.909`** và H@10 `0.986` trên FBHE, vượt xa NestE (`0.851`). Điều này cho thấy sức mạnh cốt lõi nằm ở tầng biểu diễn phân tầng HiDR + HiSL, còn tầng decoder cần chọn linh hoạt theo quy mô bài toán.

10. **Trong quá trình đọc kiểm chứng trực tiếp 6 bản PDF gốc, nhóm có phát hiện bất nhất hoặc sai sót nào trong chính các bài báo gốc không?**
    - *Căn cứ (Kiểm chứng trực tiếp tại `00a`, `00b`, `00c`):* Có nhiều lỗi biên tập đáng lưu ý đã được nhóm kiểm chứng chéo để không chép nhầm vào báo cáo:
      - **UniHR Table 4:** Cột giữa in nhầm nhãn là `DB15K (H)`, nhưng kiểm tra Table 8 (9 bộ dữ liệu không có DB15K) và đối chiếu cặp số `0.348 / 0.482` khẳng định đây chính là **`WD50K` (s/o)** ở Table 1. Ngoài ra thân bài tr. 7 đảo nhãn tham chiếu giữa Fig. 4(a) và 4(b).
      - **MetaNIR §6.2 (tr. 8891):** Bài báo tính mức tăng tương đối MRR trên WIKI-Ext là `93.3%`, nhưng phép tính đúng từ Table 2 là $(0.591 - 0.354)/0.354 = \mathbf{66.95\%}$.
      - **Survey Table 11 (tr. 28566):** Trên cột WikiAnimals, giá trị Hits@1 in lớn hơn Hits@10 ở cả StarE (`0.233 > 0.215`) và HANCL (`0.288 > 0.258`).
      - **HINGE Table 1 & §4.4:** Văn bản §4.4 ghi tập test JF17K có `73.6%` hyper-relational facts, mâu thuẫn với Table 1 và §4.3.1 là `57.6%` (`14,151 / 24,568`).
