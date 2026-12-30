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
