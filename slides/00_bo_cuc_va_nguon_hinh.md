# Link Prediction in N-ary Knowledge Graphs

Bản đề xuất để duyệt bố cục. 25 slide tính cả bìa và kết. Số trang nguồn dưới đây tính từ trang đầu của từng PDF. Các câu dẫn là lời nói của người trình bày.

## Ngôn ngữ thiết kế

Giữ tỷ lệ 16:9, nền trắng, dải xanh UET đầu trang, Inter đậm màu trắng và logo bên phải của [PDF mẫu](../Báo%20cáo%20cuối%20kì%20Data%20Mining.pptx.pdf). Dùng dòng nhỏ trên tiêu đề để ghi phần và tên mô hình. Tiêu đề lớn nêu câu hỏi hoặc cơ chế của riêng slide. Giữ màu gốc của hình và đặt nguồn sát mép dưới. Không thêm khung, bảng chú giải riêng hay đoạn giải thích bên cạnh.

Lấy trang 10, 18, 19 làm mốc. Đưa phần diễn giải dưới hình trang 10 vào lời nói. Chỉ dùng hình trang 18 một lần, bỏ lần lặp ở trang 20. Gộp hai nửa hình GRAN trang 15–16 về đúng Figure 2, phóng từng nửa khi nói. Thay nội dung bìa và câu dẫn còn sót từ chủ đề trầm cảm ở trang 1, 3. Đánh số 01–05 theo mục lục. Bỏ trang ngăn phần riêng để vào thẳng hình.

## Mở đầu

01. Bìa theo mẫu trang 1. Giữ logo, nền xanh, watermark. Dùng tên đề tài và thông tin nhóm đã xác nhận.
02. Mục lục theo trang 2. Năm tên phần trên nền trắng, số thứ tự dạng chữ đơn giản.

## 01. Giới thiệu

| Slide | Hình chiếu | Trình tự chỉ hình |
|---|---|---|
| 03. Một bộ ba cho biết điều gì? | [StarE Fig. 1, tr. 1](https://aclanthology.org/2020.emnlp-main.596.pdf#page=1) | So cùng một quan hệ trước và sau khi thêm qualifier. Chỉ thông tin bị bỏ sót nếu chỉ giữ bộ ba chính. |
| 04. Một sự kiện, ba cách biểu diễn | [Survey Fig. 2, tr. 3](https://aclanthology.org/2025.emnlp-main.1451.pdf#page=3) | Theo nét tím của Fact 1 qua role–value, hyperedge và hyper-relational. Phân biệt vai trò của thực thể với cách mô hình tính điểm. |
| 05. Einstein nhận bằng tiến sĩ ở đâu? | Phóng phần Fact 1 của hình 04 | Đề xuất che Uni. Zurich bằng dấu hỏi rồi mở lại. Biết person, degree, major, cần xếp hạng ứng viên cho institution. |

## 02. Tổng quan, đúng ba slide

Taxonomy xuất hiện ở đầu slide 06. Có thể chiếu lần lượt hai trạng thái trong cùng slide bằng thao tác hiện hình. Nếu xuất PDF tĩnh, đặt phần gốc cây gồm ba nhánh bên trái, PolygonE bên phải. Không thêm slide taxonomy, định vị hay so sánh ưu nhược điểm.

```text
06  Spatial Mapping                                        UET
    Survey Fig. 3                     PolygonE Fig. 3
    ba nhánh chính                    A_pos, A_neg và tâm O
    nguồn

07  Tensor Decomposition                                   UET

         GETD Fig. 1 trải ngang, đọc từ trái sang phải
         KB Tensor       Tucker       Tensor Ring

    nguồn

08  Neural Network                                         UET

               NeuInfer Fig. 1 chiếm toàn thân trang
                bộ ba và qualifiers đến final score

    nguồn
```

Các chữ mô tả vị trí trong phác thảo chỉ là chỉ dẫn dàn trang.

- **06**. [Survey Fig. 3, tr. 4](https://aclanthology.org/2025.emnlp-main.1451.pdf#page=4) và [PolygonE Fig. 3, tr. 4](https://cdn.aaai.org/ojs/20351/20351-13-24364-1-2-20220628.pdf#page=4). Nêu ba họ phương pháp, sau đó chỉ A_pos và A_neg. Hướng hình học khai thác vị trí tương đối. PolygonE mở rộng ý tưởng này sang đa giác trong không gian hyperbolic.
- **07**. [GETD Fig. 1, tr. 4](https://arxiv.org/pdf/2007.03988#page=4). Bắt đầu từ một ô tương ứng với một fact. Đi từ tensor gốc đến core tensor rồi Tensor Ring để giải thích cách hạn chế số tham số khi bậc tăng. Dùng toàn hình thay cho mảnh bên phải trong note. Không đi vào phép nhân tensor.
- **08**. [NeuInfer Fig. 1, tr. 4](https://aclanthology.org/2020.acl-main.546.pdf#page=4). Chỉ đường đi từ bộ ba và thông tin bổ sung tới hai điểm thành phần rồi điểm cuối. Nói ngắn về CNN, GNN và Transformer. Định vị HINGE, StarE, GRAN, MetaNIR theo nhánh của survey. Giới thiệu UniHR riêng như hướng thống nhất nhiều dạng fact. Không gán UniHR vào cây gốc.

## 03. Chi tiết mô hình

| Slide | Nguồn | Câu hỏi dẫn dắt |
|---|---|---|
| 09–10. HINGE | [Fig. 1, tr. 2](https://exascale.info/assets/pdf/rosso2020www.pdf#page=2) → [Fig. 2, tr. 5](https://exascale.info/assets/pdf/rosso2020www.pdf#page=5) | Thành phần nào là bộ ba chính? CNN kết hợp bộ ba với từng qualifier ra sao? |
| 11–12. StarE | [Fig. 3 rồi Fig. 2, tr. 4](https://aclanthology.org/2020.emnlp-main.596.pdf#page=4) | Mô hình lấy thêm ngữ cảnh từ đâu? Qualifier thay đổi thông điệp truyền qua cạnh như thế nào? |
| 13–14. GRAN | [Fig. 1, tr. 1](https://aclanthology.org/2021.findings-acl.35.pdf#page=1) → [Fig. 2, tr. 3](https://aclanthology.org/2021.findings-acl.35.pdf#page=3) | Một fact trở thành đồ thị ra sao? Theo đường từ đầu vào bị che đến dự đoán, rồi chỉ cách loại cạnh tác động lên attention. |
| 15–16. MetaNIR | [Fig. 1, tr. 2](https://aclanthology.org/2025.coling-main.595.pdf#page=2) → [Fig. 2, tr. 4](https://aclanthology.org/2025.coling-main.595.pdf#page=4) | Khi gặp thực thể hoặc vai trò mới, mô hình còn dựa vào đâu? Theo các mẫu vị trí đến biểu diễn và cập nhật. |
| 17–18. UniHR | [Fig. 2, tr. 3](https://arxiv.org/pdf/2411.07019#page=3) → [Fig. 3, tr. 4](https://arxiv.org/pdf/2411.07019#page=4) | Đưa các loại fact về dạng chung thế nào? Thông tin đi trong một fact và giữa các fact ra sao? |

Đây là thứ tự trình bày theo câu hỏi nghiên cứu. MetaNIR và UniHR mở rộng bài toán theo hai hướng riêng. Không suy ra mỗi mô hình kế thừa mô hình ngay trước đó.

### Thứ tự chỉ hình khi thuyết trình

Các chỉ dẫn dưới đây dành cho người nói. Giữ nguyên hình tác giả trên màn chiếu.

- **HINGE, slide 10.** Theo nhánh CNN phía trên để nhận diện bộ ba chính, rồi nhánh dưới để thấy từng qualifier được ghép vào đâu. Dừng ở phép lấy min theo từng chiều trước khi chỉ điểm cuối.
- **StarE, slide 11–12.** Trên Figure 3, chỉ vị trí encoder trong toàn bộ luồng dự đoán. Sang Figure 2, lần theo các cặp qualifier đến quan hệ đã cập nhật rồi đến thông điệp gửi về nút chủ thể.
- **GRAN, slide 13–14.** Chọn một cạnh nối thuộc tính với giá trị ở Figure 1. Ở Figure 2, đi từ vị trí bị che đến lớp attention bên trái, tìm ô tương ứng với cạnh vừa chọn ở ma trận bên phải rồi quay lại đầu ra.
- **MetaNIR, slide 15–16.** Phân biệt support và query ở đồ thị mới. Đọc Figure 2 từ trái sang phải qua mẫu vị trí, biểu diễn ban đầu và hai bước cập nhật. Nếu có câu hỏi về mẫu vị trí, tham khảo [Figure 5, tr. 12](https://aclanthology.org/2025.coling-main.595.pdf#page=12) ngoài mạch slide chính.
- **UniHR, slide 17–18.** Theo một ví dụ HKG từ Figure 2 sang Figure 3. Chỉ nút đại diện cho fact, phân biệt thông tin truyền trong một fact và giữa các fact, rồi mới đến decoder.

Số hình và trang HINGE đã đối chiếu thêm với [bản lưu tại UniFR](https://folia.unifr.ch/documents/325395/files/rosso2020www_0.pdf#page=5). StarE, GRAN và MetaNIR dùng bản ACL Anthology. UniHR theo [arXiv v8](https://arxiv.org/pdf/2411.07019v8#page=4). Chưa đối chiếu trực tiếp bản trên ACM DL và AAAI OJS.

## 04. Kết quả thực nghiệm

19. [Survey Table 3, tr. 8](https://aclanthology.org/2025.emnlp-main.1451.pdf#page=8). Chọn các dòng dataset dùng trong báo cáo, chỉ vào arity và quy mô. Giới thiệu các tập mở rộng inductive khi đến slide 22.

20. [StarE Table 3, tr. 7](https://aclanthology.org/2020.emnlp-main.596.pdf#page=7). So HINGE với StarE trên các biến thể WD50K trong cùng bảng.

21. [UniHR Table 1, tr. 5](https://arxiv.org/pdf/2411.07019#page=5). Đối chiếu StarE, GRAN, UniHR theo cùng cột dự đoán. Không ghép số từ slide 20.

22. [MetaNIR Table 2, tr. 7](https://aclanthology.org/2025.coling-main.595.pdf#page=7). Tách kết quả inductive với 50 mẫu âm. Không xếp hạng chung với kết quả trên toàn bộ tập ứng viên.

Giữ header, tên phương pháp, đơn vị và chú thích cần thiết khi cắt bảng. Nếu cần dựng lại bảng gọn hoặc vẽ biểu đồ, xin duyệt riêng trước.

## 05. Thảo luận và kết

23. [StarE Fig. 4, tr. 8](https://aclanthology.org/2020.emnlp-main.596.pdf#page=8). Thêm qualifier có luôn giúp dự đoán tốt hơn? Đọc theo chiều dài statement, giới hạn kết luận trong thí nghiệm của tác giả.

24. [UniHR Fig. 4, tr. 7](https://arxiv.org/pdf/2411.07019#page=7). Huấn luyện chung có tác dụng ở đâu? Chốt bằng lời về ba vấn đề xuyên suốt gồm ngữ cảnh, khả năng xử lý thành phần mới và khả năng dùng chung biểu diễn.

25. Cảm ơn và hỏi đáp theo trang 27 của mẫu. Đồng bộ logo với bìa.

## Phạm vi duyệt

Chưa tạo hình, chưa sửa slide. Thao tác dự kiến gồm cắt, phóng, hiện lần lượt hình có sẵn và ghi nguồn. Dấu hỏi ở slide 05 là lớp chú thích mới cần duyệt. Các hình HSimplE, RAM, HyConvE, HyCubE và ảnh ứng dụng ở trang 26 được để ngoài mạch chính.

## Đối chiếu với 27 trang trong PDF nhóm

| Trang cũ | Thành phần đang có | Xử lý dự kiến |
|---|---|---|
| 1–3 | Bìa, mục lục, trang ngăn | Giữ nhận diện ở 01–02. Vào thẳng ví dụ ở 03. |
| 4–7 | Trang ngăn, cây ba cột, bảng và biểu đồ JF17K, thẻ tên mô hình | Dùng hình gốc ở 06–08. Bỏ biểu đồ dùng để khẳng định mạng neural tốt hơn nói chung. Trang 6 ghi Survey Table 2 cho MRR nhưng Table 2 của survey là độ phức tạp. |
| 8–12 | Trang ngăn, ví dụ, hình HINGE, hai trang thẻ so sánh | Giữ kiến trúc trang 10, lấy từ PDF gốc cho 10. Chuyển phần thực nghiệm sang 20. |
| 13–17 | Motivation, đồ thị GRAN, encoder, ma trận attention, ablation và thời gian chạy | Dùng đồ thị trang 14 và hai phần trang 15–16 ở 13–14. Giữ ablation làm tư liệu trả lời nếu được hỏi. |
| 18–20 | Ví dụ inductive, kiến trúc MetaNIR, ví dụ inductive lặp lại | Giữ hai hình khác nhau ở 15–16. |
| 21–22 | Hai trang ngăn | Thay bằng tiêu đề phần ngay trên trang nội dung. |
| 23–25 | Ma trận dày chữ, ba dòng tiến hóa, ba thẻ hướng mở | Chuyển các ý đối chiếu vào lời nói khi đọc hình 23–24. |
| 26–27 | Ba ảnh ứng dụng và trang cảm ơn | Không dùng ảnh minh họa chung về y tế, mạng xã hội và logistics. Giữ trang kết. |

StarE và UniHR chưa có cụm slide kiến trúc riêng trong bản PDF này. Đề xuất bổ sung bốn slide bằng hình từ hai paper gốc.
