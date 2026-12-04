# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO) cho baseline và tất cả các vòng train.
- **Bộ test:** 30 ảnh, 96 box: 80 `car`, 7 `truck`, 9 `pedestrian`. Bộ test được chốt ở commit `704f836` trước khi train và giữ nguyên qua các vòng.
- **Cách chọn 20 ảnh vòng 0:** Dùng `al.py init --seed 42` để lấy ảnh trải đều qua 7 đoạn ghi trong pool, mỗi đoạn 2–3 ảnh và các ảnh cùng đoạn cách nhau ít nhất 3 giây. Cách chọn này giúp tránh lấy nhiều khung hình liền nhau và bao quát nhiều cảnh hơn.
- **Quy ước bổ sung khi gán nhãn:** Không có. Tôi áp dụng [guideline của lab](docs/GUIDELINE.md) nhất quán cho bộ test và các vòng train.

## 2. Kết quả từng phase

Bảng lấy từ [kết quả tổng hợp](results/summary.md). Mỗi vòng train lại từ cùng weight ban đầu trên tập nhãn tích lũy, với 50 epoch, `imgsz=640` và `freeze=23`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.569 | 0.776 | 0.792 | 0.784 | 0.884 | 0.183 | 0.639 |
| round0 | 20 | 0.418 | 0.841 | 0.771 | 0.804 | 0.887 | 0.146 | 0.222 |
| round1 | 35 | 0.610 | 0.872 | 0.781 | 0.824 | 0.905 | 0.255 | 0.668 |
| round2 | 50 | 0.644 | 0.843 | 0.781 | 0.811 | 0.927 | 0.354 | 0.652 |

## 3. Từng vòng active learning

Số ảnh tính theo danh sách model chọn; số box lấy từ thống kê import. Điểm bất định lấy từ `scores.csv` của vòng trước.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 48 / 6 / 1 / 10 / 13 | `d19_124.jpg` (0,9289): model gợi ý cả `car` và `truck` ở gần như cùng một vị trí, cho thấy dự đoán lớp không nhất quán. |
| round2 | 15/15 | 32 / 2 / 1 / 1 / 6 | `d19_019.jpg` (0,8793): cũng có cặp box `car` và `truck` gần trùng, cần soát để chỉ giữ một box đúng lớp. |

## 4. Phân tích

- **So sánh với baseline COCO:** mAP50 giảm từ 56,86% xuống 41,85% ở vòng 0, sau đó tăng lên 60,95% ở vòng 1 và 64,43% ở vòng 2. Từ baseline đến vòng 2, AP50 của `car` tăng từ 88,42% lên 92,73%, `truck` từ 18,28% lên 35,37%, và `pedestrian` từ 63,89% lên 65,20%. Vòng 2 có mAP50 cao nhất, nhưng F1 ở ngưỡng 0,25 thấp hơn vòng 1 (0,811 so với 0,824).
- **Theo lớp:** `truck` cải thiện nhiều nhất so với baseline (+17,10 điểm phần trăm theo số chưa làm tròn), nhưng vẫn có AP50 thấp nhất. Một giả thuyết là số nhãn `truck` ít hơn nhiều so với `car` (12 so với 122 box trong 50 ảnh train), và hai lớp dễ nhầm ở các cảnh xe nhỏ hoặc chỉ thấy một phần. `pedestrian` cải thiện ít nhất so với baseline. Vòng 0 không có nhãn người; sau khi thêm 2 box người ở vòng 1, AP50 phục hồi, nhưng đây chưa đủ bằng chứng để quy toàn bộ mức tăng cho hai box này. Ở vòng 2, cả 9 nhãn người trong test vẫn không được ghép với dự đoán đúng lớp ở ngưỡng tin cậy 0,25.
- **Ví dụ bỏ sót — `d19_266.jpg`:** Ảnh có 3 nhãn `pedestrian`, nhưng vòng 2 không có dự đoán `pedestrian` từ 0,25. Những người này đứng sát xe đỗ và phần nền khá tối; đó có thể là một nguyên nhân, cùng với số mẫu người ít trong tập train.
- **Ví dụ nhận nhầm — `d19_266.jpg`:** Vòng 2 dự đoán thêm một box `car` với độ tin cậy 0,3598 tại vùng x ≈ 209–259, y ≈ 138–168. Box này không đạt IoU 0,50 với bất kỳ nhãn `car` nào trong ảnh. Nó bao trùm một phần vùng hai xe đỗ sát nhau; có thể model đã gộp các phần nhìn thấy của hai xe vào một box. Có thể đối chiếu hai ví dụ với [CSV dự đoán vòng 2](results/round2/test_predictions.csv) và [nhãn test](labels/test.xml).
- **Khác biệt về cách chọn ảnh:** Vòng 0 lấy ảnh theo độ phủ đoạn ghi, không dùng điểm model. Ở vòng 1 và 2, model ưu tiên ảnh có box với độ tin cậy gần 0,5, rồi lọc các ảnh quá gần theo thời gian hoặc gần trùng hình. Hai vòng này đưa vào các ca nhập nhằng như `car`/`truck`, nhưng cách chọn theo bất định không bảo đảm cân bằng lớp: vòng 2 vẫn không thêm nhãn người đi bộ.

CSV và ảnh preview chỉ hiện dự đoán từ 0,25; AP50 còn tính các dự đoán dưới ngưỡng này.

## 5. Giới hạn

- **Giới hạn của bộ test:** 30 ảnh chỉ đến từ ba đoạn ghi, nên kết quả chủ yếu phản ánh các cảnh này, không chứng minh model sẽ hoạt động tương tự ở đường, góc quay hay điều kiện ánh sáng khác. Với 7 box `truck` và 9 box `pedestrian`, chỉ vài dự đoán đổi đúng/sai cũng có thể làm chỉ số theo lớp biến động đáng kể.
- **Điểm dừng và bước tiếp theo:** Tôi dừng ở vòng 2 vì đã hoàn thành hai vòng active learning bắt buộc. Nếu có thêm hai giờ, tôi sẽ làm vòng 3 trên danh sách ảnh do model chọn, chú ý rà các ảnh có người đi bộ để bổ sung box bị bỏ sót. Sau đó, tôi sẽ train với cùng cấu hình và đánh giá trên bộ test đã chốt, đối chiếu AP50 với số trường hợp bỏ sót người đi bộ ở ngưỡng tin cậy 0,25.
