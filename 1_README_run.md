# Chạy ứng dụng DyGLib trên Windows

Hướng dẫn này chạy demo DyGFormer/dự đoán liên kết và phân tích đồ thị trên cùng một host và cổng.

## 1. Mở PowerShell tại thư mục repo

```powershell
cd "C:\Users\HP\Downloads\Phuong\DyGLib"
```

Nếu repo nằm ở thư mục khác, thay đường dẫn trên bằng đường dẫn thực tế.

## 2. Cài dependencies

Chỉ cần chạy bước này lần đầu hoặc sau khi cập nhật `requirements.txt`:

```powershell
py -m pip install -r requirements.txt
```

## 3. Kiểm tra model artifacts

Đảm bảo đã giải nén `wiki_talk_dygformer_artifacts.zip` tại thư mục repo, sao cho các file này tồn tại:

```text
wiki_talk_dygformer_artifacts\config.json
wiki_talk_dygformer_artifacts\node2id.json
wiki_talk_dygformer_artifacts\saved_models\DyGFormer_seed0.pth
```

## 4. Tính trước metrics đồ thị

Chạy bước này lần đầu hoặc sau khi thay đổi `edges_filtered.csv` hay bộ độ đo. Metrics được lưu đầy đủ vào `graph_analysis_metrics.csv`; dashboard chỉ nạp file này, không tính lại centrality khi mở trang. Nếu CSV cũ thiếu cột clustering có hướng, lệnh sẽ tự tính lại.

```powershell
py compute_graph_metrics.py
```

## 5. Khởi chạy hai trang

```powershell
py run_all_webapps.py
```

Mở các trang dưới đây; chúng dùng chung host/cổng `127.0.0.1:5000`:

- Dự đoán liên kết theo thời gian bằng DyGFormer: <http://127.0.0.1:5000/>
- Phân tích đồ thị: <http://127.0.0.1:5000/graph/>

Dashboard phân tích có biểu đồ riêng cho degree, closeness, harmonic, betweenness, eigenvector, Katz, PageRank, HITS và clustering coefficient. Clustering coefficient dùng công thức có hướng của NetworkX (Fagiolo), không trọng số; dashboard hiển thị cả hệ số từng node và trung bình toàn mạng.

Trang dự đoán có bộ lọc thời gian (UTC), tên/ID, bậc ra, bậc vào, tổng bậc, tập node hoạt động/toàn bộ, node đích đã liên kết và điểm tối thiểu. Bậc được tính trên đồ thị có hướng động tại t: chỉ cạnh xuất hiện trước t được giữ, mỗi cặp có hướng u→v chỉ tính một lần dù có nhiều tương tác lặp; tổng bậc = Out + In. Có thể sắp xếp theo điểm liên kết, bậc hoặc tên/ID và chọn số node cần hiển thị/chấm (mặc định 100; chọn **Tất cả** có thể chậm). Nhấn **Áp dụng bộ lọc** để cập nhật danh sách; **Xóa bộ lọc** để trở về thời điểm mới nhất. Nhấn **Chọn** ở một node để xếp hạng node đích theo điểm DyGFormer; các lựa chọn lọc và thời gian hiện tại được giữ nguyên. Mốc thời gian không cho phép chọn giai đoạn huấn luyện; tại thời điểm t, chỉ tương tác xảy ra trước t được dùng. DyGFormer bắt đầu nạp trong nền khi ứng dụng khởi động. Điểm sigmoid dùng để xếp hạng, không thay thế AP/AUC trong đánh giá offline.

Giữ cửa sổ terminal đang chạy. Nhấn `Ctrl+C` trong cửa sổ đó để dừng cả hai trang.

## Nếu cổng 5000 đang được sử dụng

Dừng lần chạy cũ bằng `Ctrl+C` trong terminal tương ứng, rồi chạy lại `py run_all_webapps.py`. Không cần khởi chạy từng trang riêng để dùng cả hai.
