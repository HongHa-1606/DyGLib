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

## 4. Khởi chạy hai trang

```powershell
py run_all_webapps.py
```

Mở các trang dưới đây; chúng dùng chung host/cổng `127.0.0.1:5000`:

- Demo DyGFormer và dự đoán liên kết: <http://127.0.0.1:5000/>
- Phân tích đồ thị: <http://127.0.0.1:5000/graph/>

Giữ cửa sổ terminal đang chạy. Nhấn `Ctrl+C` trong cửa sổ đó để dừng cả hai trang.

## Nếu cổng 5000 đang được sử dụng

Dừng lần chạy cũ bằng `Ctrl+C` trong terminal tương ứng, rồi chạy lại `py run_all_webapps.py`. Không cần khởi chạy từng trang riêng để dùng cả hai.
