# Traffic Safety · Streamlit

Mở PowerShell trong thư mục chứa app.py, rta_model.py và rta.csv. Trên máy mới, cài các thư viện trước bằng lệnh `python -m pip install -r requirements.txt`. Bản này được kiểm tra trên Python 3.15.3.

Chạy `python app.py` và mở http://127.0.0.1:8502. Dùng Ctrl+C trong cửa sổ chạy ứng dụng để dừng. Nếu cổng đang bận, mở ứng dụng đang chạy hoặc dùng `python -m streamlit run app.py --server.port 8503`.

Giữ thư mục .streamlit khi sao chép để dùng đúng phông chữ và màu sắc. Nếu màn hình hẹp, bấm mũi tên góc trên bên trái để mở thanh bên.

## Trình diễn

1. Chọn Tổng quan, Phân tích dữ liệu và Tiền xử lý để xem tập dữ liệu, phân bố và 23 thuộc tính.
2. Chọn M1, M2 hoặc M3 ở mục Cấu hình chạy trên thanh bên. Mở Đánh giá mô hình và chọn M3 để thấy thanh trượt ngưỡng mô phỏng. Thử kéo ngưỡng M3 từ 0,55 lên 1 để xem thay đổi về số vụ bỏ sót và báo nhầm. Thanh trượt chỉ tác động đến mô phỏng.
3. Ở Dự đoán tai nạn, chọn M3 và Ví dụ đổi nhãn ở M3. Nhấn Dự đoán mức độ ở cuối biểu mẫu để xem các nhánh của cây.
4. Ở Dự đoán hàng loạt, tải mẫu CSV hoặc chọn rta.csv và tải kết quả. Các cột Score là điểm tại lá trước điều chỉnh ngưỡng. Dữ liệu huấn luyện cũng có trong rta.csv nên kết quả chạy cả tệp không phải điểm kiểm tra.

Ứng dụng huấn luyện lại các cây bằng cấu hình từ notebook và lưu trong bộ nhớ. Thời gian fit không bao gồm kiểm định chéo. Ngưỡng 0,55 đã được chọn sau khi xem tập kiểm tra. Không sử dụng mô hình cho quyết định cứu hộ.
