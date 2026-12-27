"""Tạo bộ câu hỏi – trả lời ôn vấn đáp cho từng thành viên (output/CauHoi_Van_Dap.docx)."""
from config import BASE
from reportkit import DocKit

OUT = BASE / "output" / "CauHoi_Van_Dap.docx"

QA = {
    "Phần EDA và xử lý dữ liệu (Trần Huyền Trang)": [
        ("Vì sao điền dữ liệu thiếu bằng trung vị/mode mà không xóa dòng?",
         "Tỷ lệ thiếu thấp (vài phần trăm mỗi cột) nên xóa dòng sẽ làm mất thông tin của các sinh viên còn lại. Biến số điền bằng trung vị vì không bị ngoại lai kéo lệch; biến phân loại điền bằng mode (giá trị phổ biến nhất)."),
        ("Vì sao giữ lại ngoại lai theo IQR?",
         "Ngoại lai nằm trong khoảng hợp lý (ví dụ sinh viên tự học rất nhiều giờ) là hồ sơ thật. Mô hình cần học cả các trường hợp đặc biệt. Chỉ giá trị vô lý như điểm trên 100 mới bị sửa."),
        ("Quy tắc IQR hoạt động thế nào?",
         "Tính Q1, Q3 và IQR = Q3 − Q1. Giá trị nhỏ hơn Q1 − 1,5·IQR hoặc lớn hơn Q3 + 1,5·IQR được coi là ngoại lai theo thống kê."),
        ("Biểu thức chính quy được dùng ở đâu, để làm gì?",
         "Trong DataCleaner.normalize_text: re.sub(r\"\\s+\", \" \", ...) gộp nhiều khoảng trắng thành một và strip hai đầu; ô chỉ chứa khoảng trắng coi là thiếu."),
        ("Độ mạnh liên hệ của biến số và biến phân loại được so sánh với nhau thế nào?",
         "Biến số dùng |r| (Pearson), biến phân loại dùng η = căn của tỷ lệ phương sai giữa các nhóm (từ ANOVA). Cả hai nằm trong khoảng 0–1 nên xếp hạng chung được."),
        ("Tương quan cao có nghĩa là nguyên nhân không?",
         "Không. Đó chỉ là mối liên hệ thống kê. Kết luận nhân quả cần thí nghiệm hoặc phương pháp suy luận nhân quả; nhóm nêu rõ đây là hạn chế."),
        ("Phần nào dùng NumPy và Pandas để tránh vòng lặp?",
         "Quantile/IQR tính cho cả bảng cùng lúc, corrwith cho Pearson và Spearman, groupby để gộp nhóm tính η, merge để nối bảng xếp hạng với bảng mô tả cột."),
        ("Đề xuất bài toán học máy nào từ kết quả EDA?",
         "Hồi quy có giám sát dự đoán điểm thi cuối kỳ (biến liên tục 0–100), dùng cả 19 đặc trưng với mã hóa phù hợp."),
    ],
    "Phần Machine Learning (Lê Ngọc Bảo Quyên)": [
        ("Pipeline giúp gì? Rò rỉ dữ liệu là gì?",
         "Rò rỉ dữ liệu là để thông tin của tập kiểm tra lọt vào quá trình học (ví dụ chuẩn hóa trên cả tập). Pipeline đảm bảo bộ chuẩn hóa/mã hóa chỉ fit trên tập huấn luyện; lúc dự đoán chỉ áp dụng lại."),
        ("Vì sao dùng OrdinalEncoder cho Low/Medium/High mà không One-Hot?",
         "Các mức có thứ tự tự nhiên nên mã hóa 0,1,2 giữ được thông tin này và ít cột hơn. Biến không có thứ tự (giới tính, loại trường) dùng One-Hot."),
        ("MAE, RMSE, R² nghĩa là gì?",
         "MAE: sai số tuyệt đối trung bình (đơn vị điểm). RMSE: căn của sai số bình phương trung bình, phạt nặng sai số lớn. R²: tỷ lệ phương sai của điểm được mô hình giải thích (càng gần 1 càng tốt)."),
        ("Làm sao biết mô hình không bị quá khớp?",
         "So R² tập huấn luyện với tập kiểm tra (chênh lệch nhỏ), kiểm định chéo 5 lần cho kết quả ổn định, và có biểu đồ đường học."),
        ("Vì sao chọn Gradient Boosting?",
         "Xử lý tốt hỗn hợp biến, bắt được quan hệ phi tuyến, dự đoán ổn định. Nhóm chỉ dùng một mô hình theo hướng dẫn của giảng viên nên chưa so sánh với mô hình khác (nêu trong hạn chế)."),
        ("Vì sao đặt random_state = 42?",
         "Để chia dữ liệu và huấn luyện cho kết quả giống nhau mỗi lần chạy, giúp tái lập kết quả."),
        ("permutation importance là gì?",
         "Xáo trộn ngẫu nhiên một cột của tập kiểm tra rồi đo mức giảm R²; cột càng quan trọng thì R² giảm càng nhiều."),
        ("Ngoại lệ tự định nghĩa nằm ở đâu và dùng khi nào?",
         "ml/exceptions.py: MLProjectError là lớp gốc, các lớp con như DataLoadError, SchemaError, ModelIOError… được ném khi đọc file, kiểm tra dữ liệu, lưu/nạp mô hình lỗi, bọc trong try-except-else-finally."),
    ],
    "Phần phản thực và giao diện (Nguyễn Phương Anh Anh)": [
        ("Tối ưu hóa phản thực là gì?",
         "Là bài toán ngược: thay vì hỏi “điểm của hồ sơ này là bao nhiêu”, hỏi “cần thay đổi hồ sơ tối thiểu thế nào để mô hình cho điểm đạt mục tiêu”."),
        ("Ràng buộc trong thuật toán gồm những gì?",
         "Chỉ đổi 5 thói quen; hoàn cảnh nhân khẩu học giữ nguyên; tối đa 2 thói quen mỗi phương án; giá trị nằm trong giới hạn khả thi (mức tăng tối đa, giờ ngủ chỉ tăng đến tối đa 9 và không bao giờ gợi ý ngủ ít đi, không vượt miền dữ liệu); mỗi thay đổi đều cần thiết."),
        ("Hàm công sức được tính thế nào và vì sao chia cho độ lệch chuẩn?",
         "C = Σ w·|thay đổi| / σ. Chia cho σ để các thói quen có đơn vị khác nhau (giờ, %, buổi) so sánh được. Trọng số w mặc định bằng 1 và có thể chỉnh trong config.py."),
        ("Vì sao duyệt vét cạn mà không dùng thuật toán tối ưu phức tạp?",
         "Mỗi thói quen chỉ có vài chục giá trị khả thi, tổng khoảng vài trăm ứng viên nên vét cạn nhanh và đảm bảo tìm được phương án tối ưu theo hàm công sức."),
        ("Làm sao thuật toán chạy nhanh?",
         "Tất cả ứng viên được dự đoán trong một lần gọi mô hình theo lô (vector hóa) thay vì gọi từng ứng viên."),
        ("Phương án “thay đổi thừa” là gì?",
         "Phương án đổi 2 thói quen nhưng chỉ riêng một thay đổi đã đủ đạt mục tiêu; phương án đó bị loại để gợi ý gọn nhất."),
        ("Nếu mục tiêu không thể đạt thì sao?",
         "Hệ thống trả trạng thái “none” kèm thông báo thay vì đưa gợi ý phi thực tế; nếu đã đạt mục tiêu thì trả “achieved”."),
        ("Giao diện xử lý lỗi thế nào?",
         "app.py nạp dữ liệu/mô hình trong try-except; thiếu tệp thì hiện thông báo hướng dẫn chạy bước trước. Hồ sơ không hợp lệ ném ProfileError (cũng là ValueError)."),
    ],
    "Câu hỏi chung cho cả nhóm": [
        ("Hạn chế lớn nhất của hệ thống là gì?",
         "Gợi ý dựa trên mối liên hệ thống kê của mô hình, không phải quan hệ nhân quả; điểm dự đoán có sai số (xấp xỉ MAE); dữ liệu công khai chưa kiểm chứng trên sinh viên thực tế."),
        ("Nếu có thêm thời gian sẽ cải thiện gì?",
         "Thêm biên an toàn theo RMSE vào điểm mục tiêu, cho người dùng tự chọn trọng số công sức, thu thập dữ liệu thật, so sánh thêm mô hình, triển khai web."),
        ("Cả nhóm đảm bảo kết quả tái lập thế nào?",
         "Cố định random_state, có requirements.txt, main.py chạy tuần tự, notebook đã chạy sẵn kết quả, kiểm thử đơn vị cho từng gói."),
        ("Chạy lại toàn bộ dự án thế nào?",
         "Cài thư viện bằng pip install -r requirements.txt, đặt StudentPerformanceFactors.csv vào thư mục, chạy python main.py all rồi streamlit run app.py."),
    ],
}

kit = DocKit()
kit.para("BỘ CÂU HỎI ÔN VẤN ĐÁP", bold=True, center=True, size=16)
kit.para("Mỗi thành viên cần tự giải thích được phần mã mình phụ trách. Đây là gợi ý trả lời, nên đọc code và diễn đạt bằng lời của mình.", italic=True, center=True)
n = 0
for group, items in QA.items():
    kit.heading(group, 1)
    for q, a in items:
        n += 1
        kit.para(f"Câu {n}. {q}", bold=True, indent=False)
        kit.para(a, indent=False)
kit.save(OUT)
print("Đã tạo:", OUT, f"({n} câu hỏi)")
