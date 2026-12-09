# Real-Time Log Anomaly Detection Pipeline (HDFS_v1 + MongoDB Atlas + Kafka + Spark + CSV)

Hệ thống phát hiện bất thường log phân tán theo thời gian thực trên tập dữ liệu **HDFS_v1 (11.175.629 dòng log)**, tối ưu hóa cho hạ tầng giới hạn (**MongoDB Atlas Free Tier 512 MB**, **CPU Intel Core i7**, **32 GB RAM**) thông qua kiến trúc xử lý cuốn chiếu 20 batches kết hợp lưu trữ phân tích toàn cục trên CSV.

## Kiến trúc & Luồng dữ liệu (End-to-End Pipeline)

```text
Hugging Face (HDFS_v1: 11.17M rows)
   │
   ▼  [1. upload_hf_to_mongodb.py] — Cắt 20 batches (575,061 docs/batch), chống trùng lặp (seq_id)
MongoDB Atlas (Free Tier 512MB)  ───► Lưu trữ song song vào ./data/hdfs_raw_archive.csv
   │
   ▼  [2. download_mongo_and_train.py] — Gom chuỗi theo block_id (Session-level), train TF-IDF + LR (F1 > 0.96)
Shared Model Artifact (/app/models/log_anomaly_pipeline.joblib)
   │
   ▼  [3. mongo_to_kafka_producer.py] — Phát 100% bản ghi từ MongoDB Atlas sang Kafka (LZ4 compressed)
Apache Kafka (Topic: hdfs-log-stream, 4 partitions)
   │
   ▼  [4. spark_streaming_detector.py] — Micro-batch 2s, suy luận theo ngữ cảnh block_id
MongoDB Atlas + Full CSV Analytics (./data/hdfs_all_records.csv)
   │
   ▼  [5. streamlit_dashboard.py] — Đọc trực tiếp CSV theo chunk, lọc đa chiều, xuất .xlsx & Full .csv
Streamlit Web UI (http://localhost:8505)
```

## Cấu trúc Thư mục Dự án

- `config.py`: Cấu hình kết nối MongoDB Atlas, Kafka, Spark, kích thước batch (`575.061` bản ghi/chu kỳ) và đường dẫn volume `./data`.
- `upload_hf_to_mongodb.py`: Tải tập dữ liệu `logfit-project/HDFS_v1` từ Hugging Face theo từng batch `575.061` dòng, kiểm tra chống trùng lặp `seq_id`, nạp lên MongoDB Atlas và lưu trữ vào `hdfs_raw_archive.csv`.
- `download_mongo_and_train.py`: Truy vấn mẫu cân bằng từ MongoDB Atlas, chuẩn hóa khuôn mẫu log (Drain-like Regex Parser), gom chuỗi sự kiện theo `block_id` và huấn luyện mô hình TF-IDF (1–3 n-grams) + Logistic Regression kết hợp Isolation Forest.
- `mongo_to_kafka_producer.py`: Đọc 100% dữ liệu của batch hiện tại trên MongoDB Atlas theo thứ tự `seq_id` và phát tốc độ cao vào Apache Kafka.
- `spark_streaming_detector.py`: Spark Structured Streaming tiêu thụ dữ liệu từ Kafka, tái sử dụng Connection Pool tới MongoDB Atlas, suy luận xác suất bất thường theo phiên `block_id` và ghi kết quả không trùng lặp vào `hdfs_all_records.csv`.
- `run_rolling_pipeline.py`: Bộ điều phối vòng lặp chạy nền tự động qua 20 batches (có khả năng tự phục hồi checkpoint nếu container khởi động lại), dọn sạch dữ liệu cũ trên Atlas sau mỗi chu kỳ để luôn giữ dung lượng dưới 512 MB.
- `streamlit_dashboard.py`: Giao diện trực quan thời gian thực đọc trực tiếp từ tệp CSV, hỗ trợ `@st.fragment` làm mới mượt mà, lọc theo Block ID/từ khóa/ngưỡng xác suất và xuất báo cáo Excel (`.xlsx` tự động giãn cột) hoặc toàn bộ dữ liệu `.csv`.
- `docker-compose.yml` & `Dockerfile`: Đóng gói toàn bộ môi trường OpenJDK 17, PySpark 3.5.1, Apache Kafka 3.7.0 (KRaft mode) và volume chia sẻ `./data:/app/data`.

## Hướng dẫn Khởi chạy Hệ thống

1. **Tạo thư mục lưu trữ dữ liệu chia sẻ và khởi chạy toàn bộ dịch vụ:**
   ```bash
   mkdir -p data
   docker compose up --build -d
   ```

2. **Mở giao diện Giám sát & Phân tích Dữ liệu (Bước 5):**
   Truy cập trình duyệt tại địa chỉ:
   ```text
   http://localhost:8505
   ```

3. **Theo dõi tiến độ xử lý chạy nền (Bước 1 – 4):**
   ```bash
   docker compose logs -f rolling-orchestrator spark-detector
   ```
