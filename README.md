# Real-Time Log Anomaly Detection Pipeline (HDFS_v1 + MongoDB + Kafka + Spark)

## Kiến trúc & Luồng dữ liệu
1. **Upload Dataset lên MongoDB (`1_upload_hf_to_mongodb.py`)**: Tải tập dữ liệu `logfit-project/HDFS_v1` từ Hugging Face và nạp hàng loạt (`bulk_write`) vào MongoDB (`hdfs_log_db.hdfs_raw_logs`).
2. **Download từ MongoDB & Huấn luyện (`2_download_mongo_and_train.py`)**: Truy vấn dữ liệu từ MongoDB, chuẩn hóa khuôn mẫu log (Regex Drain-like parser) và huấn luyện mô hình TF-IDF + Logistic Regression / Isolation Forest tối ưu CPU Intel Core i7 (không cần GPU).
3. **Streaming Producer (`3_mongo_to_kafka_producer.py`)**: Tải dữ liệu từ MongoDB và phát luồng tốc độ cao (2.000+ logs/giây) vào Apache Kafka.
4. **Spark Structured Streaming (`4_spark_streaming_detector.py`)**: Tiêu thụ luồng từ Kafka theo micro-batch 1 giây, suy luận bất thường qua Pandas UDF và ghi cảnh báo vào MongoDB.
5. **Streamlit Dashboard (`5_streamlit_dashboard.py`)**: Hiển thị biểu đồ lưu lượng, mức tiêu thụ RAM/CPU và bật cảnh báo đỏ thời gian thực.

## Hướng dẫn chạy Demo
```bash
docker-compose up -d
pip install -r requirements.txt
python 1_upload_hf_to_mongodb.py
python 2_download_mongo_and_train.py
# Mở 3 terminal chạy song song:
python 4_spark_streaming_detector.py
python 3_mongo_to_kafka_producer.py --rate 2000 --limit 100000
streamlit run 5_streamlit_dashboard.py
```
