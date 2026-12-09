import os

MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb+srv://nguyenmaiduyphat_db_user:M2EsbQ6uSGVm9kNo@cluster71316.ip93phj.mongodb.net/?retryWrites=true&w=majority&appName=Cluster71316"
)
MONGO_DB = "hdfs_log_db"
RAW_COLLECTION = "hdfs_raw_logs"
PRED_COLLECTION = "hdfs_anomaly_predictions"
STATE_COLLECTION = "pipeline_batch_state"

HF_DATASET_NAME = "logfit-project/HDFS_v1"
BATCH_RECORDS_PER_CYCLE = 575061  # 20 batches x 575,061 = 11,175,629 dòng (~120MB/batch trên Atlas)

# Tệp CSV lưu trữ toàn bộ 11.17M bản ghi đã xử lý & gắn nhãn (không trùng lặp)
DATA_DIR = os.getenv("DATA_DIR", "/app/data")
CSV_EXPORT_PATH = os.path.join(DATA_DIR, "hdfs_all_records.csv")
RAW_CSV_PATH = os.path.join(DATA_DIR, "hdfs_raw_archive.csv")

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_TOPIC = "hdfs-log-stream"

SPARK_MASTER = "local[8]"
SPARK_DRIVER_MEMORY = "14g"
SPARK_SHUFFLE_PARTITIONS = "16"
MODEL_PATH = "models/log_anomaly_pipeline.joblib"