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
BATCH_RECORDS_PER_CYCLE = 575061  # ~120 MB BSON trên MongoDB Atlas (an toàn dưới ngưỡng 512MB)

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_TOPIC = "hdfs-log-stream"

SPARK_MASTER = "local[8]"
SPARK_DRIVER_MEMORY = "14g"
SPARK_SHUFFLE_PARTITIONS = "16"
MODEL_PATH = "models/log_anomaly_pipeline.joblib"