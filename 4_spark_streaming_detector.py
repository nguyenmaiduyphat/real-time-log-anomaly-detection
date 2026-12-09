"""
Bước 4: Apache Spark Structured Streaming tiêu thụ dữ liệu từ Kafka,
suy luận phát hiện bất thường bằng Pandas UDF trên CPU Intel i7,
và lưu kết quả cảnh báo ngược lại MongoDB để Streamlit hiển thị.
"""
import re
import time
import joblib
import pandas as pd
from pymongo import MongoClient
from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, pandas_udf
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType
import config
import certifi

# Tải mô hình đã huấn luyện
artifact = joblib.load(config.MODEL_PATH)
pipeline = artifact["supervised_pipeline"]

def clean_text(text: str) -> str:
    text = re.sub(r"blk_-?\d+", "<BLK>", str(text))
    text = re.sub(r"\d+\.\d+\.\d+\.\d+(:\d+)?", "<IP>", text)
    text = re.sub(r"\b\d+\b", "<NUM>", text)
    return text.lower().strip()

@pandas_udf(DoubleType())
def predict_anomaly_prob(contents: pd.Series) -> pd.Series:
    cleaned = contents.apply(clean_text)
    probs = pipeline.predict_proba(cleaned)[:, 1]
    return pd.Series(probs)

def write_batch_to_mongodb(batch_df, batch_id):
    if batch_df.isEmpty():
        return
    pdf = batch_df.toPandas()
    pdf["processed_at"] = time.time()
    pdf["is_alert"] = (pdf["anomaly_prob"] >= 0.75).astype(int)

    client = MongoClient(config.MONGO_URI, tlsCAFile=certifi.where())
    db = client[config.MONGO_DB]
    db[config.PRED_COLLECTION].insert_many(pdf.to_dict("records"))
    alerts = pdf["is_alert"].sum()
    print(f"[Spark Batch #{batch_id}] Đã đẩy {len(pdf)} logs lên MongoDB Atlas | {alerts} cảnh báo bất thường!")

def start_streaming():
    spark = (
        SparkSession.builder
        .appName("RealTimeLogAnomalyDetection")
        .master(config.SPARK_MASTER)
        .config("spark.driver.memory", config.SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", config.SPARK_SHUFFLE_PARTITIONS)
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    schema = StructType([
        StructField("seq_id", IntegerType()),
        StructField("block_id", StringType()),
        StructField("content", StringType()),
        StructField("label", IntegerType()),
        StructField("stream_ts", DoubleType())
    ])

    raw_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", config.KAFKA_BOOTSTRAP_SERVERS)
        .option("subscribe", config.KAFKA_TOPIC)
        .option("startingOffsets", "latest")
        .load()
    )

    parsed_df = (
        raw_stream
        .select(from_json(col("value").cast("string"), schema).alias("data"))
        .select("data.*")
        .withColumn("anomaly_prob", predict_anomaly_prob(col("content")))
    )

    query = (
        parsed_df.writeStream
        .foreachBatch(write_batch_to_mongodb)
        .trigger(processingTime="1 second")
        .start()
    )
    query.awaitTermination()

if __name__ == "__main__":
    start_streaming()
