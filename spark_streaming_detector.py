import os
import re
import time
import joblib
import certifi
import pandas as pd
from pymongo import MongoClient, UpdateOne
from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType
import config

os.makedirs(config.DATA_DIR, exist_ok=True)
mongo_client = MongoClient(config.MONGO_URI, tlsCAFile=certifi.where())
pred_collection = mongo_client[config.MONGO_DB][config.PRED_COLLECTION]
pred_collection.create_index([("seq_id", 1)], unique=True)
pred_collection.create_index([("processed_at", -1)])
pred_collection.create_index([("anomaly_prob", -1)])

# Nạp tập seq_id đã có trong CSV kết quả để đảm bảo không bao giờ ghi trùng
def _init_saved_ids() -> set:
    if not os.path.exists(config.CSV_EXPORT_PATH):
        return set()
    ids = set()
    for chunk in pd.read_csv(config.CSV_EXPORT_PATH, usecols=["seq_id"], chunksize=250000):
        ids.update(chunk["seq_id"].astype(int).tolist())
    return ids

SAVED_PRED_CSV_IDS = _init_saved_ids()
_cached_model = {"mtime": 0.0, "pipeline": None}

def get_latest_pipeline():
    mtime = os.path.getmtime(config.MODEL_PATH)
    if _cached_model["pipeline"] is None or mtime > _cached_model["mtime"]:
        artifact = joblib.load(config.MODEL_PATH)
        _cached_model["pipeline"] = artifact["supervised_pipeline"]
        _cached_model["mtime"] = mtime
        print("[Spark] Đã nạp mô hình mới nhất từ shared_models.")
    return _cached_model["pipeline"]

def clean_text(text: str) -> str:
    text = re.sub(r"blk_-?\d+", "<BLK>", str(text))
    text = re.sub(r"\d+\.\d+\.\d+\.\d+(:\d+)?", "<IP>", text)
    text = re.sub(r"\b\d+\b", "<NUM>", text)
    return text.lower().strip()

def write_batch_to_mongodb_and_csv(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    pdf = batch_df.toPandas()
    pipeline = get_latest_pipeline()

    pdf["clean_text"] = pdf["content"].apply(clean_text)
    session_texts = pdf.groupby("block_id")["clean_text"].transform(" ".join)
    pdf["anomaly_prob"] = pipeline.predict_proba(session_texts)[:, 1].round(6)
    pdf.drop(columns=["clean_text"], inplace=True)

    pdf["processed_at"] = time.time()
    pdf["is_alert"] = (pdf["anomaly_prob"] >= 0.75).astype(int)
    pdf["content"] = pdf["content"].astype(str).str.replace(r"[\r\n]+", " ", regex=True).str.strip()

    # 1. Upsert vào MongoDB Atlas (không trùng lặp theo seq_id)
    records = pdf.to_dict("records")
    ops = [UpdateOne({"seq_id": r["seq_id"]}, {"$setOnInsert": r}, upsert=True) for r in records]
    if ops:
        pred_collection.bulk_write(ops, ordered=False)

    # 2. Chỉ lưu vào file CSV nếu seq_id chưa tồn tại trong file CSV
    new_mask = ~pdf["seq_id"].isin(SAVED_PRED_CSV_IDS)
    new_df = pdf[new_mask]
    if not new_df.empty:
        write_header = not os.path.exists(config.CSV_EXPORT_PATH)
        cols = ["seq_id", "block_id", "label", "anomaly_prob", "is_alert", "processed_at", "content"]
        new_df[cols].to_csv(
            config.CSV_EXPORT_PATH,
            mode="a",
            header=write_header,
            index=False,
            encoding="utf-8-sig"
        )
        SAVED_PRED_CSV_IDS.update(new_df["seq_id"].astype(int).tolist())

    alerts = int(pdf["is_alert"].sum())
    print(f"[Spark Batch #{batch_id}] MongoDB +{len(pdf):,} | CSV mới +{len(new_df):,} (Tổng CSV: {len(SAVED_PRED_CSV_IDS):,}) | Cảnh báo: {alerts:,}")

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
        .option("maxOffsetsPerTrigger", 25000)
        .load()
    )

    parsed_df = (
        raw_stream
        .select(from_json(col("value").cast("string"), schema).alias("data"))
        .select("data.*")
    )

    query = (
        parsed_df.writeStream
        .foreachBatch(write_batch_to_mongodb_and_csv)
        .trigger(processingTime="2 seconds")
        .start()
    )
    query.awaitTermination()

if __name__ == "__main__":
    start_streaming()