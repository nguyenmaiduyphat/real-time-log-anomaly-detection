"""
Bước 3: Đọc luồng dữ liệu log từ MongoDB (Cursor theo lô) và bắn vào Apache Kafka
với tốc độ cao (giả lập hàng nghìn dòng log/giây) phục vụ demo real-time.
"""
import json
import time
import argparse
from pymongo import MongoClient
from kafka import KafkaProducer
import config
import certifi

def stream_from_mongo_to_kafka(rate_per_sec: int = 2000, max_events: int = 100000):
    client = MongoClient(config.MONGO_URI, tlsCAFile=certifi.where())
    col = client[config.MONGO_DB][config.RAW_COLLECTION]

    producer = KafkaProducer(
        bootstrap_servers=config.KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        linger_ms=10,
        batch_size=32768
    )

    print(f"Bắt đầu tải dữ liệu từ MongoDB và bắn vào Kafka topic '{config.KAFKA_TOPIC}' ({rate_per_sec} logs/s)...")
    # Lấy mẫu ngẫu nhiên từ MongoDB Atlas để luồng Kafka có cả Normal và Anomaly ngay lập tức
    cursor = col.aggregate([
        {"$sample": {"size": max_events}},
        {"$project": {"_id": 0}}
    ])

    sent = 0
    window_start = time.time()
    for doc in cursor:
        doc["stream_ts"] = time.time()
        producer.send(config.KAFKA_TOPIC, value=doc)
        sent += 1

        if sent % rate_per_sec == 0:
            producer.flush()
            elapsed = time.time() - window_start
            if elapsed < 1.0:
                time.sleep(1.0 - elapsed)
            print(f"[Producer] Đã phát {sent:,} logs vào Kafka | Tốc độ thực tế: {rate_per_sec / max(elapsed, 0.001):,.0f} logs/s")
            window_start = time.time()

    producer.flush()
    print(f"Hoàn tất phát {sent:,} sự kiện log từ MongoDB sang Kafka.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=int, default=2000, help="Số dòng log mỗi giây")
    parser.add_argument("--limit", type=int, default=100000, help="Tổng số bản ghi tải từ MongoDB")
    args = parser.parse_args()
    stream_from_mongo_to_kafka(rate_per_sec=args.rate, max_events=args.limit)
