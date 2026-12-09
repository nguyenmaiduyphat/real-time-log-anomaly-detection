import json
import time
import certifi
from pymongo import MongoClient
from kafka import KafkaProducer
import config

def stream_all_from_mongo_to_kafka():
    client = MongoClient(config.MONGO_URI, tlsCAFile=certifi.where())
    col = client[config.MONGO_DB][config.RAW_COLLECTION]

    total_docs = col.count_documents({})
    print(f"[Producer] Streaming 100% ({total_docs:,} docs) from MongoDB Atlas to Kafka...")

    producer = KafkaProducer(
        bootstrap_servers=config.KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        linger_ms=20,
        batch_size=131072,
        compression_type="lz4"
    )

    cursor = col.find({}, {"_id": 0}).sort("seq_id", 1).batch_size(25000)
    sent = 0
    t0 = time.time()

    for doc in cursor:
        doc["stream_ts"] = time.time()
        producer.send(config.KAFKA_TOPIC, value=doc)
        sent += 1
        if sent % 100000 == 0:
            producer.flush()
            print(f"[Producer] Sent {sent:,}/{total_docs:,} ({sent / max(time.time() - t0, 0.001):,.0f} docs/s)")

    producer.flush()
    producer.close()
    print(f"[Producer] Completed 100%: {sent:,}/{total_docs:,} records sent in {time.time() - t0:.2f}s.")

if __name__ == "__main__":
    stream_all_from_mongo_to_kafka()