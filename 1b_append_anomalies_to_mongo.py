import time
from datasets import load_dataset
from pymongo import MongoClient, InsertOne
import config

def append_anomalies_to_mongodb(target_anomalies: int = 15000):
    print("[1/3] Kết nối MongoDB Atlas...")
    client = MongoClient(config.MONGO_URI)
    db = client[config.MONGO_DB]
    col = db[config.RAW_COLLECTION]

    # Xóa các bản ghi anomaly cũ nếu có, giữ lại 50.000 bản ghi Normal đã upload
    col.delete_many({"label": 1})
    existing_count = col.count_documents({})
    print(f"  -> Hiện có {existing_count:,} bản ghi Normal trên MongoDB Atlas.")

    print(f"[2/3] Đang lọc {target_anomalies:,} bản ghi Anomaly (cột 'anomaly') từ Hugging Face...")
    dataset = load_dataset(config.HF_DATASET_NAME, split="train", streaming=True)

    batch = []
    batch_size = 5000
    added = 0
    seq_id = existing_count
    start_time = time.time()

    for row in dataset:
        anom_val = row.get("anomaly", 0)
        is_anomaly = 1 if (anom_val is True or str(anom_val).strip().lower() in ["1", "true", "anomaly", "yes"]) else 0

        if is_anomaly == 1:
            content = f"{row.get('level', '')} {row.get('component', '')}: {row.get('content', '')}".strip()
            block_id = str(row.get("block_id") or "blk_unknown")
            doc = {
                "seq_id": seq_id,
                "block_id": block_id,
                "content": content,
                "label": 1,
                "ingested_at": time.time()
            }
            batch.append(InsertOne(doc))
            seq_id += 1
            added += 1

            if len(batch) >= batch_size:
                col.bulk_write(batch, ordered=False)
                batch.clear()
                print(f"  -> Đã bổ sung {added:,}/{target_anomalies:,} bản ghi Anomaly ({added/(time.time()-start_time):,.0f} docs/s)")

            if added >= target_anomalies:
                break

    if batch:
        col.bulk_write(batch, ordered=False)

    print(f"[3/3] Hoàn tất! Tổng dữ liệu trên MongoDB Atlas: Normal={col.count_documents({'label': 0}):,}, Anomaly={col.count_documents({'label': 1}):,}")

if __name__ == "__main__":
    append_anomalies_to_mongodb(target_anomalies=15000)