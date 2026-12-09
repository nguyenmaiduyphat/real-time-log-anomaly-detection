import os
import csv
import time
import argparse
import certifi
import pandas as pd
from datasets import load_dataset
from pymongo import MongoClient, UpdateOne
import config

def load_existing_csv_ids(csv_path: str) -> set:
    if not os.path.exists(csv_path):
        return set()
    existing = set()
    for chunk in pd.read_csv(csv_path, usecols=["seq_id"], chunksize=250000):
        existing.update(chunk["seq_id"].astype(int).tolist())
    return existing

def upload_batch_to_atlas_and_csv(batch_idx: int):
    os.makedirs(config.DATA_DIR, exist_ok=True)
    client = MongoClient(config.MONGO_URI, tlsCAFile=certifi.where())
    db = client[config.MONGO_DB]
    col = db[config.RAW_COLLECTION]
    state_col = db[config.STATE_COLLECTION]

    # Nạp danh sách seq_id đã có trong CSV cục bộ để chống trùng lặp tuyệt đối
    existing_csv_ids = load_existing_csv_ids(config.RAW_CSV_PATH)
    # Lấy danh sách seq_id hiện đang có trên MongoDB Atlas
    existing_mongo_ids = set(d["seq_id"] for d in col.find({}, {"_id": 0, "seq_id": 1}))

    dataset = load_dataset(config.HF_DATASET_NAME, split="train")
    total_rows = len(dataset)
    start_idx = batch_idx * config.BATCH_RECORDS_PER_CYCLE

    if start_idx >= total_rows:
        print(f"[File 1] Đã duyệt hết toàn bộ {total_rows:,} dòng của dataset!")
        return False

    end_idx = min(start_idx + config.BATCH_RECORDS_PER_CYCLE, total_rows)
    length = end_idx - start_idx
    print(f"[File 1 | Batch #{batch_idx + 1}/20] Xử lý dòng {start_idx:,} -> {end_idx:,} ({length:,} docs)...")

    sub_table = dataset.data.slice(start_idx, length)
    chunk_size = 25000
    mongo_inserted = 0
    csv_appended = 0
    normal_cnt = 0
    anomaly_cnt = 0
    t0 = time.time()

    file_exists = os.path.exists(config.RAW_CSV_PATH)
    csv_file = open(config.RAW_CSV_PATH, mode="a", newline="", encoding="utf-8-sig")
    writer = csv.DictWriter(csv_file, fieldnames=["seq_id", "block_id", "content", "label"])
    if not file_exists:
        writer.writeheader()

    try:
        for offset in range(0, length, chunk_size):
            sub_len = min(chunk_size, length - offset)
            rows = sub_table.slice(offset, sub_len).to_pylist()
            mongo_ops = []
            csv_rows = []

            for i, row in enumerate(rows):
                seq_id = start_idx + offset + i
                anom_val = row.get("anomaly", 0)
                is_anom = 1 if (anom_val is True or str(anom_val).strip().lower() in ["1", "true", "anomaly", "yes"]) else 0
                if is_anom == 1:
                    anomaly_cnt += 1
                else:
                    normal_cnt += 1

                content = f"{row.get('level', '')} {row.get('component', '')}: {row.get('content', '')}".replace("\r", " ").replace("\n", " ").strip()
                doc = {
                    "seq_id": seq_id,
                    "block_id": str(row.get("block_id") or "blk_unknown"),
                    "content": content,
                    "label": is_anom
                }

                # 1. Chỉ upload lên MongoDB nếu bản ghi chưa tồn tại trên MongoDB
                if seq_id not in existing_mongo_ids:
                    mongo_ops.append(UpdateOne({"seq_id": seq_id}, {"$setOnInsert": doc}, upsert=True))
                    existing_mongo_ids.add(seq_id)

                # 2. Chỉ lưu vào file CSV nếu bản ghi chưa tồn tại trong file CSV
                if seq_id not in existing_csv_ids:
                    csv_rows.append(doc)
                    existing_csv_ids.add(seq_id)

            if mongo_ops:
                res = col.bulk_write(mongo_ops, ordered=False)
                mongo_inserted += res.upserted_count

            if csv_rows:
                writer.writerows(csv_rows)
                csv_appended += len(csv_rows)

            print(
                f"  -> Tiến độ Batch #{batch_idx + 1}: MongoDB mới +{mongo_inserted:,} | "
                f"CSV mới +{csv_appended:,} | Tổng CSV tích lũy: {len(existing_csv_ids):,} docs"
            )
    finally:
        csv_file.close()

    col.create_index([("seq_id", 1)], unique=True)
    col.create_index([("label", 1)])

    state_col.update_one(
        {"_id": "current_status"},
        {"$set": {
            "batch_idx": batch_idx,
            "start_row": start_idx,
            "end_row": end_idx,
            "rows_in_batch": length,
            "total_dataset_rows": total_rows,
            "total_saved_csv": len(existing_csv_ids),
            "normal_in_batch": normal_cnt,
            "anomaly_in_batch": anomaly_cnt,
            "stage": "UPLOADED_TO_MONGO_AND_CSV",
            "updated_at": time.time()
        }},
        upsert=True
    )
    print(f"[File 1 | Batch #{batch_idx + 1}/20] Hoàn tất trong {time.time() - t0:.2f}s (Tổng CSV: {len(existing_csv_ids):,}).")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_idx", type=int, default=0)
    args = parser.parse_args()
    upload_batch_to_atlas_and_csv(args.batch_idx)