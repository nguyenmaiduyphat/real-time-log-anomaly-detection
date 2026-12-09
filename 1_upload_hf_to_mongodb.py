import time
import argparse
import certifi
from datasets import load_dataset
from pymongo import MongoClient
import config

def upload_batch_to_atlas(batch_idx: int):
    client = MongoClient(config.MONGO_URI, tlsCAFile=certifi.where())
    db = client[config.MONGO_DB]
    col = db[config.RAW_COLLECTION]
    state_col = db[config.STATE_COLLECTION]

    # Xóa sạch dữ liệu thô của batch trước để giải phóng dung lượng 512MB trên Atlas
    col.drop()

    dataset = load_dataset(config.HF_DATASET_NAME, split="train")
    total_rows = len(dataset)
    start_idx = batch_idx * config.BATCH_RECORDS_PER_CYCLE

    if start_idx >= total_rows:
        print(f"[Upload] Đã duyệt hết toàn bộ {total_rows:,} dòng của dataset!")
        return False

    end_idx = min(start_idx + config.BATCH_RECORDS_PER_CYCLE, total_rows)
    length = end_idx - start_idx
    print(f"[Batch #{batch_idx}] Nạp dòng {start_idx:,} -> {end_idx:,} ({length:,} docs) lên MongoDB Atlas...")

    sub_table = dataset.data.slice(start_idx, length)
    chunk_size = 25000
    inserted = 0
    normal_cnt = 0
    anomaly_cnt = 0
    t0 = time.time()

    for offset in range(0, length, chunk_size):
        sub_len = min(chunk_size, length - offset)
        rows = sub_table.slice(offset, sub_len).to_pylist()
        docs = []
        for i, row in enumerate(rows):
            anom_val = row.get("anomaly", 0)
            is_anom = 1 if (anom_val is True or str(anom_val).strip().lower() in ["1", "true", "anomaly", "yes"]) else 0
            if is_anom == 1:
                anomaly_cnt += 1
            else:
                normal_cnt += 1

            content = f"{row.get('level', '')} {row.get('component', '')}: {row.get('content', '')}".strip()
            docs.append({
                "seq_id": start_idx + offset + i,
                "block_id": str(row.get("block_id") or "blk_unknown"),
                "content": content,
                "label": is_anom
            })

        col.insert_many(docs, ordered=False)
        inserted += len(docs)
        print(f"  -> Đã upload {inserted:,}/{length:,} docs lên Atlas ({inserted/(time.time()-t0):,.0f} docs/s)")

    col.create_index("seq_id")
    col.create_index("label")

    state_col.update_one(
        {"_id": "current_status"},
        {"$set": {
            "batch_idx": batch_idx,
            "start_row": start_idx,
            "end_row": end_idx,
            "total_dataset_rows": total_rows,
            "normal_in_batch": normal_cnt,
            "anomaly_in_batch": anomaly_cnt,
            "stage": "UPLOADED_TO_ATLAS",
            "updated_at": time.time()
        }},
        upsert=True
    )
    print(f"[Batch #{batch_idx}] Hoàn tất upload {inserted:,} docs lên Atlas trong {time.time()-t0:.2f}s.")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_idx", type=int, default=0)
    args = parser.parse_args()
    upload_batch_to_atlas(args.batch_idx)