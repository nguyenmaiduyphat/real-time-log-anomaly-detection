import time
import subprocess
import certifi
from pymongo import MongoClient
import config

def run_step(cmd: list):
    print(f"\n>>> ĐANG CHẠY LỆNH: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def main():
    client = MongoClient(config.MONGO_URI, tlsCAFile=certifi.where())
    db = client[config.MONGO_DB]
    raw_col = db[config.RAW_COLLECTION]
    pred_col = db[config.PRED_COLLECTION]
    state_col = db[config.STATE_COLLECTION]

    total_batches = (11175629 // config.BATCH_RECORDS_PER_CYCLE) + 1  # 20 batches

    for batch_idx in range(total_batches):
        print(f"\n=======================================================")
        print(f" BẮT ĐẦU CHU KỲ BATCH #{batch_idx + 1}/{total_batches} (575,061 DOCS)")
        print(f"=======================================================")

        # Bước 1: Tải 575.061 dòng từ Hugging Face & Upload lên MongoDB Atlas
        run_step(["python", "1_upload_hf_to_mongodb.py", "--batch_idx", str(batch_idx)])

        # Bước 2: Download từ MongoDB Atlas & Huấn luyện / Cập nhật mô hình
        state_col.update_one({"_id": "current_status"}, {"$set": {"stage": "TRAINING_MODEL"}})
        run_step(["python", "2_download_mongo_and_train.py"])

        # Bước 3: Bắn luồng dữ liệu từ MongoDB Atlas qua Kafka -> Spark -> Streamlit
        state_col.update_one({"_id": "current_status"}, {"$set": {"stage": "STREAMING_TO_SPARK"}})
        run_step(["python", "3_mongo_to_kafka_producer.py", "--rate", "2500", "--limit", "50000"])

        # Đợi Spark xử lý xong các micro-batch cuối cùng và ghi lên Atlas
        print("[Orchestrator] Đợi 8 giây để Spark hoàn tất ghi kết quả lên MongoDB Atlas...")
        time.sleep(8)

        # Bước 4: Xóa sạch toàn bộ dữ liệu trên MongoDB Atlas để chuẩn bị nạp Batch mới
        state_col.update_one({"_id": "current_status"}, {"$set": {"stage": "CLEANING_MONGODB_ATLAS"}})
        raw_col.drop()
        # Giữ lại 2.000 bản ghi dự đoán gần nhất để biểu đồ Streamlit không bị trắng trơn khi chuyển batch
        latest_ids = [d["_id"] for d in pred_col.find({}, {"_id": 1}).sort("processed_at", -1).limit(2000)]
        if latest_ids:
            pred_col.delete_many({"_id": {"$nin": latest_ids}})
        print(f"[Batch #{batch_idx}] Đã dọn sạch dữ liệu cũ trên MongoDB Atlas! Chuyển sang Batch #{batch_idx + 1}...")

    print("\nHOÀN TẤT TOÀN BỘ 20 BATCHES (11,175,629 DÒNG)!")

if __name__ == "__main__":
    main()