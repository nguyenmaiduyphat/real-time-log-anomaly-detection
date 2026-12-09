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

    while True:
        last_state = state_col.find_one({"_id": "current_status"})
        if last_state:
            start_batch = (last_state.get("batch_idx", 0) + 1) if last_state.get("stage") == "CLEANING_MONGODB_ATLAS" else last_state.get("batch_idx", 0)
        else:
            start_batch = 0

        if start_batch >= total_batches:
            print("[Orchestrator] Đã hoàn tất toàn bộ 20 batches (11,175,629 dòng)! Bắt đầu chu kỳ kiểm tra & bổ sung mới...")
            start_batch = 0

        for batch_idx in range(start_batch, total_batches):
            print(f"\n=======================================================")
            print(f" CHU KỲ VÒNG LẶP BATCH #{batch_idx + 1}/{total_batches} (575,061 DOCS)")
            print(f"=======================================================")

            # File 1: Tải từ Hugging Face -> Kiểm tra tồn tại -> Upload MongoDB Atlas & Lưu CSV
            run_step(["python", "upload_hf_to_mongodb.py", "--batch_idx", str(batch_idx)])

            # File 2: Tải từ MongoDB Atlas & Huấn luyện mô hình
            state_col.update_one({"_id": "current_status"}, {"$set": {"stage": "TRAINING_MODEL"}})
            run_step(["python", "download_mongo_and_train.py"])

            # File 3: Đọc toàn bộ 100% bản ghi từ MongoDB Atlas -> Kafka
            state_col.update_one({"_id": "current_status"}, {"$set": {"stage": "STREAMING_ALL_ROWS_TO_KAFKA"}})
            run_step(["python", "mongo_to_kafka_producer.py", "--rate", "10000"])

            # Chờ File 4 (Spark) xử lý xong micro-batch cuối cùng và ghi vào CSV
            print("[Orchestrator] Đợi 15 giây để Spark hoàn tất ghi kết quả vào CSV & MongoDB...")
            time.sleep(15)

            # Dọn sạch MongoDB Atlas để giải phóng dung lượng 512MB (Dữ liệu CSV cục bộ được giữ nguyên 100%)
            state_col.update_one({"_id": "current_status"}, {"$set": {"stage": "CLEANING_MONGODB_ATLAS"}})
            raw_col.drop()
            pred_col.drop()
            print(f"[Batch #{batch_idx + 1}/20] Đã giải phóng MongoDB Atlas! Tiếp tục vòng lặp Batch kế tiếp...")

if __name__ == "__main__":
    main()