"""
Bước 2: Tải dữ liệu huấn luyện từ MongoDB (KHÔNG đọc từ file cục bộ),
trích xuất đặc trưng TF-IDF + Drain-like Regex Normalization và huấn luyện mô hình
nhẹ chạy trên CPU Intel Core i7 (Logistic Regression & Isolation Forest).
"""
import os
import re
import time
import joblib
import psutil
import pandas as pd
from pymongo import MongoClient
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, precision_recall_fscore_support, accuracy_score
import config
import certifi

def normalize_log_template(log_line: str) -> str:
    """Rút trích khuôn mẫu log (Log Parsing nhẹ tương tự Drain) bằng Regex."""
    text = re.sub(r"blk_-?\d+", "<BLK>", log_line)
    text = re.sub(r"\d+\.\d+\.\d+\.\d+(:\d+)?", "<IP>", text)
    text = re.sub(r"\b\d+\b", "<NUM>", text)
    return text.lower().strip()

def download_from_mongodb(limit_per_class: int = 320000) -> pd.DataFrame:
    print(f"[1/4] Đang tải dữ liệu huấn luyện cân bằng từ kho 11 triệu dòng trên MongoDB...")
    client = MongoClient(config.MONGO_URI)
    col = client[config.MONGO_DB][config.RAW_COLLECTION]

    total_in_mongo = col.estimated_document_count()
    print(f"  -> Tổng số bản ghi hiện có trong MongoDB: {total_in_mongo:,} dòng.")

    # Lấy toàn bộ các mẫu bất thường (label=1)
    anomalies = list(col.find({"label": 1}, {"_id": 0, "seq_id": 1, "block_id": 1, "content": 1, "label": 1}).limit(limit_per_class))
    # Lấy ngẫu nhiên số lượng tương đương mẫu bình thường (label=0)
    normals = list(col.aggregate([
        {"$match": {"label": 0}},
        {"$sample": {"size": len(anomalies)}},
        {"$project": {"_id": 0, "seq_id": 1, "block_id": 1, "content": 1, "label": 1}}
    ]))

    df = pd.DataFrame(anomalies + normals).sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"  -> Đã tải {len(df):,} dòng (Normal: {len(normals):,}, Anomaly: {len(anomalies):,}). RAM hiện tại: {psutil.virtual_memory().used / (1024**3):.2f} GB")
    return df

def train_and_evaluate():
    os.makedirs("models", exist_ok=True)
    df = download_from_mongodb(limit_per_class=320000)

    print("[2/4] Tiền xử lý & chuẩn hóa khuôn mẫu log...")
    df["clean_text"] = df["content"].apply(normalize_log_template)
    df = df[df["clean_text"].str.strip().astype(bool)]

    stratify_col = df["label"] if df["label"].nunique() > 1 and df["label"].value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=stratify_col
    )

    print("[3/4] Huấn luyện mô hình TF-IDF + Logistic Regression trên CPU Intel i7...")
    t0 = time.time()
    lr_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b|<\w+>")),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", n_jobs=-1))
    ])
    lr_pipeline.fit(X_train, y_train)
    train_time_lr = time.time() - t0

    t_inf = time.time()
    y_pred = lr_pipeline.predict(X_test)
    inf_latency_ms = ((time.time() - t_inf) / len(X_test)) * 1000 * 1000  # ms per 1000 logs

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)
    print(f"  -> Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
    print(f"  -> Thời gian train: {train_time_lr:.2f}s | Độ trễ suy luận: {inf_latency_ms:.2f} ms / 1.000 logs")

    # Mô hình 2: Isolation Forest (Unsupervised Backup cho log chưa gán nhãn)
    tfidf_vec = lr_pipeline.named_steps["tfidf"]
    X_train_vec = tfidf_vec.transform(X_train[:50000])
    iso_forest = IsolationForest(n_estimators=100, contamination=0.03, n_jobs=-1, random_state=42)
    iso_forest.fit(X_train_vec)

    # Lưu pipeline tốt nhất
    artifact = {
        "supervised_pipeline": lr_pipeline,
        "unsupervised_iforest": iso_forest,
        "metrics": {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "latency_ms_1k": inf_latency_ms}
    }
    joblib.dump(artifact, config.MODEL_PATH)
    print(f"[4/4] Đã lưu mô hình vào '{config.MODEL_PATH}'.")

if __name__ == "__main__":
    train_and_evaluate()
