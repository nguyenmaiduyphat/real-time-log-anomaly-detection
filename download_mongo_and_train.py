import os
import re
import time
import joblib
import psutil
import certifi
import pandas as pd
from pymongo import MongoClient
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import config

def normalize_log_template(log_line: str) -> str:
    text = re.sub(r"blk_-?\d+", "<BLK>", str(log_line))
    text = re.sub(r"\d+\.\d+\.\d+\.\d+(:\d+)?", "<IP>", text)
    text = re.sub(r"\b\d+\b", "<NUM>", text)
    return text.lower().strip()

def download_from_mongodb(limit_per_class: int = 320000) -> pd.DataFrame:
    print("[1/4] Đang tải dữ liệu huấn luyện cân bằng từ MongoDB Atlas...")
    client = MongoClient(config.MONGO_URI, tlsCAFile=certifi.where())
    col = client[config.MONGO_DB][config.RAW_COLLECTION]

    total_in_mongo = col.estimated_document_count()
    print(f"  -> Tổng số bản ghi hiện có trong MongoDB Atlas: {total_in_mongo:,} dòng.")

    anomalies = list(
        col.find({"label": 1}, {"_id": 0, "seq_id": 1, "block_id": 1, "content": 1, "label": 1})
        .limit(limit_per_class)
    )
    normal_target = len(anomalies) if len(anomalies) > 0 else 50000
    normals = list(col.aggregate([
        {"$match": {"label": 0}},
        {"$sample": {"size": normal_target}},
        {"$project": {"_id": 0, "seq_id": 1, "block_id": 1, "content": 1, "label": 1}}
    ]))

    df = pd.DataFrame(anomalies + normals).sort_values("seq_id").reset_index(drop=True)
    print(f"  -> Đã tải {len(df):,} dòng (Normal: {len(normals):,}, Anomaly: {len(anomalies):,}). RAM: {psutil.virtual_memory().used / (1024**3):.2f} GB")
    return df

def train_and_evaluate():
    os.makedirs("models", exist_ok=True)
    df = download_from_mongodb(limit_per_class=320000)

    print("[2/4] Tiền xử lý & gom chuỗi sự kiện theo phiên block_id...")
    df["clean_text"] = df["content"].apply(normalize_log_template)
    df = df[df["clean_text"].str.strip().astype(bool)]

    df_grouped = (
        df.groupby("block_id", as_index=False)
        .agg(clean_text=("clean_text", " ".join), label=("label", "max"))
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    print(f"  -> Sau khi gom theo block_id: {len(df_grouped):,} sessions (Normal: {(df_grouped['label']==0).sum():,}, Anomaly: {(df_grouped['label']==1).sum():,})")

    if df_grouped["label"].nunique() < 2 or df_grouped["label"].value_counts().min() < 2:
        if os.path.exists(config.MODEL_PATH):
            print("[Cảnh báo] Batch hiện tại chỉ có 1 nhãn duy nhất. Giữ nguyên mô hình từ batch trước.")
            return
        raise ValueError("Batch đầu tiên không đủ 2 nhãn (Normal & Anomaly) để huấn luyện.")

    X_train, X_test, y_train, y_test = train_test_split(
        df_grouped["clean_text"],
        df_grouped["label"],
        test_size=0.2,
        random_state=42,
        stratify=df_grouped["label"]
    )

    print("[3/4] Huấn luyện mô hình Session-level TF-IDF + Logistic Regression trên CPU Intel i7...")
    t0 = time.time()
    lr_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 3), token_pattern=r"(?u)\b\w+\b|<\w+>")),
        ("clf", LogisticRegression(max_iter=500, C=2.0, class_weight="balanced", n_jobs=-1))
    ])
    lr_pipeline.fit(X_train, y_train)
    train_time_lr = time.time() - t0

    t_inf = time.time()
    y_pred = lr_pipeline.predict(X_test)
    inf_latency_ms = ((time.time() - t_inf) / max(len(X_test), 1)) * 1000 * 1000

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)
    print(f"  -> Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
    print(f"  -> Thời gian train: {train_time_lr:.2f}s | Độ trễ suy luận: {inf_latency_ms:.2f} ms / 1.000 sessions")

    tfidf_vec = lr_pipeline.named_steps["tfidf"]
    X_train_vec = tfidf_vec.transform(X_train[:50000])
    iso_forest = IsolationForest(n_estimators=100, contamination=0.03, n_jobs=-1, random_state=42)
    iso_forest.fit(X_train_vec)

    artifact = {
        "supervised_pipeline": lr_pipeline,
        "unsupervised_iforest": iso_forest,
        "metrics": {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "latency_ms_1k": inf_latency_ms}
    }
    joblib.dump(artifact, config.MODEL_PATH)
    print(f"[4/4] Đã lưu mô hình vào '{config.MODEL_PATH}'.")

if __name__ == "__main__":
    train_and_evaluate()