import time
import certifi
import psutil
import pandas as pd
import streamlit as st
import plotly.express as px
from pymongo import MongoClient
import config

st.set_page_config(page_title="Real-Time Log Anomaly Detection", layout="wide")

@st.cache_resource
def get_mongo_db():
    client = MongoClient(config.MONGO_URI, tlsCAFile=certifi.where())
    return client[config.MONGO_DB]

db = get_mongo_db()
pred_col = db[config.PRED_COLLECTION]
state_col = db[config.STATE_COLLECTION]

st.title("Hệ thống Giám sát & Phát hiện Bất thường Log Thời gian thực (HDFS_v1)")
st.caption("Kiến trúc: Hugging Face -> MongoDB Atlas -> Apache Kafka -> Spark Structured Streaming -> Streamlit")

# ==========================================
# 1. SIDEBAR: BỘ LỌC TƯƠNG TÁC & ĐIỀU KHIỂN
# ==========================================
st.sidebar.header("Điều khiển Cập nhật & Bộ lọc")

auto_refresh = st.sidebar.toggle("Tự động cập nhật dữ liệu (Live)", value=True)
refresh_sec = st.sidebar.slider("Chu kỳ làm mới (giây)", min_value=3, max_value=30, value=5, step=1)
if st.sidebar.button("Làm mới thủ công ngay", use_container_width=True):
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("Bộ lọc Dữ liệu Truy vấn")

sample_limit = st.sidebar.select_slider(
    "Số lượng log tải về phân tích",
    options=[200, 500, 1000, 2000, 5000],
    value=1000
)

threshold = st.sidebar.slider(
    "Ngưỡng cảnh báo bất thường (Probability)",
    min_value=0.10, max_value=0.99, value=0.75, step=0.01
)

status_filter = st.sidebar.multiselect(
    "Trạng thái phân loại",
    options=["Bất thường (Anomaly)", "Bình thường (Normal)"],
    default=["Bất thường (Anomaly)", "Bình thường (Normal)"]
)

prob_range = st.sidebar.slider(
    "Khoảng xác suất bất thường",
    min_value=0.0, max_value=1.0, value=(0.0, 1.0), step=0.05
)

block_search = st.sidebar.text_input("Lọc theo Block ID (VD: blk_-1608...)", value="").strip()
keyword_search = st.sidebar.text_input("Tìm từ khóa trong nội dung log", value="").strip()

# ==========================================
# 2. FRAGMENT HIỂN THỊ LIVE (KHÔNG NGẮT QUÃNG UI)
# ==========================================
run_interval = f"{refresh_sec}s" if auto_refresh else None

@st.fragment(run_every=run_interval)
def render_live_dashboard():
    # Hiển thị tiến độ vòng lặp Batch trên MongoDB Atlas
    state_doc = state_col.find_one({"_id": "current_status"}) or {}
    if state_doc:
        b_idx = state_doc.get("batch_idx", 0) + 1
        s_row = state_doc.get("start_row", 0)
        e_row = state_doc.get("end_row", 0)
        stage = state_doc.get("stage", "RUNNING")
        st.info(
            f"Chu kỳ MongoDB Atlas: **Batch #{b_idx}/20** (Dòng `{s_row:,}` -> `{e_row:,}`) | "
            f"Trạng thái pipeline: **`{stage}`** | Cập nhật lúc: `{time.strftime('%H:%M:%S')}`"
        )

    # Truy vấn tổng quan từ MongoDB Atlas
    total_docs = pred_col.estimated_document_count()
    anomaly_docs = pred_col.count_documents({"anomaly_prob": {"$gte": threshold}})
    ram_used = psutil.virtual_memory().used / (1024 ** 3)
    cpu_pct = psutil.cpu_percent()

    # Banner Cảnh báo Đỏ
    recent_alerts = list(
        pred_col.find({"anomaly_prob": {"$gte": threshold}}, {"_id": 0})
        .sort("processed_at", -1)
        .limit(1)
    )
    if recent_alerts:
        latest = recent_alerts[0]
        st.error(
            f"CẢNH BÁO ĐỎ: Phát hiện {anomaly_docs:,} sự kiện log bất thường! "
            f"Block gần nhất: `{latest.get('block_id')}` (Xác suất: `{latest.get('anomaly_prob'):.2%}`)"
        )
    else:
        st.success("HỆ THỐNG BÌNH THƯỜNG: Không phát hiện chuỗi log bất thường vượt ngưỡng.")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tổng Log đã xử lý (Atlas)", f"{total_docs:,}")
    col2.metric(
        "Log Bất thường (ngưỡng >= {:.0%})".format(threshold),
        f"{anomaly_docs:,}",
        delta=f"{(anomaly_docs / max(total_docs, 1)) * 100:.2f}%",
        delta_color="inverse"
    )
    col3.metric("RAM đang sử dụng (32GB Max)", f"{ram_used:.2f} GB")
    col4.metric("Tải CPU Intel Core i7", f"{cpu_pct:.1f} %")

    # Xây dựng bộ lọc truy vấn MongoDB kết hợp Pandas
    mongo_query = {
        "anomaly_prob": {"$gte": prob_range[0], "$lte": prob_range[1]}
    }
    if block_search:
        mongo_query["block_id"] = {"$regex": block_search, "$options": "i"}
    if keyword_search:
        mongo_query["content"] = {"$regex": keyword_search, "$options": "i"}

    recent_data = list(
        pred_col.find(mongo_query, {"_id": 0})
        .sort("processed_at", -1)
        .limit(sample_limit)
    )

    if not recent_data:
        st.warning("Chưa có dữ liệu khớp với điều kiện lọc hiện tại hoặc hệ thống đang nạp Batch mới lên MongoDB Atlas.")
        return

    df = pd.DataFrame(recent_data)
    df["Trạng thái"] = df["anomaly_prob"].apply(
        lambda p: "Bất thường (Anomaly)" if p >= threshold else "Bình thường (Normal)"
    )
    df["Thời gian"] = pd.to_datetime(df["processed_at"], unit="s")

    # Lọc theo trạng thái đã chọn ở Sidebar
    df_filtered = df[df["Trạng thái"].isin(status_filter)].copy()

    if df_filtered.empty:
        st.warning("Không có bản ghi nào thuộc trạng thái đã chọn trong tập mẫu hiện tại.")
        return

    # Biểu đồ trực quan hóa
    c1, c2 = st.columns([2.2, 1])
    with c1:
        st.subheader(f"Biểu đồ Lưu lượng & Điểm Bất thường ({len(df_filtered):,} logs hiển thị)")
        fig = px.scatter(
            df_filtered,
            x="Thời gian",
            y="anomaly_prob",
            color="Trạng thái",
            color_discrete_map={
                "Bất thường (Anomaly)": "#E53E3E",
                "Bình thường (Normal)": "#3182CE"
            },
            hover_data=["block_id", "seq_id", "content"]
        )
        fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="Ngưỡng cảnh báo")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Tỷ lệ Phân loại & Top Block Bất thường")
        pie = px.pie(
            df_filtered,
            names="Trạng thái",
            color="Trạng thái",
            color_discrete_map={
                "Bất thường (Anomaly)": "#E53E3E",
                "Bình thường (Normal)": "#3182CE"
            },
            hole=0.4
        )
        pie.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(pie, use_container_width=True)

    # Thống kê Top Block ID có nhiều cảnh báo nhất
    st.subheader("Top 10 Block ID có Mức độ Rủi ro Cao nhất")
    top_blocks = (
        df_filtered.groupby("block_id", as_index=False)
        .agg(
            so_luong_log=("seq_id", "count"),
            xac_suat_max=("anomaly_prob", "max"),
            xac_suat_tb=("anomaly_prob", "mean")
        )
        .sort_values(by=["xac_suat_max", "so_luong_log"], ascending=False)
        .head(10)
    )
    st.dataframe(top_blocks, use_container_width=True, hide_index=True)

    # Bảng dữ liệu chi tiết + Nút tải CSV
    st.subheader("Dữ liệu Log Chi tiết sau khi Lọc")
    display_cols = ["Thời gian", "seq_id", "block_id", "Trạng thái", "anomaly_prob", "content"]
    st.dataframe(df_filtered[display_cols], use_container_width=True, hide_index=True, height=360)

# Chuẩn hóa dữ liệu trước khi xuất CSV để không bị vỡ dòng hoặc lỗi ký tự
    export_df = df_filtered[display_cols].copy()
    export_df["Thời gian"] = export_df["Thời gian"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
    export_df["seq_id"] = export_df["seq_id"].astype(str)
    export_df["block_id"] = export_df["block_id"].astype(str)
    export_df["anomaly_prob"] = export_df["anomaly_prob"].round(6)
    export_df["content"] = (
        export_df["content"]
        .astype(str)
        .str.replace(r"[\r\n]+", " ", regex=True)
        .str.strip()
    )

    xlsx_buffer = io.BytesIO()
    with pd.ExcelWriter(xlsx_buffer, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name="Filtered_Logs")
        ws = writer.sheets["Filtered_Logs"]
        ws.freeze_panes = "A2"  # Cố định dòng tiêu đề khi cuộn

        from openpyxl.styles import Font, PatternFill, Alignment
        header_fill = PatternFill(start_color="1A365D", end_color="1A365D", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")

        for col_idx, col_name in enumerate(export_df.columns, start=1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

            # Tính độ rộng tối đa của từng cột (auto-scale to fit content)
            col_letter = ws.cell(row=1, column=col_idx).column_letter
            max_len = max(
                len(str(col_name)),
                export_df[col_name].astype(str).map(len).max() if not export_df.empty else 0
            )
            # Cột content dài được giới hạn tối đa 95 ký tự và bật wrap_text để dễ đọc
            if col_name == "content":
                ws.column_dimensions[col_letter].width = min(max_len + 4, 95)
                for r in range(2, len(export_df) + 2):
                    ws.cell(row=r, column=col_idx).alignment = Alignment(wrap_text=True, vertical="center")
            else:
                ws.column_dimensions[col_letter].width = max_len + 5
                for r in range(2, len(export_df) + 2):
                    ws.cell(row=r, column=col_idx).alignment = Alignment(vertical="center")

    csv_bytes = export_df.to_csv(
        index=False,
        encoding="utf-8-sig",
        quoting=1  # csv.QUOTE_ALL: bọc dấu ngoặc kép tất cả các cột để tránh dấu phẩy trong log làm lệch cột
    ).encode("utf-8-sig")
    st.download_button(
        label="Tải xuống dữ liệu đã lọc (CSV)",
        data=csv_bytes,
        file_name=f"hdfs_filtered_logs_{int(time.time())}.csv",
        mime="text/csv"
    )

render_live_dashboard()