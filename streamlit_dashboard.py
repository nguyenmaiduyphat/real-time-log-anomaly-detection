import io
import os
import time
import psutil
import pandas as pd
import streamlit as st
import plotly.express as px
import config

st.set_page_config(page_title="Real-Time Log Anomaly Analytics (CSV Engine)", layout="wide")

st.title("Hệ thống Phân tích & Giám sát Bất thường Log Toàn diện từ Dữ liệu CSV (HDFS_v1)")
st.caption("Luồng chạy nền: Hugging Face -> MongoDB Atlas (Deduplicated) -> Kafka -> Spark -> CSV Storage -> Streamlit View")

# ==========================================
# 1. SIDEBAR: ĐIỀU KHIỂN & BỘ LỌC TƯƠNG TÁC
# ==========================================
st.sidebar.header("Điều khiển Dữ liệu & Bộ lọc")

auto_refresh = st.sidebar.toggle("Tự động cập nhật từ CSV (Live)", value=True)
refresh_sec = st.sidebar.slider("Chu kỳ đọc lại CSV (giây)", min_value=5, max_value=60, value=8, step=1)
if st.sidebar.button("Tải lại dữ liệu CSV ngay", use_container_width=True):
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("Bộ lọc Phân tích Chi tiết")

view_limit = st.sidebar.select_slider(
    "Số dòng chi tiết hiển thị trên biểu đồ & bảng",
    options=[500, 1000, 2500, 5000, 10000],
    value=2500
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
# 2. HÀM ĐỌC & PHÂN TÍCH TOÀN BỘ FILE CSV THEO CHUNK
# ==========================================
def analyze_full_csv(csv_path: str, prob_thresh: float, tail_rows: int):
    total_rows = 0
    total_anomalies = 0
    total_true_anomalies = 0
    block_counts = {}
    block_max_prob = {}
    recent_chunks = []

    for chunk in pd.read_csv(csv_path, chunksize=250000):
        n = len(chunk)
        total_rows += n
        if "anomaly_prob" in chunk.columns:
            total_anomalies += int((chunk["anomaly_prob"] >= prob_thresh).sum())
            anom_sub = chunk[chunk["anomaly_prob"] >= prob_thresh]
            if not anom_sub.empty:
                grp = anom_sub.groupby("block_id")["anomaly_prob"].agg(["count", "max"])
                for bid, r in grp.iterrows():
                    block_counts[bid] = block_counts.get(bid, 0) + int(r["count"])
                    block_max_prob[bid] = max(block_max_prob.get(bid, 0.0), float(r["max"]))
        if "label" in chunk.columns:
            total_true_anomalies += int((chunk["label"] == 1).sum())

        recent_chunks.append(chunk.tail(tail_rows))
        if sum(len(c) for c in recent_chunks) > tail_rows * 2:
            recent_chunks = [pd.concat(recent_chunks, ignore_index=True).tail(tail_rows)]

    df_tail = pd.concat(recent_chunks, ignore_index=True).tail(tail_rows) if recent_chunks else pd.DataFrame()

    top_blocks_df = pd.DataFrame([
        {
            "block_id": bid,
            "so_luong_canh_bao": cnt,
            "xac_suat_cao_nhat": round(block_max_prob[bid], 4)
        }
        for bid, cnt in block_counts.items()
    ])
    if not top_blocks_df.empty:
        top_blocks_df = top_blocks_df.sort_values(
            by=["so_luong_canh_bao", "xac_suat_cao_nhat"], ascending=False
        ).head(10)

    return total_rows, total_anomalies, total_true_anomalies, df_tail, top_blocks_df


def export_all_filtered_csv(
    csv_path: str,
    prob_thresh: float,
    status_sel: list,
    p_range: tuple,
    b_search: str,
    k_search: str
) -> bytes:
    """Đọc toàn bộ file CSV theo chunk, áp dụng đúng bộ lọc và xuất toàn bộ bản ghi khớp."""
    out_buffer = io.BytesIO()
    first_chunk = True
    export_cols = ["Thời gian", "seq_id", "block_id", "Trạng thái", "anomaly_prob", "content"]

    for chunk in pd.read_csv(csv_path, chunksize=250000):
        if "anomaly_prob" not in chunk.columns:
            chunk["anomaly_prob"] = chunk["label"].astype(float)
        if "processed_at" not in chunk.columns:
            chunk["processed_at"] = time.time()

        chunk["Trạng thái"] = chunk["anomaly_prob"].apply(
            lambda p: "Bất thường (Anomaly)" if p >= prob_thresh else "Bình thường (Normal)"
        )

        mask = (
            chunk["Trạng thái"].isin(status_sel)
            & (chunk["anomaly_prob"] >= p_range[0])
            & (chunk["anomaly_prob"] <= p_range[1])
        )
        if b_search:
            mask &= chunk["block_id"].astype(str).str.contains(b_search, case=False, na=False)
        if k_search:
            mask &= chunk["content"].astype(str).str.contains(k_search, case=False, na=False)

        filtered = chunk[mask].copy()
        if filtered.empty:
            continue

        filtered["Thời gian"] = pd.to_datetime(filtered["processed_at"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
        filtered["seq_id"] = filtered["seq_id"].astype(str)
        filtered["block_id"] = filtered["block_id"].astype(str)
        filtered["anomaly_prob"] = filtered["anomaly_prob"].round(6)
        filtered["content"] = filtered["content"].astype(str).str.replace(r"[\r\n]+", " ", regex=True).str.strip()

        csv_str = filtered[export_cols].to_csv(
            index=False,
            header=first_chunk,
            quoting=1
        )
        if first_chunk:
            out_buffer.write(b"\xef\xbb\xbf")  # UTF-8 BOM cho Excel
            first_chunk = False
        out_buffer.write(csv_str.encode("utf-8"))

    return out_buffer.getvalue()


# ==========================================
# 3. FRAGMENT HIỂN THỊ LIVE TỪ CSV
# ==========================================
run_interval = f"{refresh_sec}s" if auto_refresh else None

@st.fragment(run_every=run_interval)
def render_csv_analytics():
    pred_exists = os.path.exists(config.CSV_EXPORT_PATH)
    raw_exists = os.path.exists(config.RAW_CSV_PATH)

    if not pred_exists and not raw_exists:
        st.warning("Hệ thống chạy nền (File 1 - 4) đang tải Batch #1 từ Hugging Face và khởi tạo tệp CSV. Vui lòng đợi trong giây lát...")
        return

    active_csv = config.CSV_EXPORT_PATH if pred_exists else config.RAW_CSV_PATH
    file_size_mb = os.path.getsize(active_csv) / (1024 * 1024)
    raw_size_mb = (os.path.getsize(config.RAW_CSV_PATH) / (1024 * 1024)) if raw_exists else 0.0

    st.info(
        f"Nguồn dữ liệu CSV: **`{os.path.basename(active_csv)}`** (`{file_size_mb:,.1f} MB`) | "
        f"Kho lưu trữ gốc CSV: `{raw_size_mb:,.1f} MB` | Cập nhật lúc: `{time.strftime('%H:%M:%S')}`"
    )

    total_rows, total_anomalies, total_true_anomalies, df_recent, top_blocks_df = analyze_full_csv(
        active_csv, threshold, view_limit
    )

    has_predictions = "anomaly_prob" in df_recent.columns
    ram_used = psutil.virtual_memory().used / (1024 ** 3)
    cpu_pct = psutil.cpu_percent()

    if has_predictions and total_anomalies > 0:
        latest_anom = df_recent[df_recent["anomaly_prob"] >= threshold].tail(1)
        latest_bid = latest_anom["block_id"].values[0] if not latest_anom.empty else "N/A"
        latest_prob = latest_anom["anomaly_prob"].values[0] if not latest_anom.empty else 0.0
        st.error(
            f"CẢNH BÁO ĐỎ (TỪ CSV): Tổng cộng {total_anomalies:,} / {total_rows:,} bản ghi CSV vượt ngưỡng bất thường! "
            f"Block gần nhất: `{latest_bid}` (Xác suất: `{latest_prob:.2%}`)"
        )
    else:
        st.success(f"ĐÃ ĐỒNG BỘ CSV: {total_rows:,} bản ghi không trùng lặp đã sẵn sàng phân tích.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tổng Bản ghi trong CSV", f"{total_rows:,}")
    if has_predictions:
        col2.metric(
            f"Bất thường Dự đoán (>= {threshold:.0%})",
            f"{total_anomalies:,}",
            delta=f"{(total_anomalies / max(total_rows, 1)) * 100:.2f}%",
            delta_color="inverse"
        )
    else:
        col2.metric("Nhãn Bất thường Gốc (HDFS_v1)", f"{total_true_anomalies:,}")
    col3.metric("RAM Hệ thống (32GB Max)", f"{ram_used:.2f} GB")
    col4.metric("Tải CPU Intel Core i7", f"{cpu_pct:.1f} %")

    if df_recent.empty:
        return

    if not has_predictions:
        df_recent["anomaly_prob"] = df_recent["label"].astype(float)
        df_recent["processed_at"] = time.time()

    df_recent["Trạng thái"] = df_recent["anomaly_prob"].apply(
        lambda p: "Bất thường (Anomaly)" if p >= threshold else "Bình thường (Normal)"
    )
    df_recent["Thời gian"] = pd.to_datetime(df_recent["processed_at"], unit="s")

    mask = (
        df_recent["Trạng thái"].isin(status_filter)
        & (df_recent["anomaly_prob"] >= prob_range[0])
        & (df_recent["anomaly_prob"] <= prob_range[1])
    )
    if block_search:
        mask &= df_recent["block_id"].astype(str).str.contains(block_search, case=False, na=False)
    if keyword_search:
        mask &= df_recent["content"].astype(str).str.contains(keyword_search, case=False, na=False)

    df_filtered = df_recent[mask].copy()

    if df_filtered.empty:
        st.warning("Không có bản ghi nào khớp với bộ lọc hiện tại.")
        return

    c1, c2 = st.columns([2.2, 1])
    with c1:
        st.subheader(f"Phân bố Xác suất Bất thường từ CSV ({len(df_filtered):,} bản ghi hiển thị)")
        fig = px.scatter(
            df_filtered,
            x="seq_id",
            y="anomaly_prob",
            color="Trạng thái",
            color_discrete_map={
                "Bất thường (Anomaly)": "#E53E3E",
                "Bình thường (Normal)": "#3182CE"
            },
            hover_data=["block_id", "content"]
        )
        fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="Ngưỡng cảnh báo")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Tỷ lệ Trạng thái Phân loại")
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

    if not top_blocks_df.empty:
        st.subheader("Top 10 Block ID có Nhiều Cảnh báo Nhất trên Toàn bộ File CSV")
        st.dataframe(top_blocks_df, use_container_width=True, hide_index=True)

    st.subheader("Dữ liệu Chi tiết Đọc từ File CSV")
    display_cols = ["Thời gian", "seq_id", "block_id", "Trạng thái", "anomaly_prob", "content"]
    st.dataframe(df_filtered[display_cols], use_container_width=True, hide_index=True, height=360)

    export_df = df_filtered[display_cols].copy()
    export_df["Thời gian"] = export_df["Thời gian"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
    export_df["seq_id"] = export_df["seq_id"].astype(str)
    export_df["block_id"] = export_df["block_id"].astype(str)
    export_df["anomaly_prob"] = export_df["anomaly_prob"].round(6)
    export_df["content"] = export_df["content"].astype(str).str.replace(r"[\r\n]+", " ", regex=True).str.strip()

    xlsx_buffer = io.BytesIO()
    with pd.ExcelWriter(xlsx_buffer, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name="Preview_Analytics")
        ws = writer.sheets["Preview_Analytics"]
        ws.freeze_panes = "A2"

        from openpyxl.styles import Font, PatternFill, Alignment
        header_fill = PatternFill(start_color="1A365D", end_color="1A365D", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")

        for col_idx, col_name in enumerate(export_df.columns, start=1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

            col_letter = ws.cell(row=1, column=col_idx).column_letter
            max_len = max(
                len(str(col_name)),
                export_df[col_name].astype(str).map(len).max() if not export_df.empty else 0
            )
            if col_name == "content":
                ws.column_dimensions[col_letter].width = min(max_len + 4, 95)
                for r in range(2, len(export_df) + 2):
                    ws.cell(row=r, column=col_idx).alignment = Alignment(wrap_text=True, vertical="center")
            else:
                ws.column_dimensions[col_letter].width = max_len + 5
                for r in range(2, len(export_df) + 2):
                    ws.cell(row=r, column=col_idx).alignment = Alignment(vertical="center")

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label=f"Tải Excel Mẫu Hiển Thị ({len(export_df):,} dòng - .xlsx)",
            data=xlsx_buffer.getvalue(),
            file_name=f"hdfs_preview_{len(export_df)}_{int(time.time())}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
    with dl_col2:
        if st.button(f"Chuẩn bị Tải TOÀN BỘ Dữ Liệu Khớp Lọc (từ {total_rows:,} dòng CSV)", use_container_width=True):
            with st.spinner("Đang trích xuất toàn bộ bản ghi khớp điều kiện từ kho CSV..."):
                full_csv_bytes = export_all_filtered_csv(
                    active_csv, threshold, status_filter, prob_range, block_search, keyword_search
                )
            st.download_button(
                label="Nhấn vào đây để lưu file CSV Đầy Đủ (.csv)",
                data=full_csv_bytes,
                file_name=f"hdfs_FULL_records_{int(time.time())}.csv",
                mime="text/csv;charset=utf-8-sig",
                use_container_width=True
            )

render_csv_analytics()