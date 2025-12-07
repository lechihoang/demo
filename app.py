"""
Streamlit App: Dự đoán Tốc độ Gió Bão

Ứng dụng hiển thị đường đi của bão trên bản đồ và so sánh 
giá trị tốc độ gió dự đoán với giá trị thực tế.

Hỗ trợ 2 loại model:
- ML (Machine Learning): ElasticNet, Random Forest, XGBoost, KNN, SVR
- DL (Deep Learning): LSTM, 1D CNN, CNN-LSTM
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import folium
from streamlit_folium import st_folium
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CẤU HÌNH TRANG
# ============================================================
st.set_page_config(
    page_title="Storm Wind Speed Prediction",
    layout="wide"
)

st.title("Dự đoán Tốc độ Gió Bão")
st.markdown("Hiển thị đường đi của bão và so sánh giá trị dự đoán vs thực tế")

# ============================================================
# CẤU HÌNH MODEL
# Mỗi model có:
# - file: đường dẫn đến file model đã train
# - type: "ml" (Machine Learning) hoặc "dl" (Deep Learning)
# ============================================================
MODEL_CONFIG = {
    "ElasticNet": {"file": "model/elasticnet_model.pkl", "type": "ml"},
    "Random Forest": {"file": "model/random_forest_model.pkl", "type": "ml"},
    "XGBoost": {"file": "model/xgboost_model.pkl", "type": "ml"},
    "KNN": {"file": "model/knn_model.pkl", "type": "ml"},
    "SVR": {"file": "model/svr_model.pkl", "type": "ml"},
    "LSTM": {"file": "model/lstm_model.keras", "type": "dl"},
    "1D CNN": {"file": "model/cnn_model.keras", "type": "dl"},
    "CNN-LSTM": {"file": "model/cnn_lstm_model.keras", "type": "dl"}
}

# Số timesteps cho Deep Learning models
# Sử dụng 4 điểm quá khứ (24h = 4 x 6h) để dự đoán điểm tiếp theo
TIMESTEPS = 4

# Tải dữ liệu test, model

@st.cache_data
def load_test_data():
    """Tải dữ liệu test từ file CSV"""
    return pd.read_csv("test_data.csv")


@st.cache_resource
def load_ml_model(model_path):
    """Tải model Machine Learning (sklearn/xgboost) từ file pickle"""
    return joblib.load(model_path)


def load_dl_model(model_path):
    """Tải model Deep Learning (Keras) từ file .keras với session cache"""
    # Cache model trong session_state để không load lại mỗi lần
    cache_key = f"dl_model_{model_path}"
    if cache_key not in st.session_state:
        from tensorflow import keras
        st.session_state[cache_key] = keras.models.load_model(model_path)
    return st.session_state[cache_key]


# Xử lí dữ liệu cho deep learning, trả về dữ liệu dạng sequence của 
# 4 điểm dữ liệu trước đó

def create_sequences_for_storm(X_data, timesteps=4):
    """
    Tạo sequences từ dữ liệu của 1 cơn bão cho Deep Learning models.
    
    Deep Learning models (LSTM, CNN) cần input dạng sequence:
    - Sử dụng 4 điểm liên tiếp (timesteps) để dự đoán điểm thứ 5
    - Ví dụ: [điểm 0,1,2,3] -> dự đoán điểm 4
             [điểm 1,2,3,4] -> dự đoán điểm 5
    
    Parameters:
    -----------
    X_data : DataFrame
        Features của 1 cơn bão, đã được sắp xếp theo thời gian
    timesteps : int
        Số điểm quá khứ sử dụng cho mỗi prediction (mặc định: 4)
    
    Returns:
    --------
    X_seq : numpy array, shape (n_sequences, timesteps, n_features)
        Các sequences đã tạo
    valid_indices : list
        Danh sách index của các điểm có prediction
        (4 điểm đầu tiên không có prediction vì thiếu dữ liệu quá khứ)
    """
    # Lấy tên các cột features (bỏ storm_id)
    feature_cols = [col for col in X_data.columns if col != 'storm_id']
    storm_X = X_data[feature_cols].values
    
    X_sequences = []
    valid_indices = []
    
    # Tạo sliding windows
    for i in range(len(storm_X) - timesteps):
        # Lấy 4 điểm liên tiếp làm input
        X_sequences.append(storm_X[i:i+timesteps])
        # Điểm được predict là điểm thứ 5 (index = i + timesteps)
        valid_indices.append(i + timesteps)
    
    if len(X_sequences) == 0:
        return None, []
    
    X_seq = np.array(X_sequences)
    return X_seq, valid_indices


# Tải dữ liệu
with st.spinner("Đang tải dữ liệu..."):
    test_data = load_test_data()

# Chọn bão muốn xem, model muốn sử dụng
col_storm, col_model = st.columns(2)

with col_storm:
    # Tạo mapping storm_id -> display name (id - pr_name)
    storm_mapping = test_data[['storm_id', 'pr_name']].drop_duplicates()
    storm_mapping['display'] = storm_mapping['storm_id'] + ' (' + storm_mapping['pr_name'] + ')'
    storm_options = storm_mapping.sort_values('storm_id')['display'].tolist()
    
    selected_display = st.selectbox("Chọn cơn bão:", storm_options, index=0)
    # Lấy storm_id từ display name
    storm = selected_display.split(' (')[0]

with col_model:
    models = list(MODEL_CONFIG.keys())
    model_name = st.selectbox("Chọn model:", models, index=0)

# Kiểm tra file model có tồn tại không
cfg = MODEL_CONFIG[model_name]
if not os.path.exists(cfg["file"]):
    st.error(f"Model {model_name} chưa được lưu. Vui lòng thêm file {cfg['file']}")
    st.stop()

# Lọc dữ liệu theo cơn bão đã chọn và sắp xếp theo thời gian
df = test_data[test_data['storm_id'] == storm].copy()
df = df.sort_values('datetime').reset_index(drop=True)

# Bỏ các cột model không dùng,
exclude_cols = ['storm_id', 'datetime', 'actual_windspeed', 'lat_original', 'lon_original', 'pr_name']
X = df.drop(columns=exclude_cols)

# Dự đoán tùy theo loại model
if cfg["type"] == "ml":
    # ML models: dự đoán trực tiếp từ features của mỗi điểm
    model = load_ml_model(cfg["file"])
    df['predicted'] = model.predict(X)
else:
    # DL models: cần tạo sequence trước khi dự đoán
    X_seq, valid_idx = create_sequences_for_storm(X, timesteps=TIMESTEPS)
    
    # Kiểm tra có đủ dữ liệu để tạo sequence không
    if X_seq is None or len(valid_idx) == 0:
        st.warning(f"Cơn bão {storm} không đủ {TIMESTEPS + 1} điểm quan sát cho model {model_name}")
        st.stop()
    
    # Load model Deep Learning
    with st.spinner(f"Đang tải model {model_name}..."):
        model = load_dl_model(cfg["file"])
    
    # Dự đoán và gán vào vị trí
    with st.spinner("Đang dự đoán..."):
        preds = model.predict(X_seq, verbose=0).flatten()
    df['predicted'] = np.nan
    for i, idx in enumerate(valid_idx):
        df.loc[idx, 'predicted'] = preds[i]

# Tính sai số (error = predicted - actual)
df['error'] = df['predicted'] - df['actual_windspeed']

# Đếm số điểm có/không có prediction (cho DL models)
n_missing = df['predicted'].isna().sum()
n_predicted = len(df) - n_missing

# Hiển thị thông báo nếu có điểm không dự đoán được (DL models)
if cfg["type"] == "dl" and n_missing > 0:
    st.info(f"{n_missing} điểm đầu tiên không có dự đoán do thiếu dữ liệu quá khứ (model cần {TIMESTEPS} điểm trước đó)")

# Hiển thị thông tin bão gồm số điểm dữ liệu, tốc độ gió 
# cao nhất, MAE, khoảng thời gian bão hoạt động
c1, c2, c3 = st.columns(3)
c1.metric("Số điểm quan sát", f"{n_predicted}/{len(df)}" if n_missing > 0 else len(df))
c2.metric("Tốc độ gió max", f"{df['actual_windspeed'].max():.1f} m/s")
# Tính MAE chỉ trên các điểm có prediction
mae = df['error'].dropna().abs().mean()
c3.metric("MAE", f"{mae:.2f} m/s")

start_date = str(df['datetime'].iloc[0])[:10]
end_date = str(df['datetime'].iloc[-1])[:10]
st.metric("Thời gian", f"{start_date} → {end_date}")

# Biểu đồ đường đi của bão
st.subheader(f"Đường đi của bão: {storm}")

# Tạo bản đồ và fit bounds để khi chọn một bão
# map sẽ tự động chỉnh để thấy toàn bộ đường đi của bão
# trong khung hình
m = folium.Map()
sw = [df['lat_original'].min(), df['lon_original'].min()]
ne = [df['lat_original'].max(), df['lon_original'].max()]
m.fit_bounds([sw, ne], padding=[30, 30])

# Vẽ đường đi của bão
coords = list(zip(df['lat_original'], df['lon_original']))
folium.PolyLine(coords, weight=3, color='red', opacity=0.8).add_to(m)

# Tạo nội dung cho từng điểm quan sát
for idx, row in df.iterrows():
    dt_str = str(row['datetime'])[:19]
    time_label = str(row['datetime'])[5:16]  # Format: MM-DD HH:MM
    
    # Nội dung khi bấm vào điểm dữ liệu
    if pd.isna(row['predicted']):
        popup = f"""
        <div style="width: 200px;">
            <b>{storm}</b><br>
            <b>Thời gian:</b> {dt_str}<br>
            <b>Tốc độ gió:</b> {row['actual_windspeed']:.1f} m/s<br>
            <b>Dự đoán:</b> <i>Không có (thiếu dữ liệu)</i>
        </div>
        """
    else:
        popup = f"""
        <div style="width: 200px;">
            <b>{storm}</b><br>
            <b>Thời gian:</b> {dt_str}<br>
            <b>Tốc độ gió:</b> {row['actual_windspeed']:.1f} m/s<br>
            <b>Dự đoán:</b> {row['predicted']:.1f} m/s<br>
            <b>Sai số:</b> {row['error']:.2f} m/s
        </div>
        """
    
    # Dùng file a.png để làm icon thể hiện vị trí của điểm quan sát
    icon = folium.CustomIcon('a.png', icon_size=(24, 24), icon_anchor=(12, 12))
    folium.Marker(
        [row['lat_original'], row['lon_original']], 
        popup=folium.Popup(popup, max_width=250), 
        icon=icon
    ).add_to(m)
    
    # Hiển thị thời gian bên dưới icon của bão
    folium.Marker(
        [row['lat_original'], row['lon_original']],
        icon=folium.DivIcon(
            icon_size=(80, 20), 
            icon_anchor=(40, -18),
            html=f'<div style="font-size: 9px; color: #333; text-align: center; white-space: nowrap;">{time_label}</div>'
        )
    ).add_to(m)

st_folium(m, use_container_width=True, height=700)

st.subheader("So sánh Dự đoán vs Thực tế")

# Biểu đồ time series: tốc độ gió theo thời gian (full width)
fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=list(range(len(df))), 
    y=df['actual_windspeed'], 
    mode='lines+markers', 
    name='Thực tế', 
    line=dict(color='blue', width=2), 
    marker=dict(size=8)
))
fig1.add_trace(go.Scatter(
    x=list(range(len(df))), 
    y=df['predicted'], 
    mode='lines+markers', 
    name='Dự đoán', 
    line=dict(color='red', width=2, dash='dash'), 
    marker=dict(size=8)
))
fig1.update_layout(
    title="Tốc độ gió theo thời gian", 
    xaxis_title="Điểm quan sát", 
    yaxis_title="Tốc độ gió (m/s)", 
    height=400, 
    legend=dict(orientation="h", yanchor="bottom", y=1.02)
)
st.plotly_chart(fig1, use_container_width=True)

# Bảng kết quả dự đoán với mỗi điểm qua sát, gồm thời gian, kinh độ, vĩ độ, 
# tốc độ gió thực tế, tốc độ gió dự đoán, sai số giữa dự đoán và thực tế
st.subheader("Chi tiết các điểm quan sát")
table = df[['datetime', 'lat_original', 'lon_original', 'actual_windspeed', 'predicted', 'error']].copy()
table['datetime'] = table['datetime'].astype(str).str[:19]
# Thay NaN bằng text cho dễ đọc
table['predicted'] = table['predicted'].apply(lambda x: 'N/A' if pd.isna(x) else f'{x:.2f}')
table['error'] = table['error'].apply(lambda x: 'N/A' if pd.isna(x) else f'{x:.2f}')
table.columns = ['Thời gian', 'Vĩ độ', 'Kinh độ', 'Thực tế (m/s)', 'Dự đoán (m/s)', 'Sai số (m/s)']
st.dataframe(table, use_container_width=True, hide_index=True)
