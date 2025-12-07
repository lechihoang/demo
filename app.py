"""
Streamlit App: Dự đoán Tốc độ Gió Bão

Ứng dụng hiển thị đường đi của bão trên bản đồ và so sánh 
giá trị tốc độ gió dự đoán với giá trị thực tế.
Sử dụng model Random Forest.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import folium
from streamlit_folium import st_folium
import os
from math import radians, sin, cos, sqrt, atan2
import warnings
warnings.filterwarnings('ignore')

# Cấu hình trang
st.set_page_config(page_title="Storm Wind Speed Prediction", layout="wide")
st.title("Dự đoán Tốc độ Gió Bão")
st.markdown("Hiển thị đường đi của bão và so sánh giá trị dự đoán vs thực tế")

# Đường dẫn model
MODEL_PATH = "model/random_forest_model.pkl"

@st.cache_data
def load_test_data():
    return pd.read_csv("test_data.csv")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def haversine(lat1, lon1, lat2, lon2):
    """Tính khoảng cách giữa 2 điểm theo km"""
    R = 6371
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1-a))

def translate_storm_type(storm_type):
    """Dịch loại bão sang tiếng Việt"""
    translations = {
        'TD': 'Áp thấp nhiệt đới',
        'TS': 'Bão nhiệt đới',
        'TY': 'Cuồng phong',
        'STY': 'Siêu bão',
    }
    return translations.get(storm_type, storm_type)

# Tải dữ liệu và model
with st.spinner("Đang tải dữ liệu..."):
    test_data = load_test_data()

if not os.path.exists(MODEL_PATH):
    st.error(f"Model chưa được lưu. Vui lòng thêm file {MODEL_PATH}")
    st.stop()

model = load_model()

# Chọn bão
storm_mapping = test_data[['storm_id', 'pr_name']].drop_duplicates()
storm_mapping['display'] = storm_mapping['storm_id'] + ' (' + storm_mapping['pr_name'] + ')'
storm_options = storm_mapping.sort_values('storm_id')['display'].tolist()
selected_display = st.selectbox("Chọn cơn bão:", storm_options, index=0)
storm = selected_display.split(' (')[0]

# Lọc và chuẩn bị dữ liệu
df = test_data[test_data['storm_id'] == storm].copy()
df = df.sort_values('datetime').reset_index(drop=True)

# Dự đoán
exclude_cols = ['storm_id', 'datetime', 'actual_windspeed', 'lat_original', 'lon_original', 'pr_name', 'move_speed_original', 'max_storm_type']
X = df.drop(columns=[c for c in exclude_cols if c in df.columns])
df['predicted'] = model.predict(X)
df['error'] = df['predicted'] - df['actual_windspeed']

# Tính tổng quãng đường và tốc độ di chuyển
total_distance = sum(
    haversine(df['lat_original'].iloc[i-1], df['lon_original'].iloc[i-1],
              df['lat_original'].iloc[i], df['lon_original'].iloc[i])
    for i in range(1, len(df))
)
total_hours = (len(df) - 1) * 6
avg_speed = total_distance / total_hours if total_hours > 0 else 0

# Hiển thị thông tin bão
c1, c2, c3 = st.columns(3)
c1.metric("Số điểm quan sát", len(df))
c2.metric("Tốc độ gió cao nhất", f"{df['actual_windspeed'].max():.1f} m/s")
c3.metric("Tốc độ di chuyển trung bình", f"{avg_speed:.2f} km/h")

c4, c5, c6 = st.columns(3)
c4.metric("Tổng quãng đường", f"{total_distance:.1f} km")
# Lấy loại bão cao nhất từ cột max_storm_type và dịch sang tiếng Việt
storm_type = df['max_storm_type'].iloc[0] if 'max_storm_type' in df.columns else None
storm_type_vn = translate_storm_type(storm_type) if storm_type else "Không xác định"
c5.metric("Cấp độ bão cao nhất", storm_type_vn)
c6.metric("Thời gian hoạt động", f"{str(df['datetime'].iloc[0])[:10]} → {str(df['datetime'].iloc[-1])[:10]}")


# Bản đồ đường đi của bão
storm_name = df['pr_name'].iloc[0]
st.subheader(f"Đường đi của bão: {storm_name}")
m = folium.Map()
sw = [df['lat_original'].min(), df['lon_original'].min()]
ne = [df['lat_original'].max(), df['lon_original'].max()]
m.fit_bounds([sw, ne], padding=[30, 30])

coords = list(zip(df['lat_original'], df['lon_original']))
folium.PolyLine(coords, weight=3, color='red', opacity=0.8).add_to(m)

# Tính tốc độ di chuyển cho mỗi điểm
df['move_speed_kmh'] = 0.0
for i in range(1, len(df)):
    dist = haversine(df['lat_original'].iloc[i-1], df['lon_original'].iloc[i-1],
                     df['lat_original'].iloc[i], df['lon_original'].iloc[i])
    df.loc[df.index[i], 'move_speed_kmh'] = dist / 6

storm_name = df['pr_name'].iloc[0]

for idx, row in df.iterrows():
    dt_str = str(row['datetime'])[:19]
    time_label = str(row['datetime'])[5:16]
    popup = f"""
    <div style="width: 300px;">
        <b>{storm_name}</b><br>
        <b>Thời gian:</b> {dt_str}<br>
        <b>Tốc độ di chuyển:</b> {row['move_speed_kmh']:.1f} km/h<br>
        <b>Tốc độ gió thực tế:</b> {row['actual_windspeed']:.1f} m/s<br>
        <b>Tốc độ gió dự đoán:</b> {row['predicted']:.1f} m/s
    </div>
    """
    icon = folium.CustomIcon('a.png', icon_size=(24, 24), icon_anchor=(12, 12))
    folium.Marker([row['lat_original'], row['lon_original']], 
                  popup=folium.Popup(popup, max_width=250), icon=icon).add_to(m)
    folium.Marker([row['lat_original'], row['lon_original']],
                  icon=folium.DivIcon(icon_size=(80, 20), icon_anchor=(40, -18),
                  html=f'<div style="font-size: 9px; color: #333; text-align: center;">{time_label}</div>')).add_to(m)

st_folium(m, use_container_width=True, height=700)

# Biểu đồ so sánh
st.subheader("So sánh Dự đoán vs Thực tế")
fig = go.Figure()
fig.add_trace(go.Scatter(x=list(range(len(df))), y=df['actual_windspeed'], 
              mode='lines+markers', name='Thực tế', line=dict(color='blue', width=2)))
fig.add_trace(go.Scatter(x=list(range(len(df))), y=df['predicted'], 
              mode='lines+markers', name='Dự đoán', line=dict(color='red', width=2, dash='dash')))
fig.update_layout(title="Tốc độ gió theo thời gian", xaxis_title="Điểm quan sát", 
                  yaxis_title="Tốc độ gió (m/s)", height=400,
                  legend=dict(orientation="h", yanchor="bottom", y=1.02))
st.plotly_chart(fig, use_container_width=True)

# Bảng chi tiết
st.subheader("Chi tiết các điểm quan sát")
table = df[['datetime', 'lat_original', 'lon_original', 'actual_windspeed', 'predicted', 'error']].copy()
table['datetime'] = table['datetime'].astype(str).str[:19]
table['predicted'] = table['predicted'].apply(lambda x: f'{x:.2f}')
table['error'] = table['error'].apply(lambda x: f'{x:.2f}')
table.columns = ['Thời gian', 'Vĩ độ', 'Kinh độ', 'Thực tế (m/s)', 'Dự đoán (m/s)', 'Sai số (m/s)']
st.dataframe(table, use_container_width=True, hide_index=True)
