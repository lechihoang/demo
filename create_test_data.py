"""
Script tạo file test_data.csv cho Streamlit app
Lấy test data giống 100% với wind_speed_prediction.ipynb
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler

# 1. Load feature_engineering.csv
print("Loading feature_engineering.csv...")
df_fe = pd.read_csv("feature_engineering.csv")
print(f"Feature engineering shape: {df_fe.shape}")

# Lưu datetime trước khi drop
pt_datetimeUTC = df_fe['pt_dateTimeISO'].copy()

# Drop datetime column như trong notebook
df = df_fe.drop(columns=['pt_dateTimeISO'])

# 2. Extract storm_id và tạo pr_year
storm_ids = df['storm_id'].copy()
df['pr_year'] = storm_ids.str.split('-').str[0].astype(int)

# 3. Chia train/test theo năm (split_year = 2018)
split_year = 2018
test_set = df[df['pr_year'] > split_year].copy()
test_indices = df['pr_year'] > split_year

print(f"Test set size: {len(test_set)} (năm > {split_year})")

# Lấy datetime tương ứng với test set
test_datetime = pt_datetimeUTC[test_indices].reset_index(drop=True)

# Drop pr_year
test_set = test_set.drop(columns=['pr_year'])

# 4. Tách features và target
X_test = test_set.drop('pt_windSpeedMPS', axis=1)
y_test = test_set['pt_windSpeedMPS']

# Lưu tọa độ gốc trước khi scale
lat_original = X_test['pt_lat'].values.copy()
lon_original = X_test['pt_lon'].values.copy()
move_speed_original = X_test['pt_moveSpeedMPS'].values.copy()

# 5. Load scaler và scale dữ liệu
print("Loading scaler...")
scaler = joblib.load("model/scaler.pkl")

# Columns không scale (sin/cos)
exclude_from_scaling = ['storm_id', 'move_dir_sin', 'move_dir_cos', 'month_sin', 'month_cos', 'hour_sin', 'hour_cos']
cols_to_scale = [col for col in X_test.columns if col not in exclude_from_scaling]

# Scale
X_test_scaled = X_test.copy()
X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

# 6. Load dataset.csv để lấy pr_name và pr_maxStormType
print("Loading dataset.csv for pr_name and max_storm_type...")
df_dataset = pd.read_csv("dataset.csv")

# Tạo mapping storm_id -> pr_name, pr_maxStormType
storm_info = df_dataset[['storm_id', 'pr_name', 'pr_maxStormType', 'pt_dateTimeISO', 'pt_lat', 'pt_lon']].copy()

# 7. Tạo test_data DataFrame
test_data = X_test_scaled.copy()
test_data['actual_windspeed'] = y_test.values
test_data['lat_original'] = lat_original
test_data['lon_original'] = lon_original
test_data['move_speed_original'] = move_speed_original
test_data['datetime'] = test_datetime.values

# 8. Match với dataset.csv để lấy pr_name và max_storm_type
# Tạo key để match: storm_id + lat + lon (làm tròn để tránh lỗi floating point)
test_data['match_key'] = test_data['storm_id'] + '_' + test_data['lat_original'].round(1).astype(str) + '_' + test_data['lon_original'].round(1).astype(str)
storm_info['match_key'] = storm_info['storm_id'] + '_' + storm_info['pt_lat'].round(1).astype(str) + '_' + storm_info['pt_lon'].round(1).astype(str)

# Lấy unique mapping
storm_mapping = storm_info.drop_duplicates(subset=['match_key'])[['match_key', 'pr_name', 'pr_maxStormType']]

# Merge
test_data = test_data.merge(storm_mapping, on='match_key', how='left')
test_data = test_data.drop(columns=['match_key'])
test_data = test_data.rename(columns={'pr_maxStormType': 'max_storm_type'})

# 9. Sắp xếp lại columns cho đẹp
# Đưa các cột metadata lên đầu
metadata_cols = ['storm_id', 'datetime', 'lat_original', 'lon_original', 'move_speed_original', 'pr_name', 'max_storm_type', 'actual_windspeed']
feature_cols = [col for col in test_data.columns if col not in metadata_cols]
final_cols = metadata_cols + feature_cols
test_data = test_data[final_cols]

# 10. Save to CSV
print(f"Saving test_data.csv with {len(test_data)} rows...")
test_data.to_csv("test_data.csv", index=False)

print("\nDone! test_data.csv created successfully.")
print(f"Columns: {test_data.columns.tolist()}")
print(f"\nSample storms in test data:")
print(test_data['storm_id'].unique()[:10])
