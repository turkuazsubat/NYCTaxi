import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# 1. AGRESIF VERİ TEMİZLİK & OUTLIER REMOVAL
# ---------------------------------------------------------
print("📊 Veri yükleniyor...")
df = pd.read_csv('trainlow.csv', parse_dates=['pickup_datetime'])

print(f"İlk satır: {len(df)}")

# --- Q1-Q3 YÖNTEMI İLE OUTLIER TESPITI (RMSE önemlidir!) ---
Q1 = df['fare_amount'].quantile(0.25)
Q3 = df['fare_amount'].quantile(0.75)
IQR = Q3 - Q1
df = df[(df['fare_amount'] >= Q1 - 1.5*IQR) & (df['fare_amount'] <= Q3 + 1.5*IQR)]

# Coğrafi sınırlar (biraz daha esnek ama geçerli)
df = df[(df['fare_amount'] > 2.5) & (df['fare_amount'] < 200)]
df = df[(df['passenger_count'] > 0) & (df['passenger_count'] <= 6)]
df = df[(df['pickup_longitude'] > -74.5) & (df['pickup_longitude'] < -73.5)]
df = df[(df['pickup_latitude'] > 40.5) & (df['pickup_latitude'] < 41.0)]
df = df[(df['dropoff_longitude'] > -74.5) & (df['dropoff_longitude'] < -73.5)]
df = df[(df['dropoff_latitude'] > 40.5) & (df['dropoff_latitude'] < 41.0)]

df = df[(df['dist_haversine'] > 0.1) & (df['dist_haversine'] < 50)] if 'dist_haversine' in df.columns else df

print(f"Sonra satır: {len(df)}")

# --- EKSİK VERİ ---
df.dropna(inplace=True)

# ---------------------------------------------------------
# 2. GELİŞTİRİLMİŞ FEATURE ENGINEERING
# ---------------------------------------------------------
print("✨ Özellikler oluşturuluyor...")

# Tarih özellikleri
df['hour'] = df['pickup_datetime'].dt.hour
df['minute'] = df['pickup_datetime'].dt.minute
df['day_of_week'] = df['pickup_datetime'].dt.dayofweek
df['month'] = df['pickup_datetime'].dt.month
df['day'] = df['pickup_datetime'].dt.day
df['quarter'] = df['pickup_datetime'].dt.quarter

# --- YENİ: Rush Hour Detection ---
conditions_rush = [
    ((df['hour'] >= 7) & (df['hour'] < 10) & (df['day_of_week'] < 5)),  # Morning
    ((df['hour'] >= 17) & (df['hour'] < 20) & (df['day_of_week'] < 5)), # Evening
]
choices_rush = [2, 2]
df['is_rush_hour'] = np.select(conditions_rush, [1, 1], default=0)

# Hafta sonu flag
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

# Gece saatleri (11 PM - 6 AM = yüksek ücretelidir)
df['is_night'] = ((df['hour'] >= 23) | (df['hour'] < 6)).astype(int)

# --- MESAFE METRIKLERI (Tuple unpacking ile optimize) ---
def haversine_vectorized(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))  # km cinsinden

df['haversine_km'] = haversine_vectorized(
    df['pickup_longitude'].values, 
    df['pickup_latitude'].values,
    df['dropoff_longitude'].values, 
    df['dropoff_latitude'].values
)

# Manhattan Distance
df['manhattan_dist'] = (
    np.abs(df['pickup_latitude'] - df['dropoff_latitude']) + 
    np.abs(df['pickup_longitude'] - df['dropoff_longitude'])
)

# Koordinat farkları (lineer kombinasyonlar)
df['lat_diff'] = np.abs(df['pickup_latitude'] - df['dropoff_latitude'])
df['lon_diff'] = np.abs(df['pickup_longitude'] - df['dropoff_longitude'])

# --- YENİ: Konum Kategorileri (Manhattan Bölgeleri) ---
# Manhattan Grid'ini 3x3'e böl
df['pickup_zone_x'] = pd.cut(df['pickup_longitude'], bins=3, labels=[0,1,2]).astype(int)
df['pickup_zone_y'] = pd.cut(df['pickup_latitude'], bins=3, labels=[0,1,2]).astype(int)
df['dropoff_zone_x'] = pd.cut(df['dropoff_longitude'], bins=3, labels=[0,1,2]).astype(int)
df['dropoff_zone_y'] = pd.cut(df['dropoff_latitude'], bins=3, labels=[0,1,2]).astype(int)

# Zone crossing (Inter-borough flag)
df['zone_cross'] = ((df['pickup_zone_x'] != df['dropoff_zone_x']) | 
                    (df['pickup_zone_y'] != df['dropoff_zone_y'])).astype(int)

# Yolcu başına tahmini ücret (normalleştirme)
df['fare_per_person_approx'] = df['haversine_km'] / df['passenger_count']

# ---------------------------------------------------------
# 3. MODEL HAZIRLIĞI
# ---------------------------------------------------------
features = [
    'pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
    'passenger_count', 'haversine_km', 'manhattan_dist', 'lat_diff', 'lon_diff',
    'hour', 'day_of_week', 'month', 'is_rush_hour', 'is_weekend', 'is_night',
    'pickup_zone_x', 'pickup_zone_y', 'dropoff_zone_x', 'dropoff_zone_y', 
    'zone_cross', 'fare_per_person_approx'
]

target = 'fare_amount'
X = df[features].copy()
y = df[target].copy()

# NaN kontrolü
X.fillna(X.median(), inplace=True)

print(f"Feature sayısı: {len(features)}")
print(f"Veri seti boyutu: {len(X)}")

# TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42
)

# --- ROBUST SCALER (Outliers'a karşı daha toleranslı) ---
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. HİPERPARAMETRE OPTİMİZASYONU
# ---------------------------------------------------------
results = {}

print("\n" + "="*60)
print("🔧 Model 1: Optimized XGBoost (BEST FOR THIS DATA)")
print("="*60)

xgb_params = {
    'n_estimators': 300,        # Daha fazla ağaç
    'learning_rate': 0.05,      # Düşük learning rate (daha hassas)
    'max_depth': 6,             # Daha sığ (overfitting önleme)
    'min_child_weight': 5,      # Daha konservatif
    'subsample': 0.8,           # Random sampling (var. azaltma)
    'colsample_bytree': 0.8,    # Feature sampling
    'reg_lambda': 1.0,          # L2 regularization
    'reg_alpha': 0.1,           # L1 regularization
    'random_state': 42,
    'n_jobs': -1,
    'verbosity': 0
}

xgb = XGBRegressor(**xgb_params)
xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)],verbose=False)

y_pred_xgb = xgb.predict(X_test)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
r2_xgb = r2_score(y_test, y_pred_xgb)
results['XGBoost'] = rmse_xgb

print(f"✅ XGBoost RMSE: {rmse_xgb:.4f}")
print(f"✅ XGBoost R²: {r2_xgb:.4f}")

# Feature importance (top 10)
feature_importance = pd.DataFrame({
    'feature': features,
    'importance': xgb.feature_importances_
}).sort_values('importance', ascending=False)
print("\n🎯 Top 10 En Önemli Özellikler:")
print(feature_importance.head(10).to_string(index=False))

# ---------
print("\n" + "="*60)
print("🔧 Model 2: Gradient Boosting (Backup)")
print("="*60)

gb = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    subsample=0.8,
    random_state=42
)

gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_test)
rmse_gb = np.sqrt(mean_squared_error(y_test, y_pred_gb))
r2_gb = r2_score(y_test, y_pred_gb)
results['GradientBoosting'] = rmse_gb

print(f"✅ GB RMSE: {rmse_gb:.4f}")
print(f"✅ GB R²: {r2_gb:.4f}")

# ---------
print("\n" + "="*60)
print("🔧 Model 3: Random Forest (Ensemble Backup)")
print("="*60)

rf = RandomForestRegressor(
    n_estimators=150,
    max_depth=12,
    min_samples_split=15,
    min_samples_leaf=5,
    max_features='sqrt',  # sqrt daha iyi performans
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)
results['RandomForest'] = rmse_rf

print(f"✅ RF RMSE: {rmse_rf:.4f}")
print(f"✅ RF R²: {r2_rf:.4f}")

# ---------
print("\n" + "="*60)
print("🔧 Model 4: KNN (Scaled)")
print("="*60)

knn = KNeighborsRegressor(
    n_neighbors=7,           # Azaltıldı (accuracy için)
    weights='distance',
    metric='minkowski',
    p=1,
    n_jobs=-1
)

knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)
rmse_knn = np.sqrt(mean_squared_error(y_test, y_pred_knn))
r2_knn = r2_score(y_test, y_pred_knn)
results['KNN'] = rmse_knn

print(f"✅ KNN RMSE: {rmse_knn:.4f}")
print(f"✅ KNN R²: {r2_knn:.4f}")

# ---------------------------------------------------------
# 5. ENSEMBİL: Model Ortalaması
# ---------------------------------------------------------
print("\n" + "="*60)
print("🚀 ENSEMBLE: Tüm Modellerin Ağırlıklı Ortalaması")
print("="*60)

# RMSE'ye göre ters ağırlık (daha iyi model daha fazla ağırlık)
weights_dict = {
    'XGBoost': 0.45,
    'GradientBoosting': 0.30,
    'RandomForest': 0.15,
    'KNN': 0.10
}

y_pred_ensemble = (
    weights_dict['XGBoost'] * y_pred_xgb +
    weights_dict['GradientBoosting'] * y_pred_gb +
    weights_dict['RandomForest'] * y_pred_rf +
    weights_dict['KNN'] * y_pred_knn
)

rmse_ensemble = np.sqrt(mean_squared_error(y_test, y_pred_ensemble))
r2_ensemble = r2_score(y_test, y_pred_ensemble)
results['Ensemble'] = rmse_ensemble

print(f"🎯 ENSEMBLE RMSE: {rmse_ensemble:.4f}")
print(f"🎯 ENSEMBLE R²: {r2_ensemble:.4f}")

# ---------------------------------------------------------
# 6. SONUÇLAR & K-FOLD VALİDASYON
# ---------------------------------------------------------
print("\n" + "="*60)
print("📈 SONUÇ RAPORU")
print("="*60)

sorted_results = sorted(results.items(), key=lambda x: x[1])
for i, (model_name, rmse) in enumerate(sorted_results, 1):
    print(f"{i}. {model_name:20} → RMSE: {rmse:.4f}")

best_model_name = sorted_results[0][0]
best_rmse = sorted_results[0][1]

print(f"\n🏆 EN İYİ MODEL: {best_model_name} (RMSE: {best_rmse:.4f})")

# Cross-validation (sadece en iyi model)
print(f"\n📊 5-Fold Cross-Validation ({best_model_name}):")
if best_model_name == 'XGBoost':
    model_cv = xgb
    X_cv = X
elif best_model_name == 'GradientBoosting':
    model_cv = gb
    X_cv = X
elif best_model_name == 'RandomForest':
    model_cv = rf
    X_cv = X
else:
    model_cv = knn
    X_cv = X_train_scaled

cv_scores = cross_val_score(model_cv, X_cv, y, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
cv_rmse_scores = np.sqrt(-cv_scores)

print(f"   Ortalama RMSE: {cv_rmse_scores.mean():.4f}")
print(f"   Std Dev: {cv_rmse_scores.std():.4f}")
print(f"   Min: {cv_rmse_scores.min():.4f}")
print(f"   Max: {cv_rmse_scores.max():.4f}")

print("\n✨ Başarıyla tamamlandı!")

'''
📊 Veri yükleniyor...
İlk satır: 250000
Sonra satır: 221781
✨ Özellikler oluşturuluyor...
Feature sayısı: 21
Veri seti boyutu: 221781

============================================================
🔧 Model 1: Optimized XGBoost (BEST FOR THIS DATA)
============================================================
✅ XGBoost RMSE: 2.0682
✅ XGBoost R²: 0.7503

🎯 Top 10 En Önemli Özellikler:
               feature  importance
          haversine_km    0.582346
        manhattan_dist    0.268624
              lat_diff    0.017340
              lon_diff    0.015732
                  hour    0.012455
            is_weekend    0.011542
      dropoff_latitude    0.008956
fare_per_person_approx    0.008620
           day_of_week    0.008168
              is_night    0.008015

============================================================
🔧 Model 2: Gradient Boosting (Backup)
============================================================
✅ GB RMSE: 2.0787
✅ GB R²: 0.7477

============================================================
🔧 Model 3: Random Forest (Ensemble Backup)
============================================================
✅ RF RMSE: 2.1563
✅ RF R²: 0.7285

============================================================
🔧 Model 4: KNN (Scaled)
============================================================
✅ KNN RMSE: 2.2063
✅ KNN R²: 0.7158

============================================================
🚀 ENSEMBLE: Tüm Modellerin Ağırlıklı Ortalaması
============================================================
🎯 ENSEMBLE RMSE: 2.0703
🎯 ENSEMBLE R²: 0.7498

============================================================
📈 SONUÇ RAPORU
============================================================
1. XGBoost              → RMSE: 2.0682
2. Ensemble             → RMSE: 2.0703
3. GradientBoosting     → RMSE: 2.0787
4. RandomForest         → RMSE: 2.1563
5. KNN                  → RMSE: 2.2063

🏆 EN İYİ MODEL: XGBoost (RMSE: 2.0682)

📊 5-Fold Cross-Validation (XGBoost):
   Ortalama RMSE: 2.0289
   Std Dev: 0.0061
   Min: 2.0200
   Max: 2.0347

✨ Başarıyla tamamlandı!
'''