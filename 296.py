import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import math

# ---------------------------------------------------------
# 1. VERİ YÜKLEME VE TEMİZLİK (DATA LOADING & CLEANING)
# ---------------------------------------------------------
print("Veri yükleniyor...")
# Daha fazla veri ile başlıyoruz.
df = pd.read_csv('train.csv', nrows=250000, parse_dates=['pickup_datetime'])

# --- MANTIKLI FİLTRELEME (RELATIONAL ALGEBRA) ---
# New York sınırları dışını ve hatalı ücretleri atıyoruz.
# fare_amount üst sınırını 100 olarak düşürdük.
df = df[(df['fare_amount'] > 2.5) & (df['fare_amount'] < 100)]
df = df[(df['passenger_count'] > 0) & (df['passenger_count'] < 7)]
df = df[(df['pickup_longitude'] > -75) & (df['pickup_longitude'] < -73)]
df = df[(df['pickup_latitude'] > 40) & (df['pickup_latitude'] < 42)]
df = df[(df['dropoff_longitude'] > -75) & (df['dropoff_longitude'] < -73)]
df = df[(df['dropoff_latitude'] > 40) & (df['dropoff_latitude'] < 42)]

# --- EKSİK VERİ YÖNETİMİ (MISSING VALUES) ---
df.dropna(inplace=True)

# ---------------------------------------------------------
# 2. FEATURE ENGINEERING & NUMPY OPTIMIZATION
# ---------------------------------------------------------
print("Özellikler türetiliyor (Feature Engineering)...")

# Tarih bilgisini parçalıyoruz
df['hour'] = df['pickup_datetime'].dt.hour
df['year'] = df['pickup_datetime'].dt.year
df['weekday'] = df['pickup_datetime'].dt.weekday
df['month'] = df['pickup_datetime'].dt.month # Ay bilgisini de ekledik

# Günün döngüsel doğasını daha iyi yakalamak için sinüs/kosinüs dönüşümleri
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

# Hafta içi/hafta sonu ikili değişkeni
df['is_weekend'] = (df['weekday'] >= 5).astype(int)

# --- NUMPY SELECT (Hocanın İstediği Optimizasyon) ---
# Taksi tarifeleri saate göre değişir. Bunu döngü yerine Numpy ile yapıyoruz.
conditions = [
    (df['hour'].between(6, 20)) & (df['weekday'] < 5), # Hafta içi gündüz (Tarife 1)
    (df['weekday'] >= 5) # Hafta sonu (Tarife 3)
]
choices = [1, 3]
# Koşullar sağlanmazsa Gece tarifesi (2) varsayılır.
df['tariff_type'] = np.select(conditions, choices, default=2)

# --- MESAFE HESAPLAMALARI (DISTANCE METRICS) ---

# A) Manhattan Distance (Şehir İçi Izgara Yapısı İçin En İyisi)
def manhattan_distance(lat1, lon1, lat2, lon2):
    return np.abs(lat1 - lat2) + np.abs(lon1 - lon2)

df['dist_manhattan'] = manhattan_distance(df['pickup_latitude'], df['pickup_longitude'],
                                          df['dropoff_latitude'], df['dropoff_longitude'])

# B) Haversine Distance (Kuş Bakışı / Dünya Üzerindeki Gerçek Mesafe)
def haversine_np(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    km = 6367 * c # Dünya yarıçapı
    return km

df['dist_haversine'] = haversine_np(df['pickup_longitude'], df['pickup_latitude'],
                                    df['dropoff_longitude'], df['dropoff_latitude'])

# Mesafe kareleri eklendi
df['dist_manhattan_sq'] = df['dist_manhattan']**2
df['dist_haversine_sq'] = df['dist_haversine']**2

# Sıfır mesafeli taksileri temizleme (anlamsız olabilir)
df = df[df['dist_manhattan'] > 0.001]
df = df[df['dist_haversine'] > 0.001]

# ---------------------------------------------------------
# 3. MODEL HAZIRLIĞI (PREPROCESSING)
# ---------------------------------------------------------
# Model için kullanılacak sütunlar güncellendi
features = ['pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
            'passenger_count', 'dist_manhattan', 'dist_haversine', 'tariff_type',
            'year', 'hour_sin', 'hour_cos', 'month', 'is_weekend', 'dist_manhattan_sq', 'dist_haversine_sq']
target = 'fare_amount'

X = df[features]
y = df[target]

# TRAIN-TEST SPLIT (Veri Parçalama)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# SCALING (Ölçeklendirme)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. MODELLER (MODELS)
# ---------------------------------------------------------
results = {}

print("\n--- MODEL 1: KNN (Mesafe Temelli) ---")
# n_neighbors=7 olarak güncellendi
knn = KNeighborsRegressor(n_neighbors=7, weights='distance', metric='minkowski', p=1, n_jobs=-1)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)
rmse_knn = np.sqrt(mean_squared_error(y_test, y_pred_knn))
results['KNN'] = rmse_knn
print(f"KNN RMSE: {rmse_knn:.4f}")

print("\n--- MODEL 2: Random Forest (Genel Amaçlı Güçlü Model) ---")
# n_estimators=150 ve min_samples_leaf=5 olarak güncellendi
rf = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1, min_samples_leaf=5)
rf.fit(X_train, y_train) # Tree modellerde scaling şart değil, ham veri verilebilir.
y_pred_rf = rf.predict(X_test)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
results['RandomForest'] = rmse_rf
print(f"Random Forest RMSE: {rmse_rf:.4f}")

print("\n--- MODEL 3: XGBoost (Kaggle 'State of the Art' Yöntemi) ---")
# XGBoost parametreleri optimize edildi
xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=10,
                   subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                   min_child_weight=1, reg_alpha=0.005, reg_lambda=1,
                   random_state=42, n_jobs=-1)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
results['XGBoost'] = rmse_xgb
print(f"XGBoost RMSE: {rmse_xgb:.4f}")

# ---------------------------------------------------------
# 5. DEĞERLENDİRME & K-FOLD VALIDATION (PROFESSIONAL CHECK)
# ---------------------------------------------------------
print("\n--- Sonuçlar ve Cross-Validation ---")
best_model_name = min(results, key=results.get)
print(f"En iyi skoru veren model: {best_model_name} (RMSE: {results[best_model_name]:.4f})")

print(f"Seçilen en iyi model ({best_model_name}) için 5-Katlı Çapraz Doğrulama yapılıyor...")

if best_model_name == 'XGBoost':
    model_to_validate = xgb
    X_to_validate = X # Scaling gerekmez
elif best_model_name == 'RandomForest':
    model_to_validate = rf
    X_to_validate = X
else:
    model_to_validate = knn
    X_to_validate = scaler.fit_transform(X) # KNN için tüm veri kümesi scaled olmalı

# Negatif MSE döndürür, pozitife çevirip karekök alıyoruz.
cv_scores = cross_val_score(model_to_validate, X_to_validate, y, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
cv_rmse = np.sqrt(-cv_scores)

print(f"Cross-Validation RMSE Ortalaması: {cv_rmse.mean():.4f}")
print(f"Standart Sapma: {cv_rmse.std():.4f} (Modelin kararlılığını gösterir)")

'''
Veri yükleniyor...
Özellikler türetiliyor (Feature Engineering)...

--- MODEL 1: KNN (Mesafe Temelli) ---
KNN RMSE: 3.3587

--- MODEL 2: Random Forest (Genel Amaçlı Güçlü Model) ---
Random Forest RMSE: 3.1903

--- MODEL 3: XGBoost (Kaggle 'State of the Art' Yöntemi) ---
XGBoost RMSE: 2.9602

--- Sonuçlar ve Cross-Validation ---
En iyi skoru veren model: XGBoost (RMSE: 2.9602)
Seçilen en iyi model (XGBoost) için 5-Katlı Çapraz Doğrulama yapılıyor...
Cross-Validation RMSE Ortalaması: 3.0185
Standart Sapma: 0.0673 (Modelin kararlılığını gösterir)
'''