import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# 1. VERI YUKLEME VE ON ISLEME
# ---------------------------------------------------------
print("1. VERI HAZIRLIGI BASLATILIYOR...")
print("-" * 50)
start_global = time.time()

# Veri setini yukleme
df = pd.read_csv('trainlow.csv', parse_dates=['pickup_datetime'])
initial_len = len(df)

# Temel filtreler
df = df[(df['fare_amount'] >= 2.5) & (df['fare_amount'] <= 300)]
df = df[(df['passenger_count'] > 0) & (df['passenger_count'] <= 6)]
# Cografi Sinirlar (NYC)
df = df[(df['pickup_longitude'] > -75) & (df['pickup_longitude'] < -72)]
df = df[(df['pickup_latitude'] > 40) & (df['pickup_latitude'] < 42)]
df = df[(df['dropoff_longitude'] > -75) & (df['dropoff_longitude'] < -72)]
df = df[(df['dropoff_latitude'] > 40) & (df['dropoff_latitude'] < 42)]

# IQR Outlier Analizi
Q1 = df['fare_amount'].quantile(0.25)
Q3 = df['fare_amount'].quantile(0.75)
IQR = Q3 - Q1
df = df[(df['fare_amount'] >= Q1 - 1.5*IQR) & (df['fare_amount'] <= Q3 + 3*IQR)]

# --- ALTERNATIF YAKLASIM: EKSIK VERI DOLDURMA (IMPUTATION) ---
# Eger veri setimiz kucuk olsaydi, veri kaybetmemek icin silmek yerine 
# eksikleri 'Medyan' (Ortanca) ile doldurabilirdik.
# Medyan, ortalamaya gore aykiri degerlerden (Outliers) daha az etkilenir.

# df.fillna(df.median(numeric_only=True), inplace=True)

df.dropna(inplace=True)
clean_len = len(df)
print(f"-> Veri Temizlendi: {initial_len} satirdan {clean_len} satira dustu.")
print(f"-> Veri Koruma Orani: %{clean_len/initial_len*100:.1f}")

# ---------------------------------------------------------
# 2. FEATURE ENGINEERING
# ---------------------------------------------------------
print("\n2. OZELLIK MUHENDISLIGI TAMAMLANIYOR...")
print("-" * 50)

df['hour'] = df['pickup_datetime'].dt.hour
df['year'] = df['pickup_datetime'].dt.year
df['weekday'] = df['pickup_datetime'].dt.weekday

# Koordinat Farklari
df['abs_lat_diff'] = (df['dropoff_latitude'] - df['pickup_latitude']).abs()
df['abs_lon_diff'] = (df['dropoff_longitude'] - df['pickup_longitude']).abs()

# Rush Hour
conditions_traffic = [
    (df['hour'].between(7, 10) & (df['weekday'] < 5)), 
    (df['hour'].between(16, 19) & (df['weekday'] < 5)) 
]
df['is_rush_hour'] = np.select(conditions_traffic, [1, 1], default=0)

# Mesafe Hesaplari
def haversine_np(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    a = np.sin((lat2-lat1)/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2-lon1)/2.0)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

df['dist_haversine'] = haversine_np(df['pickup_longitude'], df['pickup_latitude'],
                                    df['dropoff_longitude'], df['dropoff_latitude'])
df['dist_manhattan'] = df['abs_lat_diff'] + df['abs_lon_diff']

print("-> Yeni ozellikler eklendi (Mesafeler, Trafik Saati vs.)")

# ---------------------------------------------------------
# 3. SPLIT VE SCALING
# ---------------------------------------------------------
# Kullanacağımız özellikler listesini burada sıfırdan tanımlıyoruz
raw_features = [
    'pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
    'passenger_count', 'dist_manhattan', 'dist_haversine', 
    'abs_lat_diff', 'abs_lon_diff', 'is_rush_hour', 'year', 'hour'
]

# KORUMA: Eğer listede kazara aynı isimden birden fazla varsa temizle
features = list(dict.fromkeys(raw_features))

target = 'fare_amount'

X = df[features]
y = df[target]

print(f"Kullanılan Özellik Sayısı: {len(features)}")
# Çıktı örneği: ['pickup_longitude', ..., 'hour'] (Hepsi benzersiz)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. MODELLER VE ANLIK SKORLAR (CANLI YAYIN)
# ---------------------------------------------------------
print("\n3. MODELLER EGITILIYOR (ANLIK SONUCLAR)...")
print("-" * 50)
results = {}

# --- M1: KNN ---
print(">> Model 1: KNN Egitiliyor (k=15)...")
t0 = time.time()
knn = KNeighborsRegressor(n_neighbors=15, weights='distance', p=1, n_jobs=-1)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)
knn_rmse = np.sqrt(mean_squared_error(y_test, y_pred_knn))
results['KNN'] = knn_rmse
t1 = time.time()
print(f"   [TAMAMLANDI] KNN RMSE: {knn_rmse:.4f}  | Sure: {t1-t0:.2f} sn")

# --- M2: Random Forest ---
print("\n>> Model 2: Random Forest Egitiliyor (Derinlik=15)...")
t0 = time.time()
rf = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
rf_rmse = np.sqrt(mean_squared_error(y_test, y_pred_rf))
results['RF'] = rf_rmse
t1 = time.time()
print(f"   [TAMAMLANDI] RF RMSE : {rf_rmse:.4f}  | Sure: {t1-t0:.2f} sn")

# --- M3: XGBoost ---
print("\n>> Model 3: XGBoost Egitiliyor (Tuned)...")
t0 = time.time()
xgb = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=8, 
                   subsample=0.8, n_jobs=-1, random_state=42)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)
xgb_rmse = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
results['XGB'] = xgb_rmse
t1 = time.time()
print(f"   [TAMAMLANDI] XGB RMSE: {xgb_rmse:.4f}  | Sure: {t1-t0:.2f} sn")


# En iyi modeli belirleme
best_model_name = min(results, key=results.get)
best_model = xgb if best_model_name == 'XGB' else (rf if best_model_name == 'RF' else knn)
y_pred_best = y_pred_xgb if best_model_name == 'XGB' else (y_pred_rf if best_model_name == 'RF' else y_pred_knn)

# ---------------------------------------------------------
# 5. FINAL RAPORU VE VALIDASYON
# ---------------------------------------------------------
print("\n" + "="*50)
print("PERFORMANS ANALIZI VE SONUC")
print("="*50)

# Metrikler
rmse = np.sqrt(mean_squared_error(y_test, y_pred_best))
mae = mean_absolute_error(y_test, y_pred_best)
r2 = r2_score(y_test, y_pred_best)

print(f"Secilen En Iyi Model: {best_model_name}")
print(f"RMSE (Ortalama Hata): {rmse:.4f}")
print(f"MAE (Mutlak Hata):    {mae:.4f} $")
print(f"R2 (Basari Orani):    %{r2*100:.2f}")

print("\n--- OZELLIK ONEM DUZEYLERI (Feature Importance) ---")
if best_model_name in ['XGB', 'RF']:
    # Modelden gelen önem değerlerini al
    importances = best_model.feature_importances_
    
    # Özellik isimleriyle eşleştir (Sıralamanın bozulmadığından eminiz)
    feature_imp = pd.DataFrame({
        'Feature': features,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    # İlk 5 önemli özelliği tablo olarak bas
    print(feature_imp.head(5).to_string(index=False))
else:
    print("KNN algoritmasinda Feature Importance hesaplanamaz.")

print("\n--- CROSS VALIDATION (5-Fold Kontrol) ---")
print("Modelin tutarliligi test ediliyor (Biraz zaman alabilir)...")
cv_scores = cross_val_score(best_model, X, y, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
cv_rmse = np.sqrt(-cv_scores).mean()
print(f"5-Fold CV Ortalama RMSE: {cv_rmse:.4f}")


print("\nPROJE BASARIYLA TAMAMLANDI.")