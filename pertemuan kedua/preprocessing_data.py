import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ======================
# 1. Generate data
# ======================
np.random.seed(42)
data = {
    'luas_tanah': np.random.randint(50, 200, 100),
    'jumlah_kamar': np.random.randint(1, 5, 100),
    'jarak_ke_pusat_kota': np.round(np.random.uniform(1, 20, 100), 1),
    'tahun_dibangun': np.random.randint(1990, 2023, 100),
    'harga': 0
}

df = pd.DataFrame(data)

# ======================
# 2. Simulasi harga
# ======================
df['harga'] = (
    5 * df['luas_tanah'] +
    50 * df['jumlah_kamar'] -
    10 * df['jarak_ke_pusat_kota'] -
    0.5 * (2023 - df['tahun_dibangun']) +
    np.random.normal(0, 50, 100)
)

# ======================
# 3. Split data
# ======================
X = df.drop('harga', axis=1)
y = df['harga']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================
# 4. Preprocessing
# ======================
numerical_features = ['luas_tanah', 'jarak_ke_pusat_kota', 'tahun_dibangun']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features)
    ],
    remainder='passthrough'  # biar kolom lain tetap ikut (jumlah_kamar)
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# ======================
# 5. Model
# ======================
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_processed, y_train)

# ======================
# 6. Prediksi
# ======================
y_pred = model.predict(X_test_processed)

# ======================
# 7. Evaluasi
# ======================
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"""
METRIK EVALUASI:
- MSE        : {mse:.2f}
- RMSE       : {rmse:.2f}
- R² Score   : {r2:.2f}
- MAE        : {mae:.2f}
""")

# ======================
# 8. Prediksi data baru
# ======================
data_baru = pd.DataFrame({
    'luas_tanah': [120, 80],
    'jumlah_kamar': [3, 2],
    'jarak_ke_pusat_kota': [5, 15],
    'tahun_dibangun': [2010, 2000]
})

data_baru_processed = preprocessor.transform(data_baru)
prediksi = model.predict(data_baru_processed)

print("\nPrediksi Harga Rumah (juta Rp):", prediksi.round(2))