import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

# ======================
# 1. Data awal (contoh)
# ======================
data = pd.DataFrame({
    'luas_tanah': [50, 70, 90, 110, 130],
    'jumlah_kamar': [2, 3, 3, 4, 4],
    'jarak_ke_pusat_kota': [10, 8, 6, 5, 4],
    'tahun_dibangun': [2000, 2005, 2010, 2015, 2020],
    'harga': [300, 420, 500, 600, 750]
})

# ======================
# 2. Pisah fitur & target
# ======================
X = data.drop('harga', axis=1)
y = data['harga']

# ======================
# 3. Split data
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================
# 4. Preprocessing
# ======================
numerical_features = ['luas_tanah', 'jumlah_kamar', 'jarak_ke_pusat_kota', 'tahun_dibangun']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features)
    ]
)

# Fit preprocessing ke data training
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# ======================
# 5. Model
# ======================
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_processed, y_train)

# ======================
# 6. Data baru
# ======================
data_baru = pd.DataFrame({
    'luas_tanah': [120, 80],
    'jumlah_kamar': [3, 2],
    'jarak_ke_pusat_kota': [5, 15],
    'tahun_dibangun': [2010, 2000]
})

# ======================
# 7. Preprocess + prediksi
# ======================
data_baru_processed = preprocessor.transform(data_baru)
prediksi_harga = model.predict(data_baru_processed)

print("Prediksi Harga Rumah (juta Rp):", prediksi_harga.round(2))