import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# ======================
# 1. Data
# ======================
data = {
    'luas_tanah': [50, 70, 90, 110, 130],
    'jumlah_kamar': [2, 3, 3, 4, 4],
    'jarak_ke_pusat_kota': [10, 8, 6, 5, 4],
    'tahun_dibangun': [2000, 2005, 2010, 2015, 2020],
    'harga': [300, 420, 500, 600, 750]
}

df = pd.DataFrame(data)

# ======================
# 2. Pisahkan fitur & target
# ======================
X = df.drop('harga', axis=1)
y = df['harga']

# ======================
# 3. Model & Training
# ======================
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# ======================
# 4. Feature Importance
# ======================
importance = model.feature_importances_
features = X.columns

# ======================
# 5. Visualisasi
# ======================
plt.barh(features, importance)
plt.xlabel('Importance Score')
plt.title('Kontribusi Fitur terhadap Prediksi Harga')
plt.show()