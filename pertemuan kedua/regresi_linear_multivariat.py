import pandas as pd
from sklearn.linear_model import LinearRegression

# ======================
# 1. Data
# ======================
data = {
    'Luas (m2)': [50, 70, 90, 110, 130],
    'Kamar': [2, 3, 3, 4, 4],
    'Jarak (km)': [300, 420, 500, 600, 750]
}

df = pd.DataFrame(data)

# ======================
# 2. Pisahkan fitur & target
# ======================
X = df[['Luas (m2)', 'Kamar']]   # pakai 2 fitur (multivariat)
y = df['Jarak (km)']             # target

# ======================
# 3. Model & Training
# ======================
model = LinearRegression()
model.fit(X, y)

# ======================
# 4. Prediksi
# ======================
# Contoh prediksi: luas 100 m2, 3 kamar
data_baru = pd.DataFrame({
    'Luas (m2)': [100],
    'Kamar': [3]
})

prediksi = model.predict(data_baru)

print(f"Prediksi Jarak (km): {prediksi[0]:.2f}")