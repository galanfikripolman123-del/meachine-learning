from sklearn.linear_model import LinearRegression
import numpy as np

# ======================
# 1. Data
# ======================
x = np.array([[50], [70], [90]])  # Fitur
y = np.array([300, 420, 500])     # Label

# ======================
# 2. Model & Training
# ======================
model = LinearRegression()
model.fit(x, y)

# ======================
# 3. Prediksi
# ======================
prediksi = model.predict(np.array([[80]]))

print(f"Prediksi harga: Rp {prediksi[0]:.0f} juta")