import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Data contoh: luas tanah (X) vs hrga rumah (Y)
X = np.array([50, 70, 90, 110, 130]).reshape(-1, 1) # Fitur (dalam m2)
Y = np.array([300, 420, 500, 600, 750])             # Target (dalam juta Rp)

# Latih model regresi liear
model = LinearRegression()
model.fit(X, Y)

# Prediksi harga untuk luas 100 m2
prediksi = model.predict(np.array([[100]]))
print(f"prediksi harga untuk 100 m2: Rp {prediksi[0]:.0f} juta")

# Visualisasi
plt.scatter(X, Y, color='blue', label='data Asli')
plt.plot(X, model.predict(X), color='red', label='Garis Regresi')
plt.xlabel('Luas Tanah (m2)')
plt.ylabel('Harga Rumah (juta Rp)')
plt.legend()
plt.show()