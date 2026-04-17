import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# ======================
# 1. Data
# ======================
X = np.array([50, 70, 90, 110, 130]).reshape(-1, 1)
y = np.array([300, 420, 500, 600, 750])

# ======================
# 2. Model & Training
# ======================
model = LinearRegression()
model.fit(X, y)

# ======================
# 3. Prediksi
# ======================
y_pred = model.predict(X)

# ======================
# 4. Hitung MSE & RMSE
# ======================
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")