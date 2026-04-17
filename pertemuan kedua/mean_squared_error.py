import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# ======================
# 1. Data
# ======================
X = np.array([50, 70, 90, 110, 130]).reshape(-1, 1)
Y = np.array([300, 420, 500, 600, 750])

# ======================
# 2. Model & Training
# ======================
model = LinearRegression()
model.fit(X, Y)

# ======================
# 3. Prediksi
# ======================
Y_pred = model.predict(X)

# ======================
# 4. Evaluasi (MSE)
# ======================
mse = mean_squared_error(Y, Y_pred)

print(f"MSE: {mse:.2f}")