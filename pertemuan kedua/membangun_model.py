import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# ======================
# 1. Data
# ======================
X = np.array([50, 70, 90, 110, 130]).reshape(-1, 1)
y = np.array([300, 420, 500, 600, 750])

# ======================
# 2. Split data
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================
# 3. Preprocessing (opsional)
# ======================
X_train_processed = X_train

# ======================
# 4. Model Random Forest
# ======================
model = RandomForestRegressor(n_estimators=100, random_state=42)

# ======================
# 5. Training
# ======================
model.fit(X_train_processed, y_train)

print("Model berhasil di-train!")