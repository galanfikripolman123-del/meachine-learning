import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor

# ======================
# 1. Data (contoh)
# ======================
X = np.array([50, 70, 90, 110, 130]).reshape(-1, 1)
y = np.array([300, 420, 500, 600, 750])

# ======================
# 2. Split data
# ======================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ======================
# 3. (Opsional) Preprocessing
# ======================
# Karena tidak ada preprocessing khusus, kita pakai langsung
X_train_processed = X_train

# ======================
# 4. Grid Search
# ======================
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20]
}

grid_search = GridSearchCV(
    RandomForestRegressor(),
    param_grid,
    cv=2  # kecilin karena data sedikit
)

grid_search.fit(X_train_processed, y_train)

# ======================
# 5. Hasil terbaik
# ======================
print("Best Params:", grid_search.best_params_)
print("Best Score :", grid_search.best_score_)