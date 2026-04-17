from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ======================
# 1. Data
# ======================
emails = [
    "Diskon besar-besaran!",
    "Meeting besok jam 10",
    "Menang undian Rp 1 juta"
]
labels = [1, 0, 1]

# ======================
# 2. Ekstraksi fitur
# ======================
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# ======================
# 3. Split data
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.2, random_state=42
)

# ======================
# 4. Training model
# ======================
model = MultinomialNB()
model.fit(X_train, y_train)

# ======================
# 5. Prediksi & evaluasi
# ======================
y_pred = model.predict(X_test)

print("Akurasi:", accuracy_score(y_test, y_pred))