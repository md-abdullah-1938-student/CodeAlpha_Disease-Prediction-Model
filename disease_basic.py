from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Step 1: load the data (UCI Breast Cancer Wisconsin, built into scikit-learn)
data = load_breast_cancer(as_frame=True)
X = data.data
y = 1 - data.target          # flip it so 1 = cancer (malignant), 0 = benign
print(X.head())
print(y.value_counts())

# Step 2: 80% to learn from, 20% to test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Step 3: put all numbers on a similar scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 4: train and check four models
models = [
    SVC(),
    LogisticRegression(),
    RandomForestClassifier(random_state=42),
    XGBClassifier(random_state=42),
]

for model in models:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("\n", type(model).__name__)
    print("Accuracy: ", round(accuracy_score(y_test, pred), 3))
    print("Precision:", round(precision_score(y_test, pred), 3))
    print("Recall:   ", round(recall_score(y_test, pred), 3))
    print("F1:       ", round(f1_score(y_test, pred), 3))
