import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import pandas as pd

# Import preprocessing function
from preprocessing import load_data

# Step 1: Load and scale data using preprocessing.py
X_train, X_test, y_train, y_test = load_data("data/train.csv")

# Step 2: Detect potential noisy labels using RandomForest on full data (unscaled)
df = pd.read_csv("data/train.csv")
X_full = df.drop("label", axis=1)
y_full = df["label"]

rf_detect = RandomForestClassifier(n_estimators=200, random_state=42)
rf_detect.fit(X_full, y_full)

probs = rf_detect.predict_proba(X_full)
preds = rf_detect.predict(X_full)

threshold = 0.9
noisy_indices = [i for i in range(len(y_full)) if (preds[i] != y_full[i]) and (probs[i][preds[i]] > threshold)]
print(f"Detected {len(noisy_indices)} potential noisy labels.")

# Step 3: Remove noisy samples
X_clean = X_full.drop(index=noisy_indices)
y_clean = y_full.drop(index=noisy_indices)
print("Label counts after cleaning:")
print(y_clean.value_counts())

# Step 4: Re-scale and split cleaned data
scaler = StandardScaler()
X_clean_scaled = scaler.fit_transform(X_clean)

X_train, X_test, y_train, y_test = train_test_split(
    X_clean_scaled, y_clean, test_size=0.2, random_state=42, stratify=y_clean
)

# Step 5: Define models and hyperparameters
models = {
    "RandomForest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 5]
        }
    },
    "SVM": {
        "model": SVC(probability=True, random_state=42),
        "params": {
            "C": [0.1, 1, 10],
            "kernel": ["linear", "rbf"],
            "gamma": ["scale", "auto"]
        }
    },
    "LogisticRegression": {
        "model": LogisticRegression(max_iter=1000, random_state=42),
        "params": {
            "C": [0.1, 1, 10],
            "solver": ["lbfgs", "liblinear"]
        }
    }
}

# Step 6: GridSearchCV and select **only the best model**
best_model = None
best_accuracy = 0
best_model_name = ""

for name, mp in models.items():
    print(f"\nRunning GridSearchCV for {name}...")
    grid = GridSearchCV(mp["model"], mp["params"], cv=5, scoring="accuracy", n_jobs=-1)
    grid.fit(X_train, y_train)
    
    y_pred = grid.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"Accuracy on test set: {acc:.4f}")
    print(f"Best params for {name}: {grid.best_params_}")
    print(classification_report(y_test, y_pred))
    
    # Update best model if accuracy improves
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = grid.best_estimator_
        best_model_name = name

# Step 7: Save only the best model
model_filename = f"models/best_model.pkl"
joblib.dump(best_model, model_filename)
print(f"\nOverall best model: {best_model_name} with test accuracy: {best_accuracy:.4f}")
print(f"Best model saved to {model_filename}")
