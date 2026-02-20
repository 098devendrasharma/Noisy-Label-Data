import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
import joblib  # <-- for saving models

# Step 1: Load dataset
df = pd.read_csv("data/train.csv")
X = df.drop("label", axis=1)
y = df["label"]

# Step 2: Detect potential noisy labels using RandomForest
rf_detect = RandomForestClassifier(n_estimators=200, random_state=42)
rf_detect.fit(X, y)

probs = rf_detect.predict_proba(X)
preds = rf_detect.predict(X)

threshold = 0.9
noisy_indices = []

for i in range(len(y)):
    if (preds[i] != y[i]) and (probs[i][preds[i]] > threshold):
        noisy_indices.append(i)

print(f"Detected {len(noisy_indices)} potential noisy labels.")

# Step 3: Remove noisy samples
X_clean = X.drop(index=noisy_indices)
y_clean = y.drop(index=noisy_indices)
print("Label counts after cleaning:")
print(y_clean.value_counts())

# Step 4: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_clean, y_clean, test_size=0.2, random_state=42, stratify=y_clean
)

# Step 5: Define models and hyperparameters for GridSearchCV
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

# Step 6: Grid Search with Cross-Validation and save models
best_models = {}
for name, mp in models.items():
    print(f"\nRunning GridSearchCV for {name}...")
    grid = GridSearchCV(mp["model"], mp["params"], cv=5, scoring="accuracy", n_jobs=-1)
    grid.fit(X_train, y_train)
    best_models[name] = grid.best_estimator_
    print(f"Best params for {name}: {grid.best_params_}")
    
    # Evaluate
    y_pred = grid.predict(X_test)
    print(f"Accuracy on test set: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred))
    
    # Save model
    model_filename = f"models/{name}_best_model.pkl"
    joblib.dump(grid.best_estimator_, model_filename)
    print(f"{name} model saved to {model_filename}")
