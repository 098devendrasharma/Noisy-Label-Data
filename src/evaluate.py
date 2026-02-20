import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier

# Step 1: Load full data
df = pd.read_csv("data/train.csv")
X_full = df.drop("label", axis=1)
y_full = df["label"]

# Step 2: Detect and remove noisy labels (same as training)
rf_detect = RandomForestClassifier(n_estimators=200, random_state=42)
rf_detect.fit(X_full, y_full)

probs = rf_detect.predict_proba(X_full)
preds = rf_detect.predict(X_full)

threshold = 0.9
noisy_indices = [i for i in range(len(y_full)) if (preds[i] != y_full[i]) and (probs[i][preds[i]] > threshold)]

X_clean = X_full.drop(index=noisy_indices)
y_clean = y_full.drop(index=noisy_indices)

# Step 3: Scale the cleaned data
scaler = StandardScaler()
X_clean_scaled = scaler.fit_transform(X_clean)

# Step 4: Split into train/test (same as training)
X_train, X_test, y_train, y_test = train_test_split(
    X_clean_scaled, y_clean, test_size=0.2, random_state=42, stratify=y_clean
)

# Step 5: Load the saved best model
model = joblib.load("models/best_model.pkl")

# Step 6: Predict and evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"Accuracy: {acc:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))
