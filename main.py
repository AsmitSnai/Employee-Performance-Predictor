import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Create directories for our files
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("--- Step 1: Generating Synthetic HR Data ---")
np.random.seed(42)
n_samples = 2000

data = {
    'Age': np.random.randint(22, 60, n_samples),
    'Experience_Years': np.random.randint(0, 30, n_samples),
    'Training_Hours': np.random.randint(10, 100, n_samples),
    'Projects_Completed': np.random.randint(1, 20, n_samples),
    'Department': np.random.choice(['IT', 'Sales', 'HR', 'Engineering', 'Marketing'], n_samples),
    'Salary': np.random.randint(40000, 150000, n_samples)
}

df = pd.DataFrame(data)

# Logic for Performance Rating (Target Variable)
# 0: Low, 1: Average, 2: High
score = (df['Experience_Years'] * 0.2) + (df['Training_Hours'] * 0.3) + (df['Projects_Completed'] * 2.0)
df['PerformanceRating'] = pd.qcut(score, q=3, labels=[0, 1, 2])

df.to_csv('data/hr_data.csv', index=False)
print("Data saved to data/hr_data.csv")

print("\n--- Step 2: Data Preprocessing ---")
le = LabelEncoder()
df['Department'] = le.fit_transform(df['Department'])
joblib.dump(le, 'models/label_encoder.pkl')

X = df.drop('PerformanceRating', axis=1)
y = df['PerformanceRating']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
# Scaler is fitted on the DataFrame directly, which memorizes the feature names
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, 'models/scaler.pkl')

print("\n--- Step 3: Model Training (GPU Accelerated) ---")
# Device set to 'cuda' for high-speed GPU training
model = xgb.XGBClassifier(
    n_estimators=100, 
    learning_rate=0.1, 
    max_depth=5,
    tree_method='hist',
    device='cuda'
)

model.fit(X_train_scaled, y_train)

print("\n--- Step 4: Evaluation ---")
y_pred = model.predict(X_test_scaled)
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print(classification_report(y_test, y_pred))

joblib.dump(model, 'models/xgboost_model.pkl')
print("Model saved to models/xgboost_model.pkl")