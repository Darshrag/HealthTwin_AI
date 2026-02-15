import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import joblib

# 1. Generate Synthetic Data
# We create 1000 fictitious patients to train the system
np.random.seed(42)
n_samples = 1000

data = {
    'Age': np.random.randint(10, 90, n_samples),
    'Systolic_BP': np.random.randint(90, 200, n_samples),
    'Diastolic_BP': np.random.randint(60, 120, n_samples),
    'Heart_Rate': np.random.randint(50, 130, n_samples),
    'Temperature': np.random.uniform(97.0, 104.0, n_samples),
    'Oxygen_Sat': np.random.randint(85, 100, n_samples),
    # Symptoms (0 = No, 1 = Yes)
    'Chest_Pain': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    'Shortness_of_Breath': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
    'Dizziness': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    'Vomiting': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
}

df = pd.DataFrame(data)

# 2. Define Logic for "Ground Truth" (Labeling the data)
# We need to tell the AI what the "correct" answers are so it can learn patterns.

def assign_risk(row):
    # High Risk Rules
    if (row['Chest_Pain'] == 1 and row['Age'] > 40) or \
       (row['Systolic_BP'] > 180) or \
       (row['Oxygen_Sat'] < 90) or \
       (row['Temperature'] > 103):
        return 2  # High Risk
    # Medium Risk Rules
    elif (row['Systolic_BP'] > 140) or \
         (row['Temperature'] > 100.5) or \
         (row['Shortness_of_Breath'] == 1):
        return 1  # Medium Risk
    # Low Risk
    else:
        return 0  # Low Risk

def assign_dept(row):
    if row['Chest_Pain'] == 1 or row['Heart_Rate'] > 120:
        return 1 # Cardiology
    elif row['Dizziness'] == 1 or row['Vomiting'] == 1:
        return 2 # Neurology
    elif row['Oxygen_Sat'] < 90 or row['Temperature'] > 102:
        return 3 # Emergency
    else:
        return 0 # General Medicine

# Apply the logic to create targets
df['Risk_Label'] = df.apply(assign_risk, axis=1)
df['Dept_Label'] = df.apply(assign_dept, axis=1)

# 3. Prepare Data for Training
X = df.drop(['Risk_Label', 'Dept_Label'], axis=1)
y_risk = df['Risk_Label']
y_dept = df['Dept_Label']

# 4. Train the Models
print("Training Risk Model (XGBoost)...")
risk_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
risk_model.fit(X, y_risk)

print("Training Department Model (Random Forest)...")
dept_model = RandomForestClassifier(n_estimators=100)
dept_model.fit(X, y_dept)

# 5. Save the Models
joblib.dump(risk_model, 'risk_model.pkl')
joblib.dump(dept_model, 'dept_model.pkl')
joblib.dump(list(X.columns), 'model_columns.pkl') # Save column names to ensure input order matches

print("SUCCESS: Models trained and saved as .pkl files!")