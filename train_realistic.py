import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import joblib

# 1. Generate Perfect Data
np.random.seed(42)
n_samples = 2000 # More data for better stability

data = {
    'Age': np.random.randint(10, 90, n_samples),
    'Systolic_BP': np.random.randint(90, 200, n_samples),
    'Diastolic_BP': np.random.randint(60, 120, n_samples),
    'Heart_Rate': np.random.randint(50, 130, n_samples),
    'Temperature': np.random.uniform(97.0, 104.0, n_samples),
    'Oxygen_Sat': np.random.randint(85, 100, n_samples),
    'Chest_Pain': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    'Shortness_of_Breath': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
    'Dizziness': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    'Vomiting': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
}

df = pd.DataFrame(data)

# 2. Assign Perfect Labels
def assign_risk(row):
    if (row['Chest_Pain'] == 1 and row['Age'] > 40) or (row['Systolic_BP'] > 180) or \
       (row['Oxygen_Sat'] < 90) or (row['Temperature'] > 103): return 2
    elif (row['Systolic_BP'] > 140) or (row['Temperature'] > 100.5): return 1
    else: return 0

def assign_dept(row):
    if row['Chest_Pain'] == 1 or row['Heart_Rate'] > 120: return 1
    elif row['Dizziness'] == 1 or row['Vomiting'] == 1: return 2
    elif row['Oxygen_Sat'] < 90: return 3
    else: return 0

df['Risk_Label'] = df.apply(assign_risk, axis=1)
df['Dept_Label'] = df.apply(assign_dept, axis=1)

# 3. *** INJECT NOISE (The "Realism" Step) ***
# We randomly flip 15% of the labels to simulate misdiagnosis or complex cases
mask = np.random.rand(len(df)) < 0.15 # 15% of data
df.loc[mask, 'Risk_Label'] = np.random.choice([0, 1, 2], size=mask.sum())

mask_dept = np.random.rand(len(df)) < 0.15
df.loc[mask_dept, 'Dept_Label'] = np.random.choice([0, 1, 2, 3], size=mask_dept.sum())

# 4. Train Models on this "Messy" Data
X = df.drop(['Risk_Label', 'Dept_Label'], axis=1)
y_risk = df['Risk_Label']
y_dept = df['Dept_Label']

# Split data (80% train, 20% test) to verify accuracy later
X_train, X_test, y_train, y_test = train_test_split(X, y_risk, test_size=0.2, random_state=42)

print("Training Realistic Models...")
risk_model = xgb.XGBClassifier(eval_metric='mlogloss')
risk_model.fit(X_train, y_train)

dept_model = RandomForestClassifier(n_estimators=100)
dept_model.fit(X, y_dept) # Train dept on full data for app use

# Check the new accuracy
acc = risk_model.score(X_test, y_test)
print(f"✅ NEW REALISTIC ACCURACY: {acc*100:.2f}%")

# 5. Save
joblib.dump(risk_model, 'risk_model.pkl')
joblib.dump(dept_model, 'dept_model.pkl')
print("Models Updated.")