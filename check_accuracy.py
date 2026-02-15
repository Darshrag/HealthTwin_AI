import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# 1. Load the same data generation logic used in training
# (We regenerate the data to test the model on "fresh" patients)
import numpy as np
np.random.seed(100) # Different seed = New Patients
n = 500

data = {
    'Age': np.random.randint(10, 90, n),
    'Systolic_BP': np.random.randint(90, 200, n),
    'Diastolic_BP': np.random.randint(60, 120, n),
    'Heart_Rate': np.random.randint(50, 130, n),
    'Temperature': np.random.uniform(97.0, 104.0, n),
    'Oxygen_Sat': np.random.randint(85, 100, n),
    'Chest_Pain': np.random.choice([0, 1], n, p=[0.8, 0.2]),
    'Shortness_of_Breath': np.random.choice([0, 1], n, p=[0.7, 0.3]),
    'Dizziness': np.random.choice([0, 1], n, p=[0.8, 0.2]),
    'Vomiting': np.random.choice([0, 1], n, p=[0.9, 0.1]),
}
df = pd.DataFrame(data)

# Re-apply the ground truth logic (The "Teacher")
def assign_risk(row):
    if (row['Chest_Pain'] == 1 and row['Age'] > 40) or (row['Systolic_BP'] > 180) or \
       (row['Oxygen_Sat'] < 90) or (row['Temperature'] > 103): return 2
    elif (row['Systolic_BP'] > 140) or (row['Temperature'] > 100.5) or (row['Shortness_of_Breath'] == 1): return 1
    else: return 0

def assign_dept(row):
    if row['Chest_Pain'] == 1 or row['Heart_Rate'] > 120: return 1
    elif row['Dizziness'] == 1 or row['Vomiting'] == 1: return 2
    elif row['Oxygen_Sat'] < 90 or row['Temperature'] > 102: return 3
    else: return 0

df['Risk_Label'] = df.apply(assign_risk, axis=1)
df['Dept_Label'] = df.apply(assign_dept, axis=1)

# 2. Load Your Trained Models
risk_model = joblib.load('risk_model.pkl')
dept_model = joblib.load('dept_model.pkl')

# 3. Test Inputs
X_test = df.drop(['Risk_Label', 'Dept_Label'], axis=1)
y_risk_true = df['Risk_Label']
y_dept_true = df['Dept_Label']

# 4. Get Predictions
risk_preds = risk_model.predict(X_test)
dept_preds = dept_model.predict(X_test)

# 5. Calculate Accuracy
risk_acc = accuracy_score(y_risk_true, risk_preds) * 100
dept_acc = accuracy_score(y_dept_true, dept_preds) * 100

print("-" * 30)
print(f"✅ RISK MODEL ACCURACY: {risk_acc:.2f}%")
print(f"✅ DEPT MODEL ACCURACY: {dept_acc:.2f}%")
print("-" * 30)
print("\nDetailed Risk Report:\n", classification_report(y_risk_true, risk_preds))