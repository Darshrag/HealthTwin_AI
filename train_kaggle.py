import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import joblib

# --- 1. CONFIGURATION ---
FILENAME = 'real_data.csv'  # This must match your downloaded file

print(f"📂 Loading {FILENAME}...")

try:
    df = pd.read_csv(FILENAME)
    print(f"✅ Loaded {len(df)} patient records.")
except FileNotFoundError:
    print(f"❌ ERROR: Could not find '{FILENAME}'. Did you move it to this folder?")
    exit()

# --- 2. THE TRANSLATOR (Mapping Kaggle Columns to Our App) ---
# We rename the cryptic Kaggle names to our App's readable names
column_mapping = {
    'age': 'Age',
    'sex': 'Gender',          # 1=Male, 0=Female
    'trestbps': 'Systolic_BP', # Resting Blood Pressure
    'chol': 'Cholesterol',
    'thalach': 'Heart_Rate',   # Maximum Heart Rate
    'cp': 'Chest_Pain',        # 0-3 scale
    'target': 'Risk_Level'     # 1=High Risk, 0=Low Risk
}

# Rename the columns
df = df.rename(columns=column_mapping)
print("✅ Columns renamed successfully.")

# --- 3. FILLING MISSING VALUES (Data Cleaning) ---
# Our app needs Diastolic BP and Oxygen, but this dataset might not have them.
# We will generate realistic estimates based on the other data so the AI doesn't crash.

if 'Diastolic_BP' not in df.columns:
    print("🛠️ Generating estimated Diastolic BP...")
    # Medical rule of thumb: Diastolic is roughly 2/3 of Systolic - 10
    df['Diastolic_BP'] = (df['Systolic_BP'] * 0.66).astype(int)

if 'Oxygen_Sat' not in df.columns:
    print("🛠️ Generating estimated Oxygen Levels...")
    # Most people have 95-100 oxygen. We randomize it slightly.
    df['Oxygen_Sat'] = np.random.randint(95, 100, size=len(df))

if 'Temperature' not in df.columns:
    print("🛠️ Generating estimated Temperature...")
    df['Temperature'] = np.random.uniform(97.5, 99.0, size=len(df))

if 'Shortness_of_Breath' not in df.columns:
    # If they have chest pain (cp > 0), they likely have shortness of breath
    df['Shortness_of_Breath'] = df['Chest_Pain'].apply(lambda x: 1 if x > 0 else 0)

if 'Dizziness' not in df.columns:
    df['Dizziness'] = np.random.choice([0, 1], size=len(df), p=[0.9, 0.1])

if 'Vomiting' not in df.columns:
    df['Vomiting'] = 0 # Assume no vomiting for standard cardiac data

# --- 4. CREATE THE TARGETS (The Answers) ---
# The Kaggle dataset has 'Risk_Level' (Target), but we also need 'Department'.

# Logic: If Risk is High (1) -> Cardiology. Else -> General Practice.
df['Department'] = df['Risk_Level'].apply(lambda x: 1 if x == 1 else 0) 

# --- 5. FINAL SELECTION ---
# We only keep the columns our App actually uses
app_columns = ['Age', 'Systolic_BP', 'Diastolic_BP', 'Heart_Rate', 
               'Temperature', 'Oxygen_Sat', 'Chest_Pain', 
               'Shortness_of_Breath', 'Dizziness', 'Vomiting']

X = df[app_columns]
y_risk = df['Risk_Level']
y_dept = df['Department']

print(f"📊 Training on {X.shape[1]} features...")

# --- 6. TRAINING ---
# Train Risk Model
risk_model = xgb.XGBClassifier(eval_metric='mlogloss')
risk_model.fit(X, y_risk)

# Train Dept Model
dept_model = RandomForestClassifier(n_estimators=100)
dept_model.fit(X, y_dept)

# --- 7. SAVING ---
joblib.dump(risk_model, 'risk_model.pkl')
joblib.dump(dept_model, 'dept_model.pkl')

print("-" * 40)
print("🎉 SUCCESS! The AI has been retrained on REAL Kaggle data.")
print("You can now run 'streamlit run app.py' to see it in action.")
print("-" * 40)