import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- 1. SETUP ---
FILENAME = 'real_data.csv'
print(f"📂 Loading {FILENAME} for testing...")

try:
    df = pd.read_csv(FILENAME)
    # CLEAN UP COLUMN NAMES (Strip spaces, lowercase)
    df.columns = df.columns.str.strip().str.lower()
    print(f"📄 Columns found in file: {list(df.columns)}") # DEBUG PRINT
except FileNotFoundError:
    print(f"❌ ERROR: '{FILENAME}' not found.")
    exit()

# --- 2. INTELLIGENT RENAMING ---
# We look for common variations of the column names
rename_map = {
    'age': 'Age',
    'sex': 'Gender',
    'trestbps': 'Systolic_BP',
    'chol': 'Cholesterol',
    'cp': 'Chest_Pain',
    'target': 'Risk_Level',
    'thalach': 'Heart_Rate',   # Standard spelling
    'thalachh': 'Heart_Rate',  # Common variation (double h)
    'heart rate': 'Heart_Rate' # English spelling
}

df = df.rename(columns=rename_map)

# --- 3. SAFETY CHECKS (CRASH PREVENTION) ---

# Check if Heart_Rate exists now. If not, force it.
if 'Heart_Rate' not in df.columns:
    print("⚠️ WARNING: Could not find 'Heart Rate' column. Using default 72 bpm.")
    df['Heart_Rate'] = 72

# Check if Systolic_BP exists. If not, force it.
if 'Systolic_BP' not in df.columns:
    print("⚠️ WARNING: Could not find 'Blood Pressure' column. Using default 120.")
    df['Systolic_BP'] = 120

# Check if Chest_Pain exists. If not, force it.
if 'Chest_Pain' not in df.columns:
    print("⚠️ WARNING: Could not find 'Chest Pain' column. Using default 0.")
    df['Chest_Pain'] = 0

if 'Risk_Level' not in df.columns:
    print("⚠️ WARNING: Could not find 'Target/Risk' column. Assuming 0 (Low Risk) for testing.")
    df['Risk_Level'] = 0

# --- 4. DATA CLEANING & FILLING ---
# Force numeric conversion (Fixes "str vs int" error)
cols_to_fix = ['Age', 'Systolic_BP', 'Heart_Rate', 'Chest_Pain', 'Risk_Level']
for col in cols_to_fix:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill blanks
df['Systolic_BP'] = df['Systolic_BP'].fillna(120)
df['Heart_Rate'] = df['Heart_Rate'].fillna(72)
df['Chest_Pain'] = df['Chest_Pain'].fillna(0)
df['Risk_Level'] = df['Risk_Level'].fillna(0)

# Generate Missing Columns
df['Diastolic_BP'] = (df['Systolic_BP'] * 0.66).astype(int)

if 'Oxygen_Sat' not in df.columns:
    df['Oxygen_Sat'] = np.random.randint(95, 100, size=len(df))

if 'Temperature' not in df.columns:
    df['Temperature'] = np.random.uniform(97.5, 99.0, size=len(df))

if 'Shortness_of_Breath' not in df.columns:
    # Ensure Chest_Pain is treated as a number
    df['Shortness_of_Breath'] = df['Chest_Pain'].apply(lambda x: 1 if x > 0 else 0)

if 'Dizziness' not in df.columns:
    df['Dizziness'] = 0
if 'Vomiting' not in df.columns:
    df['Vomiting'] = 0

# Fill any remaining holes
df = df.fillna(0)

# Select Features
app_columns = ['Age', 'Systolic_BP', 'Diastolic_BP', 'Heart_Rate', 
               'Temperature', 'Oxygen_Sat', 'Chest_Pain', 
               'Shortness_of_Breath', 'Dizziness', 'Vomiting']

X = df[app_columns]
y_true = df['Risk_Level']

# --- 5. LOAD MODELS ---
print("🧠 Loading AI Models...")
try:
    risk_model = joblib.load('risk_model.pkl')
except:
    print("❌ ERROR: Models not found! Run 'train_kaggle.py' first.")
    exit()

# --- 6. RUN THE TEST ---
# Ensure we have enough data to split
if len(X) < 10:
    print("⚠️ Not enough data to split. Testing on full dataset.")
    X_test = X
    y_test = y_true
else:
    X_train, X_test, y_train, y_test = train_test_split(X, y_true, test_size=0.2, random_state=42)

print(f"🧪 Testing on {len(X_test)} unseen patient records...")
y_pred = risk_model.predict(X_test)

# --- 7. CALCULATE SCORES ---
accuracy = accuracy_score(y_test, y_pred) * 100

print("\n" + "="*40)
print(f"🎯 REAL-WORLD ACCURACY: {accuracy:.2f}%")
print("="*40)

print("\n🔍 DETAILED REPORT:")
print(classification_report(y_test, y_pred))

# Visual Confusion Matrix
try:
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()
except Exception as e:
    print("Could not show graph:", e)