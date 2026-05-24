# ============================================================
#  FloodGuard AI — PC Training Pipeline (Hardware Update)
#  Run this on your laptop to regenerate flood_model.h
#
#  Install: pip install scikit-learn pandas micromlgen openpyxl
#  Usage  : python train_flood_model.py
# ============================================================

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from micromlgen import port

# ── 1. Load Dataset ─────────────────────────────────────────
df = pd.read_csv('flood_New_model.csv')
# Clean out any unlabeled columns
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

print(f"Dataset loaded: {df.shape[0]} rows")

def classify_risk(prob):
    # Binary classification: Safe vs Risk
    return 0 if prob < 0.50 else 1

df['RiskClass'] = df['FloodProbability'].apply(classify_risk)
df = df.dropna()

print("\nClass distribution:")
for i, name in enumerate(['Safe', 'Flood Risk']):
    count = (df['RiskClass'] == i).sum()
    print(f"  Class {i} ({name}): {count} samples ({count/len(df)*100:.1f}%)")

# ── 3. Features ──────────────────────────────────────────────
# These map directly to your 5 physical sensors:
#   MonsoonIntensity  ← LM393 Rain Sensor
#   ClimateChange     ← DHT11 Temp/Humidity
#   DamsQuality       ← BMP280 Atmospheric Pressure
#   DrainageSystems   ← Capacitive Soil Moisture
#   Watersheds        ← HC-SR04 Water Level

optimal_features = [
    'MonsoonIntensity',   
    'ClimateChange',      
    'DamsQuality',        
    'DrainageSystems',    
    'Watersheds'          
]

X = df[optimal_features].values
y = df['RiskClass'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 4. Train Logistic Regression ──────────────────────────────
clf = LogisticRegression(
    max_iter=1000,
    multi_class='multinomial',
    solver='lbfgs'
)
clf.fit(X_train, y_train)

# ── 5. Evaluate ──────────────────────────────────────────────
y_pred = clf.predict(X_test)
print(f"\nModel Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Safe', 'Risk']))

print("Model Coefficients (Weights):")
for name, imp in zip(optimal_features, clf.coef_[0]):
    print(f"  {name}: {imp:.4f}")

# ── 6. Export to C++ for ESP32 ───────────────────────────────
print("\nExporting model to flood_model.h ...")
c_code = port(clf, classmap={0: 'Safe', 1: 'Risk'})

with open('flood_model.h', 'w') as f:
    f.write(c_code)

size_kb = len(c_code) / 1024
print(f"Done! flood_model.h — {size_kb:.1f} KB")
print("Model natively supports the 5 hardware sensors!")
