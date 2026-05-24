import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from itertools import combinations
import os

print("Loading flood_New_model.csv...")
df = pd.read_csv('flood_New_model.csv')
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
df['RiskClass'] = df['FloodProbability'].apply(lambda x: 0 if x < 0.50 else 1)
df = df.dropna()

all_feats = df.drop(['FloodProbability', 'RiskClass'], axis=1).columns.tolist()
print(f"Total features: {len(all_feats)}")

best_acc = 0
best_comb = None

print("Searching combinations of 5...")
for i, comb in enumerate(combinations(all_feats, 5)):
    X = df[list(comb)]
    X_train, X_test, y_train, y_test = train_test_split(X, df['RiskClass'], test_size=0.25, random_state=42)
    clf = LogisticRegression(max_iter=100)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    
    if acc > best_acc:
        best_acc = acc
        best_comb = comb
        print(f"New best: {acc:.4f} with {comb}")

print(f"\nFinal Best Accuracy: {best_acc:.4f} with {best_comb}")
