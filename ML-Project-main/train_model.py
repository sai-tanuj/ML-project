import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

print("Generating synthetic cricket chase dataset...")

np.random.seed(42)
n_samples = 100000  # Large dataset for good generalization

# Realistic distributions for T20 chase (total 240 balls)
balls_left = np.random.randint(1, 241, n_samples)
balls_used = 240 - balls_left
wickets_dist = [0.15, 0.18, 0.16, 0.13, 0.1, 0.08, 0.06, 0.04, 0.03, 0.02, 0.05]
wickets = np.random.choice(range(11), n_samples, p=wickets_dist)

# Runs ~ Poisson based on balls_used * avg RPO 7.5, with variance
runs = np.random.poisson(balls_used / 6.0 * 7.5, n_samples)
runs = np.clip(runs, 0, balls_used / 6 * 12)  # Cap unrealistic

# Heuristic true win_prob: sigmoid on RPO achieved, wickets pressure, balls left factor
# Assume avg target normalized, prob high if good RPO, low wickets, enough balls
rpo = runs / (balls_used / 6.0 + 1e-5)
z = 1.2 * (rpo - 7.5) - 0.25 * wickets + 0.3 * (balls_left / 240) - 0.1 * (240 - balls_left)/240
true_prob = 1 / (1 + np.exp(-z))
true_prob = np.clip(true_prob, 0.01, 0.99)

# Binarize for classification
y = (np.random.random(n_samples) < true_prob).astype(int)

# Features
X = np.column_stack([wickets, runs, balls_left])
feature_names = ['wickets', 'runs', 'balls_left']

print(f"Dataset shape: {X.shape}, Positive rate: {y.mean():.2%}")

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate
train_pred = model.predict(X_train_scaled)
test_pred = model.predict(X_test_scaled)
train_prob = model.predict_proba(X_train_scaled)[:,1]
test_prob = model.predict_proba(X_test_scaled)[:,1]

print(f"Train accuracy: {accuracy_score(y_train, train_pred):.3f}")
print(f"Test accuracy: {accuracy_score(y_test, test_pred):.3f}")
print(f"Test AUC: {roc_auc_score(y_test, test_prob):.3f}")
print("Model trained successfully!")

# Save model and scaler
with open('cricket_win_predictor_model_v2.pkl', 'wb') as f:
    pickle.dump({'model': model, 'scaler': scaler, 'feature_names': feature_names}, f)
print("Saved cricket_win_predictor_model_v2.pkl")

# Sample prediction
sample = np.array([[3, 100, 120]])  # wickets=3, runs=100, balls_left=120
sample_scaled = scaler.transform(sample)
prob = model.predict_proba(sample_scaled)[0,1]
print(f"Sample pred (3w,100r,120b left): {prob*100:.1f}% win prob")

