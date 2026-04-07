import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

def run_ml_analysis():
    print("Loading simulated player data...")
    try:
        df = pd.read_csv("player_data.csv")
    except FileNotFoundError:
        print("Error: player_data.csv not found. Please run economy_simulator.py first.")
        return

    # 1. Define Features (X) and Target (y)
    # We want to predict if a player 'churns' based on their behavioral metrics
    features = ['fails_early', 'fails_mid', 'fails_late', 'continues_used']
    X = df[features]
    y = df['churned']

    # 2. Split into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Initialize the Machine Learning Model
    print("Training Random Forest Classifier parameters...\n")
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    model.fit(X_train, y_train)

    # 4. Make Predictions on the test set
    y_pred = model.predict(X_test)

    # 5. Evaluate the Model (Scientific Rigor)
    print("--- MODEL EVALUATION ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # 6. Feature Importance (The "Why")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n--- FEATURE IMPORTANCE ---")
    print("What actions best predict if a player will churn?")
    for f in range(X.shape[1]):
        print(f"{f + 1}. {features[indices[f]]} ({importances[indices[f]]:.4f})")

    # 7. Visualize Feature Importances
    plt.figure(figsize=(8, 5))
    plt.title("Feature Importances for Predicting Player Churn")
    plt.bar(range(X.shape[1]), importances[indices], align="center", color='salmon', edgecolor='black')
    plt.xticks(range(X.shape[1]), [features[i] for i in indices])
    plt.ylabel("Relative Importance")
    plt.tight_layout()
    plt.savefig("feature_importances.png")
    print("\nSaved feature importance plot to feature_importances.png")
    
if __name__ == "__main__":
    run_ml_analysis()
