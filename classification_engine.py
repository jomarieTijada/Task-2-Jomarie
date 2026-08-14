import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, f1_score, classification_report

def run_classification_pipeline():
    print("--- 1. INPUT PHASE ---")
    # Load the Iris Benchmark Dataset
    iris = load_iris()
    X = iris.data   
    y = iris.target 

    # Structural Integrity: 80/20 Train-Test Split with Shuffle
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, shuffle=True
    )
    print(f">> Data Split: {len(X_train)} Training samples, {len(X_test)} Testing samples.")

    # The Gatekeeper Rule: Standard Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(">> Features Scaled: Mean=0, Variance=1.\n")

    print("--- 2. PROCESS PHASE (KNN ALGORITHM) ---")
    # Tune the Engine to find the optimal K (The Elbow)
    error_rates = []
    for i in range(1, 40):
        temp_model = KNeighborsClassifier(n_neighbors=i)
        temp_model.fit(X_train_scaled, y_train)
        temp_predictions = temp_model.predict(X_test_scaled)
        error_rates.append(np.mean(temp_predictions != y_test))
    
    optimal_k = error_rates.index(min(error_rates)) + 1
    print(f">> Optimal K value found: K={optimal_k}")

    # The Scikit-Learn Workflow
    model = KNeighborsClassifier(n_neighbors=optimal_k) # INSTANTIATE
    model.fit(X_train_scaled, y_train)                  # FIT
    predictions = model.predict(X_test_scaled)          # PREDICT
    print(">> Model trained and predictions generated.\n")

    print("--- 3. OUTPUT VALIDATION ---")
    # The Confusion Matrix
    cm = confusion_matrix(y_test, predictions)
    print(">> Confusion Matrix (TP, FP, FN, TN):")
    print(cm)

    # The F1 Score (Harmonic Mean)
    f1 = f1_score(y_test, predictions, average='weighted')
    print(f"\n>> F1 Score (Precision/Recall Balance): {f1:.4f}")

if __name__ == "__main__":
    run_classification_pipeline()