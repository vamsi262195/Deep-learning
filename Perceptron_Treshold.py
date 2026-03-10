import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import time

# Load dataset
data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names

# Split dataset
X_train_full, X_test_full, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features
scaler = StandardScaler()
X_train_full = scaler.fit_transform(X_train_full)
X_test_full = scaler.transform(X_test_full)

print(f"Dataset: Train={X_train_full.shape[0]}, Test={X_test_full.shape[0]}, Features={X_train_full.shape[1]}")

# Perceptron step function
def step(z):
    return (z >= 0).astype(int)

# Train perceptron
def train_perceptron(X_train, X_test, y_train, y_test):
    input_size = X_train.shape[1]
    
    np.random.seed(42)
    W = np.random.randn(input_size) * 0.01
    b = 0.0
    
    epochs, lr = 100, 0.01  
    start_time = time.time()
    
    for epoch in range(epochs):
        for i in range(X_train.shape[0]):
            y_pred = step(np.dot(X_train[i], W) + b)
            error = y_train[i] - y_pred
            W += lr * error * X_train[i]
            b += lr * error
    
    train_time = time.time() - start_time
    
    # Predictions
    O_train = step(X_train @ W + b)
    train_acc = accuracy_score(y_train, O_train)
    
    O_test = step(X_test @ W + b)
    test_acc = accuracy_score(y_test, O_test)
    
    return {
        'train_acc': train_acc,
        'test_acc': test_acc,
        'time': train_time,
        'W': W,
        'feature_importance': np.abs(W)
    }

# Train perceptron
print("\n=== PERCEPTRON ===")
results = train_perceptron(X_train_full, X_test_full, y_train, y_test)

# Display feature weights
print("\n=== FEATURE WEIGHTS ===")
importance = results['feature_importance']

print("\n" + "="*100)
print(f"{'Idx':<4} {'Feature Name':<45} {'Abs Weight (Importance)':<15}")
print("-"*100)
for idx in range(len(feature_names)):
    print(f"{idx:<4} {feature_names[idx]:<45} {importance[idx]:<15.4f}")

print("\n" + "="*100)
print(f"Train Accuracy: {results['train_acc']:.4f}")
print(f"Test Accuracy:  {results['test_acc']:.4f}")
print(f"Training Time:  {results['time']:.2f}s")




