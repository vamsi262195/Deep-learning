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

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# Train single-layer sigmoid model
def train_sigmoid(X_train, X_test, y_train, y_test):
    input_size = X_train.shape[1]
    
    np.random.seed(42)
    W = np.random.randn(input_size, 1) * 0.01   # shape: (n_features,1)
    b = 0.0
    
    epochs, lr = 2000, 0.1
    start_time = time.time()
    m = X_train.shape[0]
    
    # Ensure y_train is column vector
    y_train_col = y_train.reshape(-1, 1)
    
    for epoch in range(epochs):
        # Forward pass
        Z = X_train @ W + b      
        O = sigmoid(Z)
        
        # Gradients
        dO = (O - y_train_col) / m       
        dW = X_train.T @ dO              
        db = np.sum(dO)                  
        
        # Update weights (keep shapes consistent)
        W -= lr * dW
        b -= lr * db
    
    train_time = time.time() - start_time
    
    # Predictions
    O_train = sigmoid(X_train @ W + b)
    train_acc = accuracy_score(y_train, np.round(O_train))
    
    O_test = sigmoid(X_test @ W + b)
    test_acc = accuracy_score(y_test, np.round(O_test))
    
    return {
        'train_acc': train_acc,
        'test_acc': test_acc,
        'time': train_time,
        'W': W.flatten(),                        
        'feature_importance': np.abs(W).flatten()
    }


# Train sigmoid model
print("\n=== SIGMOID MODEL ===")
results = train_sigmoid(X_train_full, X_test_full, y_train, y_test)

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
