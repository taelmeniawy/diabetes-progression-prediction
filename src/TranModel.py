"""
Diabetes Progression Prediction Script
--------------------------------------
This script loads the diabetes dataset, trains a Linear Regression model,
evaluates its performance, and outputs the baseline metrics.
"""

import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


def load_data():
    """Load the Diabetes dataset from scikit-learn."""
    diabetes = load_diabetes(as_frame=True)
    X = diabetes.data
    y = diabetes.target
    return X, y


def train_and_evaluate():
    """Train the Linear Regression model and print test evaluation metrics."""
    # 1. Load data
    X, y = load_data()

    # 2. Split data into train and test sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Initialize and train Linear Regression model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 4. Generate predictions
    y_pred = model.predict(X_test)

    # 5. Evaluate model performance
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # 6. Display evaluation results
    print("=" * 40)
    print("   DIABETES MODEL EVALUATION RESULTS   ")
    print("=" * 40)
    print(f"Mean Squared Error (MSE) : {mse:.4f}")
    print(f"R² Score                 : {r2:.4f}")
    print("=" * 40)

    # Display sample comparison
    comparison = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
    print("\nSample Predictions (First 5 records):")
    print(comparison.head().to_string(index=False))


if __name__ == "__main__":
    train_and_evaluate()