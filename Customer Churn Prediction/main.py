import os
import requests
import pandas as pd
from src.data_preprocessing import load_data, preprocess_data, prepare_splits
from src.train import train_and_evaluate_models, generate_report
from src.visualize import plot_model_comparison, plot_feature_importance, plot_confusion_matrices

# Dataset source URL (IBM Telco Customer Churn dataset)
DATASET_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "Telco-Customer-Churn.csv")
RESULTS_DIR = "results"

def download_dataset():
    """
    Downloads the dataset from the remote repository if it is not already present.
    """
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created directory: {DATA_DIR}")
        
    if not os.path.exists(DATA_FILE):
        print(f"Downloading dataset from {DATASET_URL}...")
        response = requests.get(DATASET_URL)
        if response.status_code == 200:
            with open(DATA_FILE, 'wb') as f:
                f.write(response.content)
            print("Dataset downloaded successfully.")
        else:
            raise RuntimeError(f"Failed to download dataset. HTTP Status: {response.status_code}")
    else:
        print(f"Dataset already exists at {DATA_FILE}")

def main():
    print("="*60)
    print("      Customer Churn Prediction Pipeline Starting      ")
    print("="*60)
    
    # 1. Download dataset
    download_dataset()
    
    # 2. Load dataset
    print("\n[Step 1] Loading raw telecom data...")
    df = load_data(DATA_FILE)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    # 3. Preprocess dataset
    print("\n[Step 2] Cleaning and preprocessing data...")
    X, y, scaler = preprocess_data(df)
    print(f"Processed feature matrix size: {X.shape}")
    
    # 4. Prepare Train/Test splits
    print("\n[Step 3] Splitting dataset into Train and Test sets...")
    X_train, X_test, y_train, y_test = prepare_splits(X, y)
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    
    # 5. Train and compare models
    print("\n[Step 4] Training models (Logistic Regression, Decision Tree, Random Forest)...")
    trained_models, results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    # 6. Generate evaluation report
    print("\n[Step 5] Evaluating model performance...")
    report = generate_report(results)
    
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
    
    report_file = os.path.join(RESULTS_DIR, "evaluation_report.md")
    with open(report_file, 'w') as f:
        f.write(report)
    print(f"Evaluation report saved to: {report_file}")
    
    # Print results to console
    print("\n" + "-"*50)
    print(f"{'Model':<25} | {'Accuracy':<10} | {'F1-Score':<10}")
    print("-"*50)
    for model_name, metrics in results.items():
        acc = metrics['accuracy'] * 100 if metrics['accuracy'] <= 1.0 else metrics['accuracy']
        f1 = metrics['f1_score'] * 100 if metrics['f1_score'] <= 1.0 else metrics['f1_score']
        print(f"{model_name:<25} | {acc:.2f}%     | {f1:.2f}%")
    print("-"*50)
    
    # 7. Generate visualization charts
    print("\n[Step 6] Generating Matplotlib visualization charts...")
    plot_model_comparison(results, os.path.join(RESULTS_DIR, "model_comparison.png"))
    print("- Saved model comparison chart.")
    
    rf_model = trained_models['Random Forest']
    plot_feature_importance(rf_model, X_train.columns.tolist(), os.path.join(RESULTS_DIR, "feature_importance.png"))
    print("- Saved feature importance chart.")
    
    plot_confusion_matrices(results, os.path.join(RESULTS_DIR, "confusion_matrices.png"))
    print("- Saved confusion matrices subplot chart.")
    
    print("\n" + "="*60)
    print("   Pipeline execution completed successfully.   ")
    print("="*60)

if __name__ == "__main__":
    main()
