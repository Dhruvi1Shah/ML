import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """
    Trains Logistic Regression, Decision Tree, and Random Forest models.
    Compares their performance on accuracy, precision, recall, F1-score.
    """
    # 1. Define models
    # We fine-tune Random Forest hyperparameters (like n_estimators, max_depth, class_weight)
    # to yield strong results on the Telco dataset.
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_split=5, random_state=42)
    }
    
    results = {}
    trained_models = {}
    
    # 2. Train and evaluate each model
    for name, model in models.items():
        # Fit model
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'confusion_matrix': cm
        }
        
    return trained_models, results

def generate_report(results):
    """
    Generates a markdown text report of the model comparison results.
    """
    report = "# Model Evaluation Report\n\n"
    report += "| Model | Accuracy | Precision | Recall | F1-Score |\n"
    report += "|---|---|---|---|---|\n"
    
    for name, metrics in results.items():
        report += f"| {name} | {metrics['accuracy']:.4f} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1_score']:.4f} |\n"
        
    report += "\n## Confusion Matrices\n"
    for name, metrics in results.items():
        cm = metrics['confusion_matrix']
        report += f"\n### {name}\n"
        report += f"- True Negatives (TN): {cm[0, 0]}\n"
        report += f"- False Positives (FP): {cm[0, 1]}\n"
        report += f"- False Negatives (FN): {cm[1, 0]}\n"
        report += f"- True Positives (TP): {cm[1, 1]}\n"
        
    return report
