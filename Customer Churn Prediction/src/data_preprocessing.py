import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    """
    Loads the telecom customer churn dataset from the specified file path.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    return pd.read_csv(file_path)

def preprocess_data(df):
    """
    Cleans and prepares the telecom dataset:
    - Handles missing/empty values in TotalCharges
    - Encodes categorical columns
    - Scales numeric features
    - Splits data into features and target
    """
    df = df.copy()
    
    # 1. Drop identifier column if exists
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        
    # 2. Handle missing/empty values in TotalCharges
    # TotalCharges contains empty spaces ' ' which makes it a string column.
    df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'])
    
    # Impute missing TotalCharges with 0 (since tenure is 0 for these rows)
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    
    # 3. Handle target variable Churn (Yes/No -> 1/0)
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
        y = df['Churn']
        X = df.drop(columns=['Churn'])
    else:
        y = None
        X = df
        
    # 4. Identify numeric and categorical features
    numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = [col for col in X.columns if col not in numeric_features]
    
    # 5. Scale numeric features
    scaler = StandardScaler()
    X_numeric = pd.DataFrame(scaler.fit_transform(X[numeric_features]), columns=numeric_features, index=X.index)
    
    # 6. Encode categorical columns (binary and multi-class)
    # pd.get_dummies will convert Yes/No and multi-class options to binary flags
    # We drop the first category to avoid multicollinearity (dummy variable trap)
    X_categorical = pd.get_dummies(X[categorical_features], drop_first=True)
    
    # Re-combine scaled numeric features and encoded categorical features
    X_processed = pd.concat([X_numeric, X_categorical], axis=1)
    
    return X_processed, y, scaler

def prepare_splits(X, y, test_size=0.2, random_state=42):
    """
    Splits features and target into train and test sets.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
