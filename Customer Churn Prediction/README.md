# Customer Churn Prediction

This project builds a Machine Learning pipeline to predict customer churn for a telecom company using the real-world IBM Telco Customer Churn dataset.

The project cleans, pre-processes, and trains three classifiers:
1. **Logistic Regression**
2. **Decision Tree Classifier**
3. **Random Forest Classifier**

It compares their performance and outputs Matplotlib visualizations along with an evaluation report.

## Project Structure

```
Customer Churn Prediction/
├── .venv/                      # Python virtual environment (git-ignored)
├── data/
│   └── Telco-Customer-Churn.csv # Downloaded raw telecom dataset
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py   # Handling missing values, scaling, encoding
│   ├── train.py                # Model training, comparison and report generation
│   └── visualize.py            # Feature importance & comparison charts
├── results/                    # Saved metrics and plots
│   ├── model_comparison.png
│   ├── feature_importance.png
│   ├── confusion_matrices.png
│   └── evaluation_report.md
├── requirements.txt            # Dependency configuration
├── main.py                     # Entry point for the pipeline
└── README.md                   # Setup and usage guide
```

## Setup Instructions

### 1. Prerequisites
- Python 3.8 or higher installed on your system.

### 2. Activate the Virtual Environment
Navigate to the project root directory and run the command for your operating system:

#### Windows (PowerShell)
```powershell
.venv\Scripts\Activate.ps1
```

#### Windows (CMD)
```cmd
.venv\Scripts\activate.bat
```

#### macOS / Linux
```bash
source .venv/bin/activate
```

### 3. Install Dependencies
Ensure you are in the virtual environment and install the required packages:
```bash
pip install -r requirements.txt
```

## Running the Project

Run the orchestration script `main.py` to start the pipeline:
```bash
python main.py
```

This script will:
1. Download the IBM Telco Churn dataset to the `data/` directory (if not already downloaded).
2. Preprocess the features (encoding categorical variables, standard scaling numeric columns, resolving empty entries).
3. Train Logistic Regression, Decision Tree, and Random Forest models.
4. Print the accuracy comparison to the terminal.
5. Save plots of model comparison, feature importance, and confusion matrices to the `results/` folder.
6. Write a comprehensive markdown report (`results/evaluation_report.md`) detailing the metrics.
