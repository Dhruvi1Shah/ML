import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set design aesthetics for plots
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

def plot_model_comparison(results, output_path):
    """
    Creates a bar plot comparing accuracy, precision, recall, and F1-score
    across the three models.
    """
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    # Re-structure data for plotting
    data = []
    for model_name in models:
        for metric in metrics:
            data.append({
                'Model': model_name,
                'Metric': metric.capitalize(),
                'Value': results[model_name][metric]
            })
            
    import pandas as pd
    df_plot = pd.DataFrame(data)
    
    plt.figure(figsize=(10, 6))
    
    # Curated modern palette
    colors = ['#4A90E2', '#50E3C2', '#F5A623', '#D0021B']
    ax = sns.barplot(
        data=df_plot, 
        x='Metric', 
        y='Value', 
        hue='Model',
        palette='Blues_d'  # A sleek dark-blue themed palette
    )
    
    plt.title('Model Performance Comparison', pad=20, weight='bold', color='#2C3E50')
    plt.ylabel('Score')
    plt.xlabel('Metric')
    plt.ylim(0, 1.0)
    
    # Add values on top of bars
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.2f}',
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom',
                        fontsize=9, xytext=(0, 3),
                        textcoords='offset points')
            
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_feature_importance(rf_model, feature_names, output_path):
    """
    Creates a horizontal bar plot showing the top 10 feature importances 
    from the Random Forest model.
    """
    import pandas as pd
    import numpy as np
    
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Top 10 features
    top_n = min(12, len(feature_names))
    top_indices = indices[:top_n]
    
    df_importance = pd.DataFrame({
        'Feature': [feature_names[i] for i in top_indices],
        'Importance': [importances[i] for i in top_indices]
    })
    
    plt.figure(figsize=(10, 6))
    
    sns.barplot(
        data=df_importance,
        x='Importance',
        y='Feature',
        palette='viridis'  # Modern color scheme
    )
    
    plt.title('Top Feature Importances (Random Forest)', pad=20, weight='bold', color='#2C3E50')
    plt.xlabel('Relative Importance')
    plt.ylabel('Feature')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_confusion_matrices(results, output_path):
    """
    Creates subplots of confusion matrices for each model.
    """
    models = list(results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, name in enumerate(models):
        cm = results[name]['confusion_matrix']
        # Normalized confusion matrix
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues', 
            ax=axes[i], 
            cbar=False,
            annot_kws={'size': 12, 'weight': 'bold'}
        )
        
        # Add labels inside the heatmap cell showing percentage
        for text, rect in zip(axes[i].texts, axes[i].collections[0].get_offsets()):
            pass # Use standard heatmap annotation
            
        axes[i].set_title(f'{name} Confusion Matrix', pad=15, weight='bold')
        axes[i].set_xlabel('Predicted Label')
        axes[i].set_ylabel('True Label')
        axes[i].set_xticklabels(['No Churn', 'Churn'])
        axes[i].set_yticklabels(['No Churn', 'Churn'])
        
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
