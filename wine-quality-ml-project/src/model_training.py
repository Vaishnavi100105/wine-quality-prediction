import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data():
    """Load and preprocess the wine quality dataset"""
    print("DATA PREPROCESSING")
    print("=" * 50)
    
    # Load dataset
    try:
        wine_data = pd.read_csv('data/wine_quality_dataset.csv')
        print("Dataset loaded successfully!")
    except FileNotFoundError:
        print("Dataset not found. Please run data_generation.py first.")
        return None, None, None, None, None
    
    # Feature and target separation
    X = wine_data.drop('quality', axis=1)
    y = wine_data['quality']
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Convert to binary classification: Good (>=6) vs Average/Poor (<6)
    y_binary = (y >= 6).astype(int)
    print(f"\nBinary Classification:")
    print(f"Good wine (quality >= 6): {y_binary.sum()}")
    print(f"Average/Poor wine (quality < 6): {(1-y_binary).sum()}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    print(f"\nTrain-Test Split:")
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape} samples")
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nFeature scaling completed!")
    
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test

def train_and_evaluate_models(X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test):
    """Train and evaluate multiple ML models"""
    print("\n\nMODEL TRAINING AND EVALUATION")
    print("=" * 50)
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Support Vector Machine': SVC(random_state=42, probability=True),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(),
        'Decision Tree': DecisionTreeClassifier(random_state=42)
    }
    
    results = []
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Use scaled features for distance-based algorithms
        if name in ['Logistic Regression', 'Support Vector Machine', 'K-Nearest Neighbors']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1_Score': f1
        })
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Accuracy', ascending=False)
    
    print(f"\n\nMODEL COMPARISON RESULTS:")
    print("=" * 50)
    print(results_df.round(4))
    
    # Save results
    results_df.to_csv('data/model_comparison_results.csv', index=False)
    print(f"\nResults saved to 'data/model_comparison_results.csv'")
    
    # Get best model
    best_model_name = results_df.iloc[0]['Model']
    best_accuracy = results_df.iloc['Accuracy']
    print(f"\nBest Model: {best_model_name}")
    print(f"Best Accuracy: {best_accuracy:.4f}")
    
    return results_df

def create_model_comparison_chart(results_df):
    """Create visualization for model comparison"""
    print(f"\nCreating model comparison visualization...")
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Prepare data for grouped bar chart
    models = results_df['Model']
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1_Score']
    
    x = np.arange(len(models))
    width = 0.2
    
    # Create bars for each metric
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, metric in enumerate(metrics):
        values = results_df[metric].values
        bars = ax.bar(x + i*width, values, width, label=metric.replace('_', ' '), 
                     color=colors[i], alpha=0.8)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Models', fontweight='bold')
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title('Machine Learning Model Performance Comparison', fontweight='bold', fontsize=14)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 0.8)
    
    plt.tight_layout()
    plt.savefig('visualizations/model_performance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Model comparison chart saved to 'visualizations/model_performance.png'")

if __name__ == "__main__":
    # Load and preprocess data
    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test = load_and_preprocess_data()
    
    if X_train is not None:
        # Train and evaluate models
        results_df = train_and_evaluate_models(X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test)
        
        # Create visualization
        create_model_comparison_chart(results_df)
        
        print(f"\n🎉 Machine Learning pipeline completed successfully!")
        print(f"📁 Check the 'data/' folder for CSV files")
        print(f"📊 Check the 'visualizations/' folder for charts")