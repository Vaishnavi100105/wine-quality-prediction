import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda():
    """Perform Exploratory Data Analysis"""
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 50)
    
    # Load the dataset
    try:
        wine_data = pd.read_csv('data/wine_quality_dataset.csv')
        print("Dataset loaded successfully!")
    except FileNotFoundError:
        print("Dataset not found. Please run data_generation.py first.")
        return None
    
    # 1. Dataset Overview
    print(f"\n1. Dataset Overview:")
    print(f"Shape: {wine_data.shape}")
    print(f"Columns: {list(wine_data.columns)}")
    
    # 2. Statistical Summary
    print(f"\n2. Statistical Summary:")
    print(wine_data.describe().round(3))
    
    # 3. Missing Values
    print(f"\n3. Missing Values:")
    missing = wine_data.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "No missing values found")
    
    # 4. Quality Distribution
    print(f"\n4. Quality Distribution:")
    quality_counts = wine_data['quality'].value_counts().sort_index()
    print(quality_counts)
    
    # 5. Correlation Analysis
    print(f"\n5. Correlation with Quality:")
    correlation_matrix = wine_data.corr()
    quality_corr = correlation_matrix['quality'].abs().sort_values(ascending=False)
    print(quality_corr[1:6])  # Top 5 features
    
    # Save correlation data
    correlation_data = []
    for feature in wine_data.columns[:-1]:
        corr_val = correlation_matrix.loc[feature, 'quality']
        correlation_data.append({'feature': feature, 'correlation': corr_val})
    
    corr_df = pd.DataFrame(correlation_data)
    corr_df = corr_df.sort_values('correlation', key=abs, ascending=False)
    corr_df.to_csv('data/correlation_data.csv', index=False)
    
    # Save quality distribution
    quality_dist = wine_data['quality'].value_counts().sort_index().reset_index()
    quality_dist.columns = ['quality', 'count']
    quality_dist.to_csv('data/quality_distribution.csv', index=False)
    
    print(f"\nCorrelation data saved to 'data/correlation_data.csv'")
    print(f"Quality distribution saved to 'data/quality_distribution.csv'")
    
    return wine_data, correlation_matrix

def create_visualizations(wine_data, correlation_matrix):
    """Create and save visualizations"""
    print("\n6. Creating Visualizations...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create visualizations directory if it doesn't exist
    import os
    os.makedirs('visualizations', exist_ok=True)
    
    # 1. Correlation heatmap
    plt.figure(figsize=(12, 8))
    mask = np.triu(np.ones_like(correlation_matrix))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": .8})
    plt.title('Wine Features Correlation Matrix')
    plt.tight_layout()
    plt.savefig('visualizations/correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Quality distribution
    plt.figure(figsize=(10, 6))
    quality_counts = wine_data['quality'].value_counts().sort_index()
    bars = plt.bar(quality_counts.index, quality_counts.values, 
                   color=['#ff9999', '#ffcc99', '#99ccff', '#99ff99', '#ffff99', '#ff99ff'])
    plt.xlabel('Wine Quality Rating')
    plt.ylabel('Number of Wines')
    plt.title('Distribution of Wine Quality Ratings')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 5,
                f'{int(height)}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('visualizations/quality_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. Feature importance (correlation with quality)
    plt.figure(figsize=(12, 8))
    quality_corr = correlation_matrix['quality'].drop('quality').abs().sort_values(ascending=True)
    colors = ['red' if corr < 0 else 'green' for corr in correlation_matrix['quality'].drop('quality')[quality_corr.index]]
    
    plt.barh(range(len(quality_corr)), quality_corr.values, color=colors, alpha=0.7)
    plt.yticks(range(len(quality_corr)), [feature.replace('_', ' ').title() for feature in quality_corr.index])
    plt.xlabel('Absolute Correlation with Quality')
    plt.title('Feature Importance (Correlation with Wine Quality)')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('visualizations/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Visualizations saved to 'visualizations/' folder")

if __name__ == "__main__":
    wine_data, correlation_matrix = perform_eda()
    if wine_data is not None:
        create_visualizations(wine_data, correlation_matrix)