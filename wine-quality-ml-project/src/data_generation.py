import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def create_wine_dataset():
    """Generate synthetic wine quality dataset"""
    print("Creating wine quality dataset...")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    n_samples = 1599
    
    # Generate features with realistic distributions
    fixed_acidity = np.clip(np.random.normal(8.3, 1.7, n_samples), 4.6, 15.9)
    volatile_acidity = np.clip(np.random.normal(0.53, 0.18, n_samples), 0.12, 1.58)
    citric_acid = np.clip(np.random.normal(0.27, 0.19, n_samples), 0.0, 1.0)
    residual_sugar = np.clip(np.random.lognormal(0.3, 0.6, n_samples), 0.9, 15.5)
    chlorides = np.clip(np.random.normal(0.087, 0.047, n_samples), 0.012, 0.611)
    free_sulfur_dioxide = np.clip(np.random.normal(15.9, 10.5, n_samples), 1.0, 72.0)
    total_sulfur_dioxide = np.clip(np.random.normal(46.5, 32.9, n_samples), 6.0, 289.0)
    density = np.clip(np.random.normal(0.9967, 0.0019, n_samples), 0.99007, 1.00369)
    ph = np.clip(np.random.normal(3.31, 0.154, n_samples), 2.74, 4.01)
    sulphates = np.clip(np.random.normal(0.658, 0.17, n_samples), 0.33, 2.0)
    alcohol = np.clip(np.random.normal(10.4, 1.07, n_samples), 8.4, 14.9)
    
    # Create quality with realistic distribution
    quality_probabilities = [0.06, 0.13, 0.42, 0.33, 0.05, 0.01]
    quality_values = [3, 4, 5, 6, 7, 8]
    quality = np.random.choice(quality_values, size=n_samples, p=quality_probabilities)
    
    # Adjust features based on quality to create realistic correlations
    for i in range(n_samples):
        q = quality[i]
        if q >= 7:  # High quality wines
            alcohol[i] += np.random.normal(1.5, 0.5)
            volatile_acidity[i] *= np.random.normal(0.7, 0.1)
            citric_acid[i] += np.random.normal(0.1, 0.05)
            sulphates[i] += np.random.normal(0.15, 0.05)
        elif q <= 4:  # Low quality wines
            alcohol[i] *= np.random.normal(0.85, 0.1)
            volatile_acidity[i] += np.random.normal(0.3, 0.1)
            citric_acid[i] *= np.random.normal(0.6, 0.1)
    
    # Ensure values stay within realistic bounds
    alcohol = np.clip(alcohol, 8.4, 14.9)
    volatile_acidity = np.clip(volatile_acidity, 0.12, 1.58)
    citric_acid = np.clip(citric_acid, 0.0, 1.0)
    sulphates = np.clip(sulphates, 0.33, 2.0)
    
    # Create DataFrame
    wine_data = pd.DataFrame({
        'fixed_acidity': fixed_acidity,
        'volatile_acidity': volatile_acidity,
        'citric_acid': citric_acid,
        'residual_sugar': residual_sugar,
        'chlorides': chlorides,
        'free_sulfur_dioxide': free_sulfur_dioxide,
        'total_sulfur_dioxide': total_sulfur_dioxide,
        'density': density,
        'pH': ph,
        'sulphates': sulphates,
        'alcohol': alcohol,
        'quality': quality
    })
    
    print(f"Dataset created with {wine_data.shape[0]} samples and {wine_data.shape[1]} features")
    
    # Save to data folder
    wine_data.to_csv('data/wine_quality_dataset.csv', index=False)
    print("Dataset saved to 'data/wine_quality_dataset.csv'")
    
    return wine_data

if __name__ == "__main__":
    wine_data = create_wine_dataset()
    print("\nFirst 5 rows:")
    print(wine_data.head())
    print(f"\nQuality distribution:")
    print(wine_data['quality'].value_counts().sort_index())