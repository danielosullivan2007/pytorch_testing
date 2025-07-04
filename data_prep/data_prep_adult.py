"""
Data preprocessing module for Adult Census dataset.
Handles data loading, cleaning, encoding, and tensor preparation for native country classification.
"""

import pandas as pd
import numpy as np
import torch as t
from torch.utils.data import DataLoader, TensorDataset, random_split
from typing import Tuple, Dict, Any


def load_adult_data(file_path: str = "./data/adult/adult.data") -> pd.DataFrame:
    """Load Adult Census dataset with proper column names."""
    cols = [
        "age", "workclass", "fnlwgt",
        "education", "education-num",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
        "native-country", "income"
    ]
    
    # Load the data
    df = pd.read_csv(file_path, names=cols, header=None)
    
    # Remove 'income' column since we're using 'native-country' as target
    if 'income' in df.columns:
        df = df.drop('income', axis=1)
    
    return df


def explore_adult_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Explore the Adult Census dataset and return summary statistics."""
    print("Dataset shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum())
    
    # Check for '?' values (common missing value indicator in Adult dataset)
    print("\nCheck for '?' values (common missing value indicator):")
    missing_info = {}
    for col in df.columns:
        if df[col].dtype == 'object':
            question_marks = (df[col] == ' ?').sum()
            missing_info[col] = question_marks
            if question_marks > 0:
                print(f"{col}: {question_marks} '?' values")
    
    print("\nTarget distribution (native-country):")
    target_dist = df['native-country'].value_counts()
    print(target_dist)

    return {
        'shape': df.shape,
        'missing_values': df.isnull().sum().to_dict(),
        'question_mark_values': missing_info,
        'target_distribution': target_dist.to_dict()
    }


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values represented as ' ?' in the Adult dataset."""
    df_clean = df.copy()
    
    print("Cleaning missing values:")
    for col in df_clean.columns:
        if df_clean[col].dtype == 'object':
            missing_count = (df_clean[col] == ' ?').sum()
            if missing_count > 0:
                print(f"{col}: {missing_count} missing values")
                # Replace with mode (most frequent value)
                valid_values = df_clean[df_clean[col] != ' ?'][col]
                if len(valid_values) > 0:
                    mode_value = valid_values.mode()[0]
                    df_clean[col] = df_clean[col].replace(' ?', mode_value)
                    print(f"  Replaced with most frequent value: '{mode_value}'")
    
    print(f"\nAfter cleaning, checking for remaining ' ?' values:")
    for col in df_clean.columns:
        if df_clean[col].dtype == 'object':
            remaining = (df_clean[col] == ' ?').sum()
            if remaining > 0:
                print(f"{col}: {remaining} remaining")
    
    return df_clean


def create_label_encoder(column_data):
    """Create a mapping from unique values to integers."""
    unique_values = sorted(column_data.unique())
    return {value: idx for idx, value in enumerate(unique_values)}, unique_values


def encode_adult_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Encode categorical and numerical features for deep learning.
    
    Returns:
        Tuple of (encoded_features, encoded_target)
    """
    # Define column types based on Adult dataset
    numerical_cols = ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
    categorical_cols = ['workclass', 'education', 'marital-status', 'occupation', 'relationship', 'race', 'sex']
    target_col = 'native-country'

    print(f"Numerical columns ({len(numerical_cols)}): {numerical_cols}")
    print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
    print(f"Target column: {target_col}")
    print(f"Target unique values: {sorted(df[target_col].unique()[:10])}...")  # Show first 10
    
    # Separate features and target
    X = df[numerical_cols + categorical_cols].copy()
    y = df[target_col].copy()
    
    # Store encoders for categorical variables
    encoders = {}
    
    # Encode categorical variables using label encoding
    print("\nEncoding categorical variables:")
    print("=" * 50)
    
    for col in categorical_cols:
        encoder_map, unique_vals = create_label_encoder(X[col])
        encoders[col] = {'mapping': encoder_map, 'unique_values': unique_vals}
        X[col] = X[col].map(encoder_map)
        print(f"{col}: {len(unique_vals)} categories")
        print(f"  Encoded as: 0 to {len(unique_vals)-1}")
        print(f"  Sample mapping: {dict(list(encoder_map.items())[:3])}")
        print()
    
    # Encode target variable (native-country)
    print("Encoding target variable:")
    print("=" * 30)
    target_encoder_map, target_unique_vals = create_label_encoder(y)
    encoders[target_col] = {'mapping': target_encoder_map, 'unique_values': target_unique_vals}
    y_encoded = y.map(target_encoder_map)
    print(f"{target_col}: {len(target_unique_vals)} countries")
    print(f"Encoded as: 0 to {len(target_unique_vals)-1}")
    print(f"Country mapping (first 5): {dict(list(target_encoder_map.items())[:5])}")
    
    # Normalize numerical features (Min-Max scaling)
    def min_max_normalize(data):
        """Apply min-max normalization"""
        return (data - data.min()) / (data.max() - data.min())
    
    # Store normalization parameters
    normalization_params = {}
    
    print("\nNormalizing numerical features:")
    print("=" * 40)
    
    for col in numerical_cols:
        original_min = X[col].min()
        original_max = X[col].max()
        
        # Store normalization parameters
        normalization_params[col] = {'min': original_min, 'max': original_max}
        
        # Apply normalization
        X[col] = min_max_normalize(X[col])
        
        print(f"{col}:")
        print(f"  Original range: {original_min} to {original_max}")
        print(f"  Normalized range: {X[col].min():.3f} to {X[col].max():.3f}")
        print()
    
    print(f"Final encoded dataset shape: {X.shape}")
    print(f"All columns now numerical: {all(X.dtypes == 'float64')}")
    print(f"Target classes: {len(y_encoded.unique())} countries (0-{len(y_encoded.unique())-1})")
    
    return X, y_encoded, encoders, normalization_params


def create_adult_dataloaders(X: pd.DataFrame, y: pd.Series,
                           batch_size: int = 32,
                           train_split: float = 0.8,
                           random_seed: int = 42) -> Tuple[DataLoader, DataLoader, int]:
    """
    Create PyTorch DataLoaders for training and validation.
    
    Returns:
        Tuple of (train_loader, val_loader, num_features)
    """
    # Convert to PyTorch tensors
    X_tensor = t.tensor(X.values, dtype=t.float32)
    y_tensor = t.tensor(y.values, dtype=t.long)  # Use long for multi-class classification
    
    print(f"\nPyTorch tensors:")
    print(f"X_tensor shape: {X_tensor.shape}")
    print(f"y_tensor shape: {y_tensor.shape}")
    print(f"X_tensor dtype: {X_tensor.dtype}")
    print(f"y_tensor dtype: {y_tensor.dtype}")
    
    # Create dataset
    dataset = TensorDataset(X_tensor, y_tensor)
    
    # Split into train/validation
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size
    
    # Set random seed for reproducibility
    generator = t.Generator().manual_seed(random_seed)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    
    print(f"\nDataset splits:")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"\nData loaders created:")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Batch size: {batch_size}")
    
    # Display sample batch
    sample_batch = next(iter(train_loader))
    sample_X, sample_y = sample_batch
    print(f"\nSample batch:")
    print(f"Input shape: {sample_X.shape}")
    print(f"Target shape: {sample_y.shape}")
    print(f"Input features (first sample, first 10 features): {sample_X[0][:10]}")
    print(f"Target (first 5 samples): {sample_y[:5]}")
    
    return train_loader, val_loader, X_tensor.shape[1]


def prepare_adult_data(file_path: str = "./data/adult/adult.data",
                      batch_size: int = 32,
                      train_split: float = 0.8,
                      random_seed: int = 42) -> Tuple[DataLoader, DataLoader, int, Dict[str, Any]]:
    """
    Complete data preparation pipeline for Adult Census dataset (native country classification).
    
    Returns:
        Tuple of (train_loader, val_loader, num_features, data_info)
    """
    print("="*50)
    print("ADULT CENSUS DATA PREPARATION")
    print("="*50)
    
    # Load data
    print("\n1. Loading data...")
    df = load_adult_data(file_path)
    
    # Explore data
    print("\n2. Exploring data...")
    data_info = explore_adult_data(df)
    
    # Clean missing values
    print("\n3. Cleaning missing values...")
    df_clean = clean_missing_values(df)
    
    # Encode features
    print("\n4. Encoding features...")
    X_encoded, y_encoded, encoders, normalization_params = encode_adult_features(df_clean)
    
    # Create dataloaders
    print("\n5. Creating DataLoaders...")
    train_loader, val_loader, num_features = create_adult_dataloaders(
        X_encoded, y_encoded, batch_size, train_split, random_seed
    )
    
    # Update data info
    data_info.update({
        'num_features': num_features,
        'num_classes': len(y_encoded.unique()),
        'train_samples': len(train_loader.dataset),
        'val_samples': len(val_loader.dataset),
        'batch_size': batch_size,
        'encoders': encoders,
        'normalization_params': normalization_params,
        'task_type': 'multi_class_classification'
    })
    
    print("\n6. Data preparation completed!")
    print("="*50)
    print(f"✅ Dataset ready for native country classification")
    print(f"✅ Features: {num_features}")
    print(f"✅ Classes: {len(y_encoded.unique())} countries")
    print(f"✅ Training samples: {len(train_loader.dataset)}")
    print(f"✅ Validation samples: {len(val_loader.dataset)}")
    print("="*50)
    
    # Save encoded dataset
    df_final = X_encoded.copy()
    df_final['native-country'] = y_encoded
    df_final.to_csv('adult_dataset_encoded.csv', index=False)
    print(f"📁 Encoded dataset saved as 'adult_dataset_encoded.csv'")
    
    return train_loader, val_loader, num_features, data_info


if __name__ == "__main__":
    # Example usage
    train_loader, val_loader, num_features, data_info = prepare_adult_data()
    print(f"\n🚀 Ready for training with {num_features} features and {data_info['num_classes']} classes!")
    print(f"📊 Task: Native country classification")
    print(f"🎯 Model output should have {data_info['num_classes']} neurons for multi-class classification")
