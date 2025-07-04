"""
Data preprocessing module for bank marketing dataset.
Handles data loading, cleaning, encoding, and tensor preparation.
"""

import pandas as pd
import numpy as np
import torch as t
from torch.utils.data import DataLoader, TensorDataset, random_split
from typing import Tuple, Dict, Any


def load_bank_data(file_path: str = "./data/bank/bank-full.csv") -> pd.DataFrame:
    """Load bank marketing dataset with proper column names."""
    # The bank-full.csv file has a header row, so we read it normally
    df = pd.read_csv(file_path, sep=";")
    
    # Remove any quotes from column names and values
    df.columns = df.columns.str.replace('"', '')
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].str.replace('"', '')
    
    return df


def explore_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Explore the dataset and return summary statistics."""
    print("Dataset shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nTarget distribution:")
    print(df['y'].value_counts())

    return {
        'shape': df.shape,
        'missing_values': df.isnull().sum().to_dict(),
        'target_distribution': df['y'].value_counts().to_dict()
    }


def encode_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Encode categorical and numerical features for deep learning.

    Returns:
        Tuple of (encoded_features, encoded_target)
    """
    # Separate features and target
    X = df.drop('y', axis=1).copy()
    y = df['y'].copy()

    # Encode target variable (binary classification: 'yes'/'no' to 1/0)
    target_mapping = {'yes': 1, 'no': 0}
    y_encoded = y.map(target_mapping)

    print("Target encoding:")
    print(f"Original target values: {y.unique()}")
    print(f"Encoded target values: {y_encoded.unique()}")
    print(f"Target distribution after encoding:")
    print(y_encoded.value_counts())

    # Remove header row if it exists
    y_clean = y_encoded[y_encoded.notna()]  # Remove any NaN values from header
    X_clean = X[X['age'] != 'age'].copy()  # Remove header row

    # Define column types
    numerical_cols = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
    categorical_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']

    print(f"After cleaning - Dataset shape: {X_clean.shape}")
    print(f"Target distribution:")
    print(y_clean.value_counts())

    # Process numerical features
    X_numerical = pd.DataFrame()
    for col in numerical_cols:
        if col in X_clean.columns:
            # Convert to numeric
            numeric_col = pd.to_numeric(X_clean[col], errors='coerce')
            # Fill missing values with median
            X_numerical[col] = numeric_col.fillna(numeric_col.median())

    # Normalize numerical features (min-max scaling)
    for col in X_numerical.columns:
        min_val = X_numerical[col].min()
        max_val = X_numerical[col].max()
        if max_val > min_val:  # Avoid division by zero
            X_numerical[col] = (X_numerical[col] - min_val) / (max_val - min_val)

    print(f"\nNumerical features shape: {X_numerical.shape}")
    print("Normalized numerical features (first 5 rows):")
    print(X_numerical.head())

    # Process categorical features with one-hot encoding
    categorical_encoded = pd.DataFrame()

    for col in categorical_cols:
        if col in X_clean.columns:
            # Get unique values
            unique_vals = X_clean[col].unique()
            print(f"\n{col}: {len(unique_vals)} unique values")

            # Create one-hot encoding
            for val in unique_vals:
                if pd.notna(val):  # Skip NaN values
                    new_col_name = f"{col}_{val}"
                    categorical_encoded[new_col_name] = (X_clean[col] == val).astype(int)

    print(f"\nCategorical features after one-hot encoding: {categorical_encoded.shape}")
    print("Sample categorical features:")
    print(categorical_encoded.head())

    # Combine all features
    X_final = pd.concat([X_numerical, categorical_encoded], axis=1)

    # Ensure we have the same number of samples for X and y
    min_samples = min(len(X_final), len(y_clean))
    X_final = X_final.iloc[:min_samples]
    y_final = y_clean.iloc[:min_samples]

    print(f"\nFinal feature matrix shape: {X_final.shape}")
    print(f"Number of features: {X_final.shape[1]}")
    print(f"Number of samples: {X_final.shape[0]}")
    print(f"Target distribution:")
    print(y_final.value_counts())

    return X_final, y_final


def create_dataloaders(X: pd.DataFrame, y: pd.Series,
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
    y_tensor = t.tensor(y.values, dtype=t.float32)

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


def prepare_bank_data(file_path: str = "./data/bank/bank-full.csv",
                     batch_size: int = 32,
                     train_split: float = 0.8,
                     random_seed: int = 42) -> Tuple[DataLoader, DataLoader, int, Dict[str, Any]]:
    """
    Complete data preparation pipeline for bank marketing dataset.

    Returns:
        Tuple of (train_loader, val_loader, num_features, data_info)
    """
    print("="*50)
    print("BANK MARKETING DATA PREPARATION")
    print("="*50)

    # Load data
    print("\n1. Loading data...")
    df = load_bank_data(file_path)

    # Explore data
    print("\n2. Exploring data...")
    data_info = explore_data(df)

    # Encode features
    print("\n3. Encoding features...")
    X_encoded, y_encoded = encode_features(df)

    # Create dataloaders
    print("\n4. Creating DataLoaders...")
    train_loader, val_loader, num_features = create_dataloaders(
        X_encoded, y_encoded, batch_size, train_split, random_seed
    )

    # Update data info
    data_info.update({
        'num_features': num_features,
        'train_samples': len(train_loader.dataset),
        'val_samples': len(val_loader.dataset),
        'batch_size': batch_size
    })

    print("\n5. Data preparation completed!")
    print("="*50)

    return train_loader, val_loader, num_features, data_info


if __name__ == "__main__":
    # Example usage
    train_loader, val_loader, num_features, data_info = prepare_bank_data()
    print(f"\nReady for training with {num_features} features!")
