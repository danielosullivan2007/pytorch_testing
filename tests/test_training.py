#!/usr/bin/env python3
"""
Quick test script for the refactored training module.
"""

import sys
import os
sys.path.insert(0, os.getcwd())

from data_prep.data_prep import prepare_bank_data
from train_model import train_model_with_mlflow
import torch as t

def test_training():
    """Test the training pipeline with minimal epochs."""
    print("🧪 Testing refactored training pipeline...")

    # Prepare data
    print("📊 Preparing data...")
    train_loader, val_loader, num_features, data_info = prepare_bank_data(
        batch_size=32,
        train_split=0.8,
        random_seed=42
    )

    # Test training with minimal epochs
    print("🚀 Testing training...")
    device = 'cuda' if t.cuda.is_available() else 'cpu'

    model, history = train_model_with_mlflow(
        train_loader=train_loader,
        val_loader=val_loader,
        num_features=num_features,
        epochs=5,  # Just 5 epochs for testing
        learning_rate=0.001,
        device=device,
        experiment_name="test_refactored_training",
        save_artifacts=True
    )

    print("✅ Test completed successfully!")
    print(f"📈 Final training loss: {history['train_losses'][-1]:.4f}")
    print(f"📉 Final validation loss: {history['val_losses'][-1]:.4f}")
    print(f"🎯 Final training F1: {history['train_f1_scores'][-1]:.4f}")
    print(f"🎯 Final validation F1: {history['val_f1_scores'][-1]:.4f}")

    return model, history

if __name__ == "__main__":
    model, history = test_training()
