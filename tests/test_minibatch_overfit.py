#!/usr/bin/env python3
"""
Quick setup verification test - overfit to a single minibatch.

This script tests if your PyTorch setup is working correctly by attempting
to overfit a model to a single minibatch. If successful, it means:
- Model architecture is correct
- Loss function works
- Gradients flow properly
- Optimizer updates parameters
- MLflow tracking functions

Run this before training on the full dataset to catch setup issues early.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_model import test_setup, overfit_single_batch
from data_prep.data_prep import prepare_bank_data
import torch as t

def main():
    """Run the setup verification test."""
    print("🔧 PYTORCH SETUP VERIFICATION")
    print("="*60)
    print("This test will:")
    print("1. Load a single minibatch of data")
    print("2. Try to overfit a model to that batch")
    print("3. Verify all components work correctly")
    print("4. Track everything in MLflow")
    print("="*60)

    # Quick version - just test overfitting
    print("\n🚀 Starting quick setup test...")

    # Prepare data
    train_loader, _, num_features, data_info = prepare_bank_data(
        batch_size=16,  # Smaller batch for quicker overfitting
        train_split=0.8,
        random_seed=42
    )

    device = 'cuda' if t.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print(f"Features: {num_features}")
    print(f"Data info: {data_info}")

    # Run overfitting test
    model, history = overfit_single_batch(
        train_loader=train_loader,
        num_features=num_features,
        epochs=30,
        learning_rate=0.02,  # High learning rate for quick overfitting
        device=device,
        experiment_name="quick_setup_test"
    )

    print("\n🎯 VERIFICATION COMPLETE!")
    print("="*60)

    final_accuracy = history['accuracies'][-1]
    loss_reduction = history['initial_loss'] - history['losses'][-1]

    if final_accuracy > 0.9:
        print("✅ SUCCESS: Your PyTorch setup is working perfectly!")
        print(f"   Final accuracy: {final_accuracy:.3f}")
        print(f"   Loss reduction: {loss_reduction:.4f}")
        print("   You're ready to train on the full dataset!")
    elif final_accuracy > 0.7:
        print("⚠️  PARTIAL SUCCESS: Setup mostly working")
        print(f"   Final accuracy: {final_accuracy:.3f}")
        print("   Consider tuning hyperparameters")
    else:
        print("❌ SETUP ISSUES DETECTED:")
        print(f"   Final accuracy: {final_accuracy:.3f}")
        print("   Check model architecture or data preprocessing")

    print("\n📊 To view results in MLflow UI:")
    print("   1. Run: mlflow ui")
    print("   2. Open: http://localhost:5000")
    print("   3. Check the 'quick_setup_test' experiment")
    print("="*60)

    return model, history

if __name__ == "__main__":
    model, history = main()
