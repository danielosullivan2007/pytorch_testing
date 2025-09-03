"""
Fixed training script that supports both Adult Census and Bank Marketing datasets.
"""

import torch as t
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score
from typing import Tuple, Dict, List, Any
from torch.utils.data import DataLoader
import os
import sys

# Try to import MLflow, but make it optional for testing
try:
    import mlflow
    import mlflow.pytorch
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("MLflow not available - running without experiment tracking")


class FlexibleClassifier(nn.Module):
    """Neural network that adapts to both binary and multi-class classification."""

    def __init__(self, input_shape: int, output_shape: int, hidden_multiplier: int = 3):
        super(FlexibleClassifier, self).__init__()
        self.input_shape = input_shape
        self.output_shape = output_shape

        hidden_size = hidden_multiplier * input_shape
        self.fc1 = nn.Linear(input_shape, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, output_shape)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


def safe_f1_score(model: nn.Module, dataloader: DataLoader, device: str = 'cpu', task_type: str = 'multi_class') -> float:
    """Calculate F1 score safely for both binary and multi-class tasks."""
    model.eval()
    all_predictions = []
    all_targets = []

    try:
        with t.no_grad():
            for X_batch, y_batch in dataloader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)

                if task_type == 'binary':
                    # Binary classification
                    predictions = (t.sigmoid(outputs).squeeze() > 0.5).float()
                else:
                    # Multi-class classification
                    predictions = t.argmax(outputs, dim=1)

                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())

        # Calculate F1 score
        if task_type == 'binary':
            return f1_score(all_targets, all_predictions, average='binary')
        else:
            return f1_score(all_targets, all_predictions, average='weighted')

    except Exception as e:
        print(f"Warning: F1 score calculation failed: {e}")
        return 0.0


def quick_test_adult():
    """Quick test of Adult dataset without MLflow."""
    print("🧪 Testing Adult Census dataset...")

    try:
        from data_prep_adult import prepare_adult_data
        train_loader, val_loader, num_features, data_info = prepare_adult_data(batch_size=32)

        print(f"✅ Adult data loaded: {num_features} features, {data_info['num_classes']} classes")

        # Quick model test
        model = FlexibleClassifier(num_features, data_info['num_classes'])
        criterion = nn.CrossEntropyLoss()

        # Test forward pass
        sample_batch = next(iter(train_loader))
        X_sample, y_sample = sample_batch
        outputs = model(X_sample)
        loss = criterion(outputs, y_sample)

        print(f"✅ Model test passed: Loss = {loss.item():.4f}")
        return True, "adult", num_features, data_info['num_classes'], "multi_class"

    except Exception as e:
        print(f"❌ Adult dataset test failed: {e}")
        return False, None, None, None, None


def quick_test_bank():
    """Quick test of Bank dataset without MLflow."""
    print("🧪 Testing Bank Marketing dataset...")

    try:
        from data_prep import prepare_bank_data
        train_loader, val_loader, num_features, data_info = prepare_bank_data(batch_size=32, random_seed=42)

        print(f"✅ Bank data loaded: {num_features} features, binary classification")

        # Quick model test
        model = FlexibleClassifier(num_features, 1)  # Binary classification
        criterion = nn.BCEWithLogitsLoss()

        # Test forward pass
        sample_batch = next(iter(train_loader))
        X_sample, y_sample = sample_batch
        outputs = model(X_sample)
        loss = criterion(outputs.squeeze(), y_sample)

        print(f"✅ Model test passed: Loss = {loss.item():.4f}")
        return True, "bank", num_features, 2, "binary"

    except Exception as e:
        print(f"❌ Bank dataset test failed: {e}")
        return False, None, None, None, None


def simple_training_test(dataset_name: str, task_type: str, num_features: int, num_classes: int):
    """Simple training test without MLflow to verify everything works."""
    print(f"\n🚀 Running simple training test for {dataset_name.upper()} dataset...")

    try:
        # Load appropriate dataset
        if dataset_name == "adult":
            from data_prep_adult import prepare_adult_data
            train_loader, val_loader, _, data_info = prepare_adult_data(batch_size=32)
        else:
            from data_prep import prepare_bank_data
            train_loader, val_loader, _, data_info = prepare_bank_data(batch_size=32, random_seed=42)

        # Setup model
        if task_type == "binary":
            model = FlexibleClassifier(num_features, 1)
            criterion = nn.BCEWithLogitsLoss()
        else:
            model = FlexibleClassifier(num_features, num_classes)
            criterion = nn.CrossEntropyLoss()

        optimizer = t.optim.Adam(model.parameters(), lr=0.001)

        # Quick training loop (5 epochs)
        print("Training for 5 epochs...")
        for epoch in range(5):
            model.train()
            total_loss = 0
            correct = 0
            total = 0

            for i, (X_batch, y_batch) in enumerate(train_loader):
                if i >= 10:  # Only train on first 10 batches for speed
                    break

                optimizer.zero_grad()
                outputs = model(X_batch)

                if task_type == "binary":
                    loss = criterion(outputs.squeeze(), y_batch)
                    predictions = (t.sigmoid(outputs).squeeze() > 0.5).float()
                    correct += (predictions == y_batch).sum().item()
                else:
                    loss = criterion(outputs, y_batch)
                    _, predictions = t.max(outputs, 1)
                    correct += (predictions == y_batch).sum().item()

                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                total += y_batch.size(0)

            accuracy = 100.0 * correct / total
            avg_loss = total_loss / min(10, len(train_loader))
            print(f"  Epoch {epoch+1}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.2f}%")

        print(f"✅ Training test completed successfully for {dataset_name.upper()}")
        return True

    except Exception as e:
        print(f"❌ Training test failed for {dataset_name.upper()}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main function to test both datasets."""
    print("=" * 60)
    print("DUAL DATASET COMPATIBILITY TEST")
    print("=" * 60)

    results = {}

    # Test Adult dataset
    success, name, features, classes, task = quick_test_adult()
    results["adult"] = success
    if success:
        results["adult_training"] = simple_training_test(name, task, features, classes)

    print("\n" + "-" * 40)

    # Test Bank dataset
    success, name, features, classes, task = quick_test_bank()
    results["bank"] = success
    if success:
        results["bank_training"] = simple_training_test(name, task, features, classes)

    # Summary
    print("\n" + "=" * 60)
    print("TEST RESULTS SUMMARY")
    print("=" * 60)

    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name.upper()}: {status}")

    all_passed = all(results.values())
    if all_passed:
        print("\n🎉 ALL TESTS PASSED! Both datasets are compatible.")
        print("You can now use:")
        print("  python train_model.py adult    # For Adult Census dataset")
        print("  python train_model.py bank     # For Bank Marketing dataset")
    else:
        print("\n⚠️  Some tests failed. Check the error messages above.")

    return results


if __name__ == "__main__":
    main()
