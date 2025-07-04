"""
MLflow-tracked PyTorch neural network training for Adult Census native country classification.
Includes gradient flow tracking via MLflow metrics (no matplotlib plotting).
"""

import torch as t
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
from sklearn.metrics import f1_score, classification_report, accuracy_score
import os
from typing import Tuple, List, Dict, Any
from torch.utils.data import DataLoader
import numpy as np

from data_prep.data_prep_adult import prepare_adult_data
from data_prep.data_prep import prepare_bank_data


class Classifier(nn.Module):
    """Simple feedforward neural network for multi-class classification."""

    def __init__(self, input_shape: int, output_shape: int, hidden_multiplier: int = 3):
        super(Classifier, self).__init__()
        self.fc1 = nn.Linear(input_shape, hidden_multiplier * input_shape)
        self.fc2 = nn.Linear(hidden_multiplier * input_shape, hidden_multiplier * input_shape // 2)
        self.fc3 = nn.Linear(hidden_multiplier * input_shape // 2, output_shape)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)  # Return raw logits for CrossEntropyLoss
        return x


def track_gradient_flow(named_parameters, epoch):
    """Track gradient flow statistics in MLflow for live monitoring."""
    layer_stats = {}

    # Track overall gradient statistics
    all_avg_grads = []
    all_max_grads = []

    for n, p in named_parameters:
        if p.requires_grad and "bias" not in n and p.grad is not None:
            layer_name = n.replace('.', '_')  # MLflow metric names can't have dots
            avg_grad = p.grad.abs().mean().item()
            max_grad = p.grad.abs().max().item()

            # Log individual layer gradient statistics to MLflow
            mlflow.log_metric(f"grad_avg_{layer_name}", avg_grad, step=epoch)
            mlflow.log_metric(f"grad_max_{layer_name}", max_grad, step=epoch)

            # Collect for overall statistics
            all_avg_grads.append(avg_grad)
            all_max_grads.append(max_grad)

            layer_stats[layer_name] = {
                'avg_grad': avg_grad,
                'max_grad': max_grad
            }

    # Log overall gradient flow metrics for easy live monitoring
    if all_avg_grads:
        mlflow.log_metric("grad_flow_avg_mean", sum(all_avg_grads) / len(all_avg_grads), step=epoch)
        mlflow.log_metric("grad_flow_avg_min", min(all_avg_grads), step=epoch)
        mlflow.log_metric("grad_flow_avg_max", max(all_avg_grads), step=epoch)

        mlflow.log_metric("grad_flow_max_mean", sum(all_max_grads) / len(all_max_grads), step=epoch)
        mlflow.log_metric("grad_flow_max_min", min(all_max_grads), step=epoch)
        mlflow.log_metric("grad_flow_max_max", max(all_max_grads), step=epoch)

        # Log gradient flow health indicators
        avg_grad_range = max(all_avg_grads) - min(all_avg_grads)
        mlflow.log_metric("grad_flow_range", avg_grad_range, step=epoch)

        # Gradient flow ratio (helps detect vanishing/exploding gradients)
        if min(all_avg_grads) > 0:
            grad_ratio = max(all_avg_grads) / min(all_avg_grads)
            mlflow.log_metric("grad_flow_ratio", grad_ratio, step=epoch)

    return layer_stats


def calculate_f1_score(model: nn.Module, dataloader: DataLoader, device: str = 'cpu', average: str = 'weighted', task_type: str = 'multi_class') -> float:
    """Calculate F1 score for a given model and dataloader (supports both binary and multi-class classification)."""
    model.eval()
    all_predictions = []
    all_targets = []

    with t.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            
            if task_type == 'binary':
                # Binary classification: use sigmoid + threshold
                predictions = t.sigmoid(outputs).squeeze() > 0.5
                predictions = predictions.cpu().numpy()
                targets = y_batch.cpu().numpy()
            else:
                # Multi-class classification: use argmax
                predictions = t.argmax(outputs, dim=1)
                predictions = predictions.cpu().numpy()
                targets = y_batch.cpu().numpy()

            all_predictions.extend(predictions)
            all_targets.extend(targets)

    # For binary classification, use 'binary' average; for multi-class, use specified average
    f1_average = 'binary' if task_type == 'binary' else average
    return f1_score(all_targets, all_predictions, average=f1_average)


def train_model_with_mlflow(
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_features: int,
    num_classes: int,
    task_type: str = 'multi_class',  # 'binary' or 'multi_class'
    epochs: int = 100,
    learning_rate: float = 0.001,
    device: str = 'cpu',
    experiment_name: str = "pytorch_classifier",
    save_artifacts: bool = True
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    Train a PyTorch model with complete MLflow tracking for both binary and multi-class classification.

    Args:
        task_type: 'binary' for binary classification, 'multi_class' for multi-class classification

    Returns:
        Tuple of (trained_model, training_history)
    """

    # Set up MLflow experiment
    mlflow.set_experiment(experiment_name)

    # Create artifacts directory
    if save_artifacts:
        os.makedirs("./mlflow_artifacts", exist_ok=True)

    # Start MLflow run
    with mlflow.start_run():
        # Display MLflow UI instructions for live monitoring
        get_mlflow_ui_url()

        # Determine loss function and output shape based on task type
        if task_type == 'binary':
            output_shape = 1
            criterion = nn.BCEWithLogitsLoss()
            criterion_name = "BCEWithLogitsLoss"
        else:
            output_shape = num_classes
            criterion = nn.CrossEntropyLoss()
            criterion_name = "CrossEntropyLoss"

        # Log hyperparameters
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", train_loader.batch_size)
        mlflow.log_param("input_shape", num_features)
        mlflow.log_param("output_shape", output_shape)
        mlflow.log_param("num_classes", num_classes)
        mlflow.log_param("task_type", task_type)
        mlflow.log_param("hidden_layer_size", 3 * num_features)
        mlflow.log_param("optimizer", "Adam")
        mlflow.log_param("criterion", criterion_name)
        mlflow.log_param("device", device)

        # Initialize model, optimizer, and criterion
        model = Classifier(num_features, output_shape=output_shape)
        model.to(device)
        optimizer = t.optim.Adam(model.parameters(), lr=learning_rate)

        # Lists to store metrics for plotting
        train_losses = []
        val_losses = []
        train_f1_scores = []
        val_f1_scores = []
        train_accuracies = []
        val_accuracies = []

        print("Starting training with MLflow tracking...")
        print(f"Device: {device}")
        print(f"Task type: {task_type}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        if task_type == 'binary':
            print(f"Binary classification: {num_features} features → 1 output")
        else:
            print(f"Multi-class classification: {num_features} features → {num_classes} classes")

        for epoch in range(epochs):
            # Training phase
            model.train()
            epoch_train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for X_train, y_train in train_loader:
                X_train, y_train = X_train.to(device), y_train.to(device)

                optimizer.zero_grad()
                outputs = model(X_train)
                
                if task_type == 'binary':
                    loss = criterion(outputs.squeeze(), y_train)
                    # Calculate training accuracy for binary classification
                    predictions = (t.sigmoid(outputs).squeeze() > 0.5).float()
                    train_correct += (predictions == y_train).sum().item()
                else:
                    loss = criterion(outputs, y_train)
                    # Calculate training accuracy for multi-class classification
                    _, predictions = t.max(outputs.data, 1)
                    train_correct += (predictions == y_train).sum().item()
                    
                loss.backward()
                optimizer.step()
                
                epoch_train_loss += loss.item()
                train_total += y_train.size(0)

            avg_train_loss = epoch_train_loss / len(train_loader)
            train_accuracy = 100.0 * train_correct / train_total
            train_losses.append(avg_train_loss)
            train_accuracies.append(train_accuracy)

            # Validation phase
            model.eval()
            epoch_val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with t.no_grad():
                for X_val, y_val in val_loader:
                    X_val, y_val = X_val.to(device), y_val.to(device)
                    outputs = model(X_val)
                    
                    if task_type == 'binary':
                        val_loss = criterion(outputs.squeeze(), y_val)
                        # Calculate validation accuracy for binary classification
                        predictions = (t.sigmoid(outputs).squeeze() > 0.5).float()
                        val_correct += (predictions == y_val).sum().item()
                    else:
                        val_loss = criterion(outputs, y_val)
                        # Calculate validation accuracy for multi-class classification
                        _, predictions = t.max(outputs.data, 1)
                        val_correct += (predictions == y_val).sum().item()
                    
                    epoch_val_loss += val_loss.item()
                    val_total += y_val.size(0)

            avg_val_loss = epoch_val_loss / len(val_loader)
            val_accuracy = 100.0 * val_correct / val_total
            val_losses.append(avg_val_loss)
            val_accuracies.append(val_accuracy)

            # Calculate F1 scores
            train_f1 = calculate_f1_score(model, train_loader, device, average='weighted', task_type=task_type)
            val_f1 = calculate_f1_score(model, val_loader, device, average='weighted', task_type=task_type)
            train_f1_scores.append(train_f1)
            val_f1_scores.append(val_f1)

            # Log metrics to MLflow
            mlflow.log_metric("train_loss", avg_train_loss, step=epoch)
            mlflow.log_metric("val_loss", avg_val_loss, step=epoch)
            mlflow.log_metric("train_accuracy", train_accuracy, step=epoch)
            mlflow.log_metric("val_accuracy", val_accuracy, step=epoch)
            mlflow.log_metric("train_f1_score", train_f1, step=epoch)
            mlflow.log_metric("val_f1_score", val_f1, step=epoch)

            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f'Epoch {epoch+1}/{epochs}:')
                print(f'  Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
                print(f'  Train Acc: {train_accuracy:.2f}%, Val Acc: {val_accuracy:.2f}%')
                print(f'  Train F1: {train_f1:.4f}, Val F1: {val_f1:.4f}')

            # Track gradient flow every 5 epochs for better live monitoring
            if (epoch + 1) % 5 == 0:
                grad_stats = track_gradient_flow(model.named_parameters(), epoch)
                print(f"  Gradient flow tracked for epoch {epoch + 1}")
                # Print summary of gradient statistics
                if grad_stats:
                    avg_grads = [stats['avg_grad'] for stats in grad_stats.values()]
                    max_grads = [stats['max_grad'] for stats in grad_stats.values()]
                    print(f"  Avg gradient range: [{min(avg_grads):.6f}, {max(avg_grads):.6f}]")
                    print(f"  Max gradient range: [{min(max_grads):.6f}, {max(max_grads):.6f}]")

                    # Live monitoring alert for gradient health
                    grad_ratio = max(avg_grads) / min(avg_grads) if min(avg_grads) > 0 else float('inf')
                    if grad_ratio > 100:
                        print(f"  WARNING: Large gradient ratio detected ({grad_ratio:.2f}) - possible exploding gradients")
                    elif max(avg_grads) < 1e-7:
                        print(f"  WARNING: Very small gradients detected - possible vanishing gradients")

        # Create and save training curves (loss, accuracy, and F1)
        if save_artifacts:
            plt.figure(figsize=(18, 4))

            # Loss curves
            plt.subplot(1, 3, 1)
            plt.plot(range(1, epochs + 1), train_losses, 'b-', label='Training Loss', linewidth=2)
            plt.plot(range(1, epochs + 1), val_losses, 'r-', label='Validation Loss', linewidth=2)
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training and Validation Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # Accuracy curves
            plt.subplot(1, 3, 2)
            plt.plot(range(1, epochs + 1), train_accuracies, 'b-', label='Training Accuracy', linewidth=2)
            plt.plot(range(1, epochs + 1), val_accuracies, 'r-', label='Validation Accuracy', linewidth=2)
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy (%)')
            plt.title('Training and Validation Accuracy')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # F1 Score curves
            plt.subplot(1, 3, 3)
            plt.plot(range(1, epochs + 1), train_f1_scores, 'b-', label='Training F1', linewidth=2)
            plt.plot(range(1, epochs + 1), val_f1_scores, 'r-', label='Validation F1', linewidth=2)
            plt.xlabel('Epoch')
            plt.ylabel('F1 Score')
            plt.title('Training and Validation F1 Score')
            plt.legend()
            plt.grid(True, alpha=0.3)

            plt.tight_layout()

            # Save training curves as artifact
            training_curves_path = "./mlflow_artifacts/training_curves.png"
            plt.savefig(training_curves_path, dpi=150, bbox_inches='tight')
            mlflow.log_artifact(training_curves_path)
            plt.show()

        # Log model
        mlflow.pytorch.log_model(model, "pytorch_classifier")

        # Log final metrics
        final_train_loss = train_losses[-1]
        final_val_loss = val_losses[-1]
        final_train_accuracy = train_accuracies[-1]
        final_val_accuracy = val_accuracies[-1]
        final_train_f1 = train_f1_scores[-1]
        final_val_f1 = val_f1_scores[-1]

        mlflow.log_metric("final_train_loss", final_train_loss)
        mlflow.log_metric("final_val_loss", final_val_loss)
        mlflow.log_metric("final_train_accuracy", final_train_accuracy)
        mlflow.log_metric("final_val_accuracy", final_val_accuracy)
        mlflow.log_metric("final_train_f1", final_train_f1)
        mlflow.log_metric("final_val_f1", final_val_f1)

        # Print final results
        print(f"\n{'='*50}")
        print("FINAL RESULTS")
        print(f"{'='*50}")
        print(f"Final Training Loss: {final_train_loss:.4f}")
        print(f"Final Validation Loss: {final_val_loss:.4f}")
        print(f"Final Training Accuracy: {final_train_accuracy:.2f}%")
        print(f"Final Validation Accuracy: {final_val_accuracy:.2f}%")
        print(f"Final Training F1 Score: {final_train_f1:.4f}")
        print(f"Final Validation F1 Score: {final_val_f1:.4f}")
        print(f"\nMLflow Run ID: {mlflow.active_run().info.run_id}")
        print(f"Experiment tracking completed!")
        print(f"{'='*50}")

        # Prepare training history
        training_history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_accuracies': train_accuracies,
            'val_accuracies': val_accuracies,
            'train_f1_scores': train_f1_scores,
            'val_f1_scores': val_f1_scores
        }

        return model, training_history


def get_mlflow_ui_url():
    """
    Print instructions for accessing MLflow UI to monitor gradient flow live.
    """
    print("\n" + "="*70)
    print("MLflow Live Gradient Flow Monitoring")
    print("="*70)
    print("To monitor gradient flow in real-time:")
    print("1. Open a new terminal")
    print("2. Navigate to your project directory:")
    print(f"   cd {os.getcwd()}")
    print("3. Start MLflow UI:")
    print("   mlflow ui")
    print("4. Open browser to: http://localhost:5000")
    print("5. Click on your experiment run to see live metrics")
    print("\nKey gradient flow metrics to watch:")
    print("- grad_flow_avg_mean: Overall gradient magnitude")
    print("- grad_flow_ratio: Gradient ratio (>100 = exploding, <0.01 = vanishing)")
    print("- grad_flow_range: Gradient variation across layers")
    print("- Individual layer gradients: grad_avg_[layer_name]")
    print("="*70 + "\n")


def main(dataset: str = "adult"):
    """
    Main training pipeline that supports both datasets.
    
    Args:
        dataset: 'adult' for Adult Census dataset or 'bank' for Bank Marketing dataset
    """
    print("="*60)
    if dataset.lower() == "bank":
        print("BANK MARKETING CLASSIFICATION - MLFLOW TRAINING")
        print("="*60)
        
        # Prepare bank marketing data
        train_loader, val_loader, num_features, data_info = prepare_bank_data(
            batch_size=32,
            train_split=0.8,
            random_seed=42
        )
        
        task_type = "binary"
        num_classes = 2  # Binary classification
        experiment_name = "bank_marketing_pytorch_classifier"
        
    else:  # Default to adult dataset
        print("ADULT CENSUS NATIVE COUNTRY CLASSIFICATION - MLFLOW TRAINING")
        print("="*60)
        
        # Prepare adult census data
        train_loader, val_loader, num_features, data_info = prepare_adult_data(
            batch_size=32,
            train_split=0.8
        )
        
        task_type = "multi_class"
        num_classes = data_info['num_classes']
        experiment_name = "adult_census_native_country_classifier"

    # Train model
    device = 'cuda' if t.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    print(f"Dataset: {dataset.upper()}")
    print(f"Task type: {task_type}")

    model, history = train_model_with_mlflow(
        train_loader=train_loader,
        val_loader=val_loader,
        num_features=num_features,
        num_classes=num_classes,
        task_type=task_type,
        epochs=100,
        learning_rate=0.001,
        device=device,
        experiment_name=experiment_name,
        save_artifacts=True
    )

    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    print(f"✅ Data prepared: {data_info['train_samples']} train, {data_info['val_samples']} val samples")
    if task_type == "binary":
        print(f"✅ Model trained: {num_features} features → 1 output (binary classification)")
        print(f"✅ Task: Bank marketing prediction")
    else:
        print(f"✅ Model trained: {num_features} features → {num_classes} classes")
        print(f"✅ Task: Native country classification")
    print(f"✅ MLflow tracking: All metrics and artifacts saved")
    print(f"✅ Ready for deployment!")
    print("="*60)

    return model, history, data_info


def overfit_single_batch(
    train_loader: DataLoader,
    num_features: int,
    num_classes: int,
    task_type: str = 'multi_class',  # 'binary' or 'multi_class'
    epochs: int = 50,
    learning_rate: float = 0.01,
    device: str = 'cpu',
    experiment_name: str = "minibatch_overfit_test"
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    Overfit a model to a single minibatch to test if everything is set up correctly.
    This is a sanity check to ensure the model can learn and all components work.

    Args:
        train_loader: DataLoader for training data
        num_features: Number of input features
        epochs: Number of epochs to overfit (default: 50)
        learning_rate: Learning rate for optimization (default: 0.01, higher for quick overfitting)
        device: Device to run on ('cpu' or 'cuda')
        experiment_name: MLflow experiment name

    Returns:
        Tuple of (trained_model, training_history)
    """

    print("\n" + "="*70)
    print("MINIBATCH OVERFITTING TEST")
    print("="*70)
    print("Testing if the model can overfit to a single batch...")
    print("This verifies that:")
    print("✓ Model architecture is correct")
    print("✓ Loss function works properly")
    print("✓ Gradients flow correctly")
    print("✓ Optimizer updates parameters")
    print("✓ MLflow tracking functions")
    print("="*70)

    # Set up MLflow experiment
    mlflow.set_experiment(experiment_name)

    # Get a single batch for overfitting
    single_batch_X, single_batch_y = next(iter(train_loader))
    single_batch_X, single_batch_y = single_batch_X.to(device), single_batch_y.to(device)

    print(f"Single batch shape: {single_batch_X.shape}")
    print(f"Target shape: {single_batch_y.shape}")
    print(f"Number of classes: {num_classes}")
    print(f"Target distribution: {[(single_batch_y == i).sum().item() for i in range(num_classes)]}")

    # Start MLflow run
    with mlflow.start_run():
        # Log hyperparameters
        mlflow.log_param("test_type", "single_batch_overfit")
        mlflow.log_param("task_type", task_type)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", len(single_batch_X))
        mlflow.log_param("input_shape", num_features)
        mlflow.log_param("num_classes", num_classes)

        # Determine model architecture and loss function based on task type
        if task_type == 'binary':
            output_shape = 1
            criterion = nn.BCEWithLogitsLoss()
            criterion_name = "BCEWithLogitsLoss"
        else:
            output_shape = num_classes
            criterion = nn.CrossEntropyLoss()
            criterion_name = "CrossEntropyLoss"

        mlflow.log_param("output_shape", output_shape)
        mlflow.log_param("hidden_layer_size", 3 * num_features)
        mlflow.log_param("optimizer", "Adam")
        mlflow.log_param("criterion", criterion_name)
        mlflow.log_param("device", device)

        # Initialize model, optimizer, and criterion
        model = Classifier(num_features, output_shape=output_shape)
        model.to(device)
        optimizer = t.optim.Adam(model.parameters(), lr=learning_rate)

        # Lists to store metrics
        losses = []
        accuracies = []

        print("\nStarting single batch overfitting...")
        print(f"Device: {device}")
        print(f"Task type: {task_type}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

        # Initial prediction (before training)
        model.eval()
        with t.no_grad():
            initial_output = model(single_batch_X)
            if task_type == 'binary':
                initial_loss = criterion(initial_output.squeeze(), single_batch_y)
                initial_predictions = (t.sigmoid(initial_output).squeeze() > 0.5).float()
            else:
                initial_loss = criterion(initial_output, single_batch_y)
                _, initial_predictions = t.max(initial_output, 1)
            initial_accuracy = (initial_predictions == single_batch_y).float().mean()

        print(f"Initial loss: {initial_loss.item():.4f}")
        print(f"Initial accuracy: {initial_accuracy.item():.4f}")

        # Training loop
        for epoch in range(epochs):
            model.train()

            # Forward pass
            optimizer.zero_grad()
            outputs = model(single_batch_X)
            
            if task_type == 'binary':
                loss = criterion(outputs.squeeze(), single_batch_y)
            else:
                loss = criterion(outputs, single_batch_y)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Calculate accuracy
            model.eval()
            with t.no_grad():
                if task_type == 'binary':
                    predictions = (t.sigmoid(outputs).squeeze() > 0.5).float()
                else:
                    _, predictions = t.max(outputs, 1)
                accuracy = (predictions == single_batch_y).float().mean()

            # Store metrics
            losses.append(loss.item())
            accuracies.append(accuracy.item())

            # Log to MLflow
            mlflow.log_metric("batch_loss", loss.item(), step=epoch)
            mlflow.log_metric("batch_accuracy", accuracy.item(), step=epoch)

            # Track gradients every 10 epochs
            if (epoch + 1) % 10 == 0:
                grad_stats = track_gradient_flow(model.named_parameters(), epoch)

            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f'Epoch {epoch+1}/{epochs}: Loss: {loss.item():.6f}, Accuracy: {accuracy.item():.4f}')

                # Check if overfitting is successful
                if accuracy.item() > 0.95:
                    print(f"✅ SUCCESS: Model successfully overfitted at epoch {epoch+1}!")
                    break

        # Final evaluation
        final_loss = losses[-1]
        final_accuracy = accuracies[-1]

        # Log final metrics
        mlflow.log_metric("final_batch_loss", final_loss)
        mlflow.log_metric("final_batch_accuracy", final_accuracy)
        mlflow.log_metric("loss_reduction", initial_loss.item() - final_loss)
        mlflow.log_metric("accuracy_improvement", final_accuracy - initial_accuracy.item())

        # Log model
        mlflow.pytorch.log_model(model, "overfitted_model")

        # Print results
        print(f"\n{'='*50}")
        print("OVERFITTING TEST RESULTS")
        print(f"{'='*50}")
        print(f"Initial Loss: {initial_loss.item():.6f} → Final Loss: {final_loss:.6f}")
        print(f"Initial Accuracy: {initial_accuracy.item():.4f} → Final Accuracy: {final_accuracy:.4f}")
        print(f"Loss Reduction: {initial_loss.item() - final_loss:.6f}")
        print(f"Accuracy Improvement: {final_accuracy - initial_accuracy.item():.4f}")

        # Determine test result
        if final_accuracy > 0.9:
            print(f"✅ TEST PASSED: Model can overfit successfully!")
            print(f"✅ Setup is working correctly!")
        elif final_accuracy > 0.7:
            print(f"⚠️  TEST PARTIAL: Model learning but not fully overfitting")
            print(f"   Consider increasing learning rate or epochs")
        else:
            print(f"❌ TEST FAILED: Model not learning properly")
            print(f"   Check model architecture, loss function, or data")

        print(f"\nMLflow Run ID: {mlflow.active_run().info.run_id}")
        print(f"{'='*50}")

        # Prepare training history
        training_history = {
            'losses': losses,
            'accuracies': accuracies,
            'initial_loss': initial_loss.item(),
            'initial_accuracy': initial_accuracy.item()
        }

        return model, training_history


def test_setup(dataset: str = "adult"):
    """
    Quick test to verify everything is set up correctly by overfitting to a single batch.
    
    Args:
        dataset: 'adult' for Adult Census dataset or 'bank' for Bank Marketing dataset
    """
    print("="*60)
    print("SETUP VERIFICATION TEST")
    print("="*60)

    if dataset.lower() == "bank":
        # Prepare bank marketing data
        train_loader, val_loader, num_features, data_info = prepare_bank_data(
            batch_size=32,
            train_split=0.8,
            random_seed=42
        )
        task_type = "binary"
        num_classes = 2
    else:
        # Prepare adult census data
        train_loader, val_loader, num_features, data_info = prepare_adult_data(
            batch_size=32,
            train_split=0.8
        )
        task_type = "multi_class"
        num_classes = data_info['num_classes']

    # Test with single batch overfitting
    device = 'cuda' if t.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    print(f"Dataset: {dataset.upper()}")
    print(f"Task type: {task_type}")

    model, history = overfit_single_batch(
        train_loader=train_loader,
        num_features=num_features,
        num_classes=num_classes,
        task_type=task_type,
        epochs=50,
        learning_rate=0.01,  # Higher learning rate for quick overfitting
        device=device,
        experiment_name="setup_verification_test"
    )

    return model, history, data_info


if __name__ == "__main__":
    import sys

    # Parse command line arguments
    dataset = "adult"  # default
    if len(sys.argv) > 1:
        if sys.argv[1] == "--test":
            print("Running setup verification test...")
            # Check for dataset argument
            if len(sys.argv) > 2:
                dataset = sys.argv[2]
            print(f"Using dataset: {dataset.upper()}")
            model, history, data_info = test_setup(dataset=dataset)
        elif sys.argv[1] in ["adult", "bank"]:
            dataset = sys.argv[1]
            print("Running full training pipeline...")
            print(f"Using dataset: {dataset.upper()}")
            model, history, data_info = main(dataset=dataset)
        else:
            print("Usage:")
            print("  python train_model.py [adult|bank]        # Full training")
            print("  python train_model.py --test [adult|bank] # Setup verification")
            print("  python train_model.py                     # Full training with adult dataset (default)")
            sys.exit(1)
    else:
        print("Running full training pipeline...")
        print(f"Using dataset: {dataset.upper()} (default)")
        print("(Use 'python train_model.py --help' for usage options)")
        model, history, data_info = main(dataset=dataset)

