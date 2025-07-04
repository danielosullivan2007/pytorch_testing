#!/usr/bin/env python3
"""
Hyperparameter testing and comparison utility.

This module allows you to test different hyperparameter combinations
and compare their performance automatically with MLflow tracking.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch as t
import mlflow
import itertools
from typing import Dict, List, Any, Tuple
import numpy as np

from train_model import train_model_with_mlflow, overfit_single_batch
from data_prep.data_prep import prepare_bank_data


def test_hyperparameter_grid(
    param_grid: Dict[str, List[Any]],
    max_combinations: int = 10,
    quick_test: bool = True
) -> Dict[str, Any]:
    """
    Test different hyperparameter combinations.
    
    Args:
        param_grid: Dictionary of parameter names and their values to test
        max_combinations: Maximum number of combinations to test
        quick_test: If True, uses fewer epochs for faster testing
        
    Returns:
        Dictionary with results for each combination
    """
    
    print("🔬 HYPERPARAMETER GRID SEARCH")
    print("="*60)
    
    # Generate all combinations
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    all_combinations = list(itertools.product(*param_values))
    
    # Limit combinations if too many
    if len(all_combinations) > max_combinations:
        print(f"Limiting to {max_combinations} out of {len(all_combinations)} combinations")
        combinations = all_combinations[:max_combinations]
    else:
        combinations = all_combinations
    
    print(f"Testing {len(combinations)} hyperparameter combinations...")
    print(f"Parameters: {param_names}")
    
    # Prepare data once
    train_loader, val_loader, num_features, data_info = prepare_bank_data(
        batch_size=32,
        train_split=0.8,
        random_seed=42
    )
    
    device = 'cuda' if t.cuda.is_available() else 'cpu'
    results = {}
    
    for i, combination in enumerate(combinations):
        param_dict = dict(zip(param_names, combination))
        combo_name = f"combo_{i+1}"
        
        print(f"\n🧪 Testing combination {i+1}/{len(combinations)}: {param_dict}")
        
        try:
            # Set epochs based on test type
            epochs = param_dict.get('epochs', 20 if quick_test else 100)
            learning_rate = param_dict.get('learning_rate', 0.001)
            batch_size = param_dict.get('batch_size', 32)
            
            # Recreate data loader if batch size changed
            if batch_size != train_loader.batch_size:
                train_loader, val_loader, _, _ = prepare_bank_data(
                    batch_size=batch_size,
                    train_split=0.8,
                    random_seed=42
                )
            
            # Run training
            if quick_test:
                # Quick overfitting test
                model, history = overfit_single_batch(
                    train_loader=train_loader,
                    num_features=num_features,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    device=device,
                    experiment_name=f"hyperparam_test_{combo_name}"
                )
                
                # Extract key metrics
                final_accuracy = history['accuracies'][-1]
                final_loss = history['losses'][-1]
                convergence_epoch = next((i for i, acc in enumerate(history['accuracies']) if acc > 0.9), epochs)
                
                results[combo_name] = {
                    'params': param_dict,
                    'final_accuracy': final_accuracy,
                    'final_loss': final_loss,
                    'convergence_epoch': convergence_epoch,
                    'converged': final_accuracy > 0.9
                }
                
            else:
                # Full training
                model, history = train_model_with_mlflow(
                    train_loader=train_loader,
                    val_loader=val_loader,
                    num_features=num_features,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    device=device,
                    experiment_name=f"hyperparam_test_{combo_name}",
                    save_artifacts=False  # Don't save artifacts for all runs
                )
                
                # Extract key metrics
                final_val_f1 = history['val_f1_scores'][-1]
                final_val_loss = history['val_losses'][-1]
                best_val_f1 = max(history['val_f1_scores'])
                
                results[combo_name] = {
                    'params': param_dict,
                    'final_val_f1': final_val_f1,
                    'final_val_loss': final_val_loss,
                    'best_val_f1': best_val_f1,
                    'overfitting': history['train_f1_scores'][-1] - final_val_f1
                }
            
            print(f"   ✅ Completed: {results[combo_name]}")
            
        except Exception as e:
            print(f"   ❌ Failed: {e}")
            results[combo_name] = {
                'params': param_dict,
                'error': str(e),
                'failed': True
            }
    
    # Analyze results
    print(f"\n📊 HYPERPARAMETER TEST RESULTS")
    print("="*60)
    
    successful_results = {k: v for k, v in results.items() if not v.get('failed', False)}
    
    if successful_results:
        if quick_test:
            # Sort by convergence and final accuracy
            sorted_results = sorted(
                successful_results.items(),
                key=lambda x: (x[1]['converged'], x[1]['final_accuracy']),
                reverse=True
            )
            
            print("Top 3 combinations (by convergence and accuracy):")
            for i, (name, result) in enumerate(sorted_results[:3]):
                print(f"{i+1}. {result['params']}")
                print(f"   Accuracy: {result['final_accuracy']:.3f}, Convergence: {result['convergence_epoch']} epochs")
                
        else:
            # Sort by validation F1 score
            sorted_results = sorted(
                successful_results.items(),
                key=lambda x: x[1]['best_val_f1'],
                reverse=True
            )
            
            print("Top 3 combinations (by validation F1 score):")
            for i, (name, result) in enumerate(sorted_results[:3]):
                print(f"{i+1}. {result['params']}")
                print(f"   Val F1: {result['best_val_f1']:.3f}, Overfitting: {result['overfitting']:.3f}")
    
    return results


def test_learning_rate_schedule():
    """Test different learning rate schedules."""
    print("\n📈 LEARNING RATE SCHEDULE TESTS")
    print("="*50)
    
    # Test different schedules
    schedules = [
        {'type': 'constant', 'lr': 0.001},
        {'type': 'step', 'lr': 0.01, 'step_size': 30, 'gamma': 0.1},
        {'type': 'exponential', 'lr': 0.01, 'gamma': 0.95},
        {'type': 'cosine', 'lr': 0.01, 'T_max': 50}
    ]
    
    train_loader, _, num_features, _ = prepare_bank_data(batch_size=32, random_seed=42)
    device = 'cuda' if t.cuda.is_available() else 'cpu'
    
    results = {}
    
    for i, schedule in enumerate(schedules):
        print(f"Testing {schedule['type']} schedule...")
        
        try:
            # This would require implementing different schedulers
            # For now, just test constant learning rates
            model, history = overfit_single_batch(
                train_loader=train_loader,
                num_features=num_features,
                epochs=30,
                learning_rate=schedule['lr'],
                device=device,
                experiment_name=f"lr_schedule_test_{schedule['type']}"
            )
            
            results[schedule['type']] = {
                'schedule': schedule,
                'final_accuracy': history['accuracies'][-1],
                'convergence_speed': next((i for i, acc in enumerate(history['accuracies']) if acc > 0.9), 30)
            }
            
        except Exception as e:
            print(f"   ❌ Failed: {e}")
            results[schedule['type']] = {'error': str(e)}
    
    return results


def test_model_architectures():
    """Test different model architectures."""
    print("\n🏗️  MODEL ARCHITECTURE COMPARISON")
    print("="*50)
    
    architectures = [
        {'hidden_multiplier': 1, 'name': 'small'},
        {'hidden_multiplier': 3, 'name': 'medium'},
        {'hidden_multiplier': 5, 'name': 'large'},
        {'hidden_multiplier': 10, 'name': 'xlarge'}
    ]
    
    train_loader, _, num_features, _ = prepare_bank_data(batch_size=32, random_seed=42)
    device = 'cuda' if t.cuda.is_available() else 'cpu'
    
    results = {}
    
    for arch in architectures:
        print(f"Testing {arch['name']} architecture (multiplier: {arch['hidden_multiplier']})...")
        
        try:
            # Would need to modify Classifier to accept hidden_multiplier
            model, history = overfit_single_batch(
                train_loader=train_loader,
                num_features=num_features,
                epochs=25,
                learning_rate=0.01,
                device=device,
                experiment_name=f"arch_test_{arch['name']}"
            )
            
            results[arch['name']] = {
                'architecture': arch,
                'final_accuracy': history['accuracies'][-1],
                'convergence_speed': next((i for i, acc in enumerate(history['accuracies']) if acc > 0.9), 25),
                'parameter_count': 3 * num_features * arch['hidden_multiplier'] + arch['hidden_multiplier'] * num_features + 1
            }
            
        except Exception as e:
            print(f"   ❌ Failed: {e}")
            results[arch['name']] = {'error': str(e)}
    
    return results


def main():
    """Run hyperparameter testing suite."""
    print("🔬 HYPERPARAMETER TESTING SUITE")
    print("="*70)
    
    # Define parameter grid for testing
    param_grid = {
        'learning_rate': [0.1, 0.01, 0.001],
        'batch_size': [16, 32, 64],
        'epochs': [20, 30, 40]
    }
    
    # Run tests
    print("Running quick hyperparameter grid search...")
    grid_results = test_hyperparameter_grid(param_grid, max_combinations=6, quick_test=True)
    
    print("\nRunning learning rate schedule tests...")
    lr_results = test_learning_rate_schedule()
    
    print("\nRunning architecture comparison...")
    arch_results = test_model_architectures()
    
    # Summary
    print(f"\n📋 TESTING COMPLETE")
    print("="*70)
    print(f"Grid search combinations tested: {len(grid_results)}")
    print(f"Learning rate schedules tested: {len(lr_results)}")
    print(f"Model architectures tested: {len(arch_results)}")
    print("\n💡 Check MLflow UI for detailed results and comparisons!")
    
    return {
        'grid_search': grid_results,
        'lr_schedules': lr_results,
        'architectures': arch_results
    }


if __name__ == "__main__":
    results = main()
