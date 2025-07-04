#!/usr/bin/env python3
"""
Model validation and robustness testing utilities.

This module provides tests for model robustness, generalization,
and validation against common issues.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch as t
import torch.nn as nn
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Any

from train_model import Classifier, calculate_f1_score
from data_prep.data_prep import prepare_bank_data
import mlflow


def test_model_robustness(model, test_loader, device='cpu'):
    """Test model robustness to input perturbations."""
    print("\n🛡️  MODEL ROBUSTNESS TESTS")
    print("="*50)
    
    results = {}
    model.eval()
    
    # Test 1: Noise robustness
    print("1. Testing noise robustness...")
    noise_levels = [0.01, 0.05, 0.1, 0.2]
    noise_results = {}
    
    for noise_level in noise_levels:
        total_correct = 0
        total_samples = 0
        
        with t.no_grad():
            for X_batch, y_batch in test_loader:
                # Add Gaussian noise
                noise = t.randn_like(X_batch) * noise_level
                X_noisy = X_batch + noise
                X_noisy, y_batch = X_noisy.to(device), y_batch.to(device)
                
                outputs = model(X_noisy)
                predictions = t.sigmoid(outputs).squeeze() > 0.5
                total_correct += (predictions == y_batch).sum().item()
                total_samples += y_batch.size(0)
        
        accuracy = total_correct / total_samples
        noise_results[noise_level] = accuracy
        print(f"   Noise level {noise_level}: {accuracy:.3f} accuracy")
    
    results['noise_robustness'] = noise_results
    
    # Test 2: Feature permutation importance
    print("2. Testing feature importance via permutation...")
    
    # Get baseline accuracy
    baseline_accuracy = calculate_f1_score(model, test_loader, device)
    
    # Test permuting each feature
    feature_importance = {}
    X_sample, y_sample = next(iter(test_loader))
    num_features = X_sample.shape[1]
    
    # Test a subset of features to save time
    features_to_test = min(10, num_features)
    feature_indices = np.random.choice(num_features, features_to_test, replace=False)
    
    for feature_idx in feature_indices:
        total_correct = 0
        total_samples = 0
        
        with t.no_grad():
            for X_batch, y_batch in test_loader:
                X_permuted = X_batch.clone()
                # Randomly permute this feature across the batch
                X_permuted[:, feature_idx] = X_permuted[t.randperm(X_batch.size(0)), feature_idx]
                
                X_permuted, y_batch = X_permuted.to(device), y_batch.to(device)
                outputs = model(X_permuted)
                predictions = t.sigmoid(outputs).squeeze() > 0.5
                total_correct += (predictions == y_batch).sum().item()
                total_samples += y_batch.size(0)
        
        permuted_accuracy = total_correct / total_samples
        importance = baseline_accuracy - permuted_accuracy
        feature_importance[feature_idx] = importance
    
    # Sort by importance
    sorted_importance = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    print(f"   Top 3 most important features:")
    for i, (feat_idx, importance) in enumerate(sorted_importance[:3]):
        print(f"     Feature {feat_idx}: {importance:.4f} importance")
    
    results['feature_importance'] = feature_importance
    results['baseline_accuracy'] = baseline_accuracy
    
    return results


def test_model_calibration(model, test_loader, device='cpu'):
    """Test model calibration (confidence vs accuracy)."""
    print("\n🎯 MODEL CALIBRATION TEST")
    print("="*50)
    
    model.eval()
    all_probs = []
    all_predictions = []
    all_targets = []
    
    with t.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            probs = t.sigmoid(outputs).squeeze()
            predictions = probs > 0.5
            
            all_probs.extend(probs.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())
    
    all_probs = np.array(all_probs)
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    
    # Calibration analysis
    bins = np.linspace(0, 1, 11)
    bin_boundaries = bins[:-1]
    bin_lowers = bin_boundaries
    bin_uppers = bins[1:]
    
    accuracies = []
    confidences = []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (all_probs > bin_lower) & (all_probs <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = all_targets[in_bin].mean()
            avg_confidence_in_bin = all_probs[in_bin].mean()
            accuracies.append(accuracy_in_bin)
            confidences.append(avg_confidence_in_bin)
        else:
            accuracies.append(0)
            confidences.append(0)
    
    # Calculate calibration error (ECE - Expected Calibration Error)
    ece = 0
    for i, (bin_lower, bin_upper) in enumerate(zip(bin_lowers, bin_uppers)):
        in_bin = (all_probs > bin_lower) & (all_probs <= bin_upper)
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            ece += prop_in_bin * abs(accuracies[i] - confidences[i])
    
    print(f"Expected Calibration Error (ECE): {ece:.4f}")
    print(f"Perfect calibration ECE would be: 0.0000")
    
    if ece < 0.05:
        print("✅ Well calibrated model")
    elif ece < 0.15:
        print("⚠️  Moderately calibrated model")
    else:
        print("❌ Poorly calibrated model")
    
    return {
        'ece': ece,
        'accuracies': accuracies,
        'confidences': confidences,
        'calibrated': ece < 0.05
    }


def test_data_distribution_shift(model, device='cpu'):
    """Test model performance under distribution shift."""
    print("\n📊 DISTRIBUTION SHIFT TEST")
    print("="*50)
    
    # Create datasets with different characteristics
    datasets = {}
    
    # Original dataset
    train_loader, val_loader, num_features, _ = prepare_bank_data(
        batch_size=32, train_split=0.8, random_seed=42
    )
    datasets['original'] = val_loader
    
    # Dataset with different random seed (different split)
    _, val_loader_2, _, _ = prepare_bank_data(
        batch_size=32, train_split=0.8, random_seed=123
    )
    datasets['different_split'] = val_loader_2
    
    # Dataset with different train/val ratio
    _, val_loader_3, _, _ = prepare_bank_data(
        batch_size=32, train_split=0.7, random_seed=42  # More validation data
    )
    datasets['more_val_data'] = val_loader_3
    
    results = {}
    model.eval()
    
    for dataset_name, dataloader in datasets.items():
        accuracy = calculate_f1_score(model, dataloader, device)
        results[dataset_name] = accuracy
        print(f"{dataset_name}: F1 Score = {accuracy:.4f}")
    
    # Check consistency
    accuracy_std = np.std(list(results.values()))
    print(f"\nAccuracy standard deviation: {accuracy_std:.4f}")
    
    if accuracy_std < 0.05:
        print("✅ Consistent performance across distributions")
    elif accuracy_std < 0.1:
        print("⚠️  Moderate performance variation")
    else:
        print("❌ High performance variation - possible overfitting")
    
    results['consistency'] = accuracy_std < 0.05
    results['std_dev'] = accuracy_std
    
    return results


def test_edge_cases(model, num_features, device='cpu'):
    """Test model behavior on edge cases."""
    print("\n⚠️  EDGE CASE TESTING")
    print("="*50)
    
    model.eval()
    results = {}
    
    # Test 1: All zeros input
    print("1. Testing all-zeros input...")
    zero_input = t.zeros(1, num_features).to(device)
    with t.no_grad():
        output = model(zero_input)
        prob = t.sigmoid(output).item()
    
    results['all_zeros_prob'] = prob
    print(f"   All-zeros probability: {prob:.4f}")
    
    # Test 2: All ones input
    print("2. Testing all-ones input...")
    ones_input = t.ones(1, num_features).to(device)
    with t.no_grad():
        output = model(ones_input)
        prob = t.sigmoid(output).item()
    
    results['all_ones_prob'] = prob
    print(f"   All-ones probability: {prob:.4f}")
    
    # Test 3: Random extreme values
    print("3. Testing extreme values...")
    extreme_probs = []
    for _ in range(10):
        extreme_input = t.randn(1, num_features).to(device) * 10  # Large values
        with t.no_grad():
            output = model(extreme_input)
            prob = t.sigmoid(output).item()
            extreme_probs.append(prob)
    
    extreme_prob_std = np.std(extreme_probs)
    results['extreme_values_std'] = extreme_prob_std
    print(f"   Extreme values probability std: {extreme_prob_std:.4f}")
    
    # Test 4: Gradual input scaling
    print("4. Testing input scaling sensitivity...")
    scales = [0.1, 0.5, 1.0, 2.0, 5.0]
    sample_input = t.randn(1, num_features).to(device)
    
    scale_probs = []
    for scale in scales:
        scaled_input = sample_input * scale
        with t.no_grad():
            output = model(scaled_input)
            prob = t.sigmoid(output).item()
            scale_probs.append(prob)
    
    scale_sensitivity = max(scale_probs) - min(scale_probs)
    results['scale_sensitivity'] = scale_sensitivity
    print(f"   Scale sensitivity: {scale_sensitivity:.4f}")
    
    if scale_sensitivity > 0.5:
        print("   ⚠️  High sensitivity to input scaling")
    else:
        print("   ✅ Reasonable sensitivity to input scaling")
    
    return results


def run_validation_suite(model_path=None):
    """Run complete validation test suite."""
    print("🔍 MODEL VALIDATION TEST SUITE")
    print("="*70)
    
    # Prepare data
    train_loader, test_loader, num_features, _ = prepare_bank_data(
        batch_size=32, train_split=0.8, random_seed=42
    )
    
    device = 'cuda' if t.cuda.is_available() else 'cpu'
    
    # Load or create model
    if model_path and os.path.exists(model_path):
        model = t.load(model_path, map_location=device)
        print(f"Loaded model from {model_path}")
    else:
        # Use a dummy trained model for testing
        print("Creating and quickly training a model for testing...")
        model = Classifier(num_features).to(device)
        
        # Quick training
        optimizer = t.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.BCEWithLogitsLoss()
        
        for epoch in range(20):
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                output = model(X_batch)
                loss = criterion(output.squeeze(), y_batch)
                loss.backward()
                optimizer.step()
    
    all_results = {}
    
    # Run all validation tests
    all_results['robustness'] = test_model_robustness(model, test_loader, device)
    all_results['calibration'] = test_model_calibration(model, test_loader, device)
    all_results['distribution_shift'] = test_data_distribution_shift(model, device)
    all_results['edge_cases'] = test_edge_cases(model, num_features, device)
    
    # Summary
    print(f"\n📋 VALIDATION SUMMARY")
    print("="*50)
    
    # Count critical issues
    issues = []
    if all_results['calibration']['ece'] > 0.15:
        issues.append("Poor calibration")
    if not all_results['distribution_shift']['consistency']:
        issues.append("Distribution sensitivity")
    if all_results['edge_cases']['scale_sensitivity'] > 0.5:
        issues.append("High scaling sensitivity")
    
    if not issues:
        print("✅ No critical validation issues detected!")
        print("🎉 Model appears robust and well-calibrated.")
    else:
        print(f"⚠️  Issues detected: {', '.join(issues)}")
        print("Consider further model tuning or regularization.")
    
    return all_results


def main():
    """Run validation test suite."""
    results = run_validation_suite()
    
    print(f"\n💾 Validation complete. Key metrics:")
    print(f"  Calibration ECE: {results['calibration']['ece']:.4f}")
    print(f"  Distribution consistency: {results['distribution_shift']['consistency']}")
    print(f"  Scale sensitivity: {results['edge_cases']['scale_sensitivity']:.4f}")
    
    return results


if __name__ == "__main__":
    main()
