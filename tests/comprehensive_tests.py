#!/usr/bin/env python3
"""
Comprehensive testing suite for PyTorch neural network training pipeline.

This module provides various tests to validate different aspects of the training setup:
1. Data integrity tests
2. Model architecture tests  
3. Training stability tests
4. Gradient flow tests
5. Performance benchmarks
6. Memory usage tests
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch as t
import torch.nn as nn
import numpy as np
import time
import psutil
import gc
from typing import Dict, List, Tuple, Any

from train_model import Classifier, track_gradient_flow, overfit_single_batch
from data_prep.data_prep import prepare_bank_data
import mlflow


def test_data_integrity(train_loader, val_loader, num_features):
    """Test data integrity and consistency."""
    print("\n🔍 DATA INTEGRITY TESTS")
    print("="*50)
    
    results = {}
    
    # Test 1: Check for NaN values
    print("1. Checking for NaN values...")
    nan_count = 0
    inf_count = 0
    total_samples = 0
    
    for X_batch, y_batch in train_loader:
        nan_count += t.isnan(X_batch).sum().item() + t.isnan(y_batch).sum().item()
        inf_count += t.isinf(X_batch).sum().item() + t.isinf(y_batch).sum().item()
        total_samples += X_batch.shape[0]
    
    results['nan_values'] = nan_count
    results['inf_values'] = inf_count
    results['total_samples_checked'] = total_samples
    
    if nan_count == 0 and inf_count == 0:
        print(f"   ✅ No NaN or Inf values found in {total_samples} samples")
    else:
        print(f"   ❌ Found {nan_count} NaN and {inf_count} Inf values")
    
    # Test 2: Feature consistency
    print("2. Checking feature dimensions...")
    feature_dims = []
    for X_batch, _ in train_loader:
        feature_dims.append(X_batch.shape[1])
    
    if all(dim == num_features for dim in feature_dims):
        print(f"   ✅ All batches have consistent {num_features} features")
        results['feature_consistency'] = True
    else:
        print(f"   ❌ Inconsistent feature dimensions: {set(feature_dims)}")
        results['feature_consistency'] = False
    
    # Test 3: Target distribution
    print("3. Analyzing target distribution...")
    all_targets = []
    for _, y_batch in train_loader:
        all_targets.extend(y_batch.cpu().numpy())
    
    unique_targets = np.unique(all_targets)
    target_counts = np.bincount(np.array(all_targets, dtype=int))
    
    results['unique_targets'] = unique_targets.tolist()
    results['target_distribution'] = target_counts.tolist()
    
    print(f"   ✅ Target values: {unique_targets}")
    print(f"   ✅ Distribution: {target_counts}")
    
    # Test 4: Data range check
    print("4. Checking data ranges...")
    all_features = []
    for X_batch, _ in train_loader:
        all_features.append(X_batch)
    
    all_features = t.cat(all_features, dim=0)
    min_vals = all_features.min(dim=0)[0]
    max_vals = all_features.max(dim=0)[0]
    
    results['feature_min'] = min_vals.mean().item()
    results['feature_max'] = max_vals.mean().item()
    
    print(f"   ✅ Feature range: [{min_vals.mean():.4f}, {max_vals.mean():.4f}]")
    
    return results


def test_model_architecture(num_features, device='cpu'):
    """Test model architecture and forward pass."""
    print("\n🏗️  MODEL ARCHITECTURE TESTS")
    print("="*50)
    
    results = {}
    
    # Test 1: Model instantiation
    print("1. Testing model instantiation...")
    try:
        model = Classifier(num_features)
        model.to(device)
        print(f"   ✅ Model created successfully with {sum(p.numel() for p in model.parameters()):,} parameters")
        results['model_creation'] = True
    except Exception as e:
        print(f"   ❌ Model creation failed: {e}")
        results['model_creation'] = False
        return results
    
    # Test 2: Forward pass with different batch sizes
    print("2. Testing forward pass with different batch sizes...")
    batch_sizes = [1, 8, 32, 64]
    forward_pass_results = {}
    
    for batch_size in batch_sizes:
        try:
            dummy_input = t.randn(batch_size, num_features).to(device)
            output = model(dummy_input)
            expected_shape = (batch_size, 1)
            
            if output.shape == expected_shape:
                print(f"   ✅ Batch size {batch_size}: Output shape {output.shape}")
                forward_pass_results[batch_size] = True
            else:
                print(f"   ❌ Batch size {batch_size}: Expected {expected_shape}, got {output.shape}")
                forward_pass_results[batch_size] = False
        except Exception as e:
            print(f"   ❌ Batch size {batch_size}: Error - {e}")
            forward_pass_results[batch_size] = False
    
    results['forward_pass'] = forward_pass_results
    
    # Test 3: Gradient computation
    print("3. Testing gradient computation...")
    try:
        model.train()
        dummy_input = t.randn(16, num_features, requires_grad=True).to(device)
        dummy_target = t.randint(0, 2, (16,), dtype=t.float32).to(device)
        
        output = model(dummy_input)
        loss = nn.BCEWithLogitsLoss()(output.squeeze(), dummy_target)
        loss.backward()
        
        # Check if gradients exist
        has_gradients = all(p.grad is not None for p in model.parameters() if p.requires_grad)
        
        if has_gradients:
            print("   ✅ Gradients computed successfully")
            results['gradient_computation'] = True
        else:
            print("   ❌ Some parameters missing gradients")
            results['gradient_computation'] = False
            
    except Exception as e:
        print(f"   ❌ Gradient computation failed: {e}")
        results['gradient_computation'] = False
    
    return results


def test_training_stability(train_loader, num_features, device='cpu', epochs=10):
    """Test training stability and convergence."""
    print("\n⚖️  TRAINING STABILITY TESTS")
    print("="*50)
    
    results = {}
    
    # Get a single batch for testing
    X_batch, y_batch = next(iter(train_loader))
    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
    
    # Test different learning rates
    learning_rates = [0.1, 0.01, 0.001, 0.0001]
    
    for lr in learning_rates:
        print(f"Testing learning rate: {lr}")
        
        model = Classifier(num_features).to(device)
        optimizer = t.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()
        
        losses = []
        exploded = False
        
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            
            output = model(X_batch)
            loss = criterion(output.squeeze(), y_batch)
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
            
            # Check for explosion
            if loss.item() > 100 or t.isnan(loss):
                exploded = True
                break
        
        # Analyze results
        if exploded:
            print(f"   ❌ LR {lr}: Training exploded")
            results[f'lr_{lr}'] = {'stable': False, 'exploded': True}
        else:
            loss_trend = losses[-1] - losses[0]
            stable = abs(loss_trend) < 10  # Reasonable change
            decreasing = loss_trend < 0
            
            print(f"   {'✅' if stable else '⚠️'} LR {lr}: Loss {losses[0]:.4f} → {losses[-1]:.4f} ({'↓' if decreasing else '↑'})")
            results[f'lr_{lr}'] = {
                'stable': stable,
                'exploded': False,
                'decreasing': decreasing,
                'loss_change': loss_trend
            }
    
    return results


def test_memory_usage(train_loader, num_features, device='cpu'):
    """Test memory usage and efficiency."""
    print("\n💾 MEMORY USAGE TESTS")
    print("="*50)
    
    results = {}
    
    # Initial memory
    process = psutil.Process()
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    print(f"Initial memory usage: {initial_memory:.1f} MB")
    
    # Test 1: Model memory footprint
    model = Classifier(num_features).to(device)
    model_memory = process.memory_info().rss / 1024 / 1024
    model_footprint = model_memory - initial_memory
    
    print(f"Model memory footprint: {model_footprint:.1f} MB")
    results['model_memory_mb'] = model_footprint
    
    # Test 2: Training memory usage
    optimizer = t.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    
    max_memory = model_memory
    batch_count = 0
    
    for X_batch, y_batch in train_loader:
        if batch_count >= 10:  # Test first 10 batches
            break
            
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output.squeeze(), y_batch)
        loss.backward()
        optimizer.step()
        
        current_memory = process.memory_info().rss / 1024 / 1024
        max_memory = max(max_memory, current_memory)
        batch_count += 1
    
    training_memory = max_memory - initial_memory
    print(f"Peak training memory: {training_memory:.1f} MB")
    results['peak_training_memory_mb'] = training_memory
    
    # Test 3: Memory cleanup
    del model, optimizer, criterion
    gc.collect()
    if device == 'cuda':
        t.cuda.empty_cache()
    
    cleanup_memory = process.memory_info().rss / 1024 / 1024
    memory_freed = max_memory - cleanup_memory
    
    print(f"Memory freed after cleanup: {memory_freed:.1f} MB")
    results['memory_freed_mb'] = memory_freed
    
    return results


def test_performance_benchmark(train_loader, num_features, device='cpu'):
    """Benchmark training performance."""
    print("\n⚡ PERFORMANCE BENCHMARK")
    print("="*50)
    
    results = {}
    
    model = Classifier(num_features).to(device)
    optimizer = t.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    
    # Benchmark training speed
    batch_times = []
    total_samples = 0
    
    start_time = time.time()
    
    for i, (X_batch, y_batch) in enumerate(train_loader):
        if i >= 50:  # Test first 50 batches
            break
            
        batch_start = time.time()
        
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output.squeeze(), y_batch)
        loss.backward()
        optimizer.step()
        
        batch_time = time.time() - batch_start
        batch_times.append(batch_time)
        total_samples += X_batch.shape[0]
    
    total_time = time.time() - start_time
    avg_batch_time = np.mean(batch_times)
    samples_per_second = total_samples / total_time
    
    print(f"Average batch time: {avg_batch_time*1000:.2f} ms")
    print(f"Samples per second: {samples_per_second:.1f}")
    print(f"Total time for 50 batches: {total_time:.2f} seconds")
    
    results['avg_batch_time_ms'] = avg_batch_time * 1000
    results['samples_per_second'] = samples_per_second
    results['total_time_50_batches'] = total_time
    
    return results


def run_comprehensive_tests():
    """Run all tests in sequence."""
    print("🧪 COMPREHENSIVE PYTORCH TESTING SUITE")
    print("="*70)
    print("Running comprehensive tests to validate your training pipeline...")
    print("="*70)
    
    # Prepare data
    train_loader, val_loader, num_features, data_info = prepare_bank_data(
        batch_size=32,
        train_split=0.8,
        random_seed=42
    )
    
    device = 'cuda' if t.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    print(f"Features: {num_features}")
    
    all_results = {}
    
    # Run all tests
    try:
        all_results['data_integrity'] = test_data_integrity(train_loader, val_loader, num_features)
        all_results['model_architecture'] = test_model_architecture(num_features, device)
        all_results['training_stability'] = test_training_stability(train_loader, num_features, device)
        all_results['memory_usage'] = test_memory_usage(train_loader, num_features, device)
        all_results['performance'] = test_performance_benchmark(train_loader, num_features, device)
        
        # Summary
        print("\n📊 TEST SUMMARY")
        print("="*50)
        
        # Count passes/failures
        total_tests = 0
        passed_tests = 0
        
        for test_category, results in all_results.items():
            if isinstance(results, dict):
                for key, value in results.items():
                    total_tests += 1
                    if (isinstance(value, bool) and value) or (isinstance(value, dict) and value.get('stable', False)):
                        passed_tests += 1
        
        print(f"Tests passed: {passed_tests}/{total_tests}")
        
        if passed_tests == total_tests:
            print("🎉 ALL TESTS PASSED! Your setup is robust and ready for production.")
        elif passed_tests >= total_tests * 0.8:
            print("✅ Most tests passed. Minor issues detected but setup is functional.")
        else:
            print("⚠️  Several issues detected. Review test results before proceeding.")
            
    except Exception as e:
        print(f"❌ Test suite failed: {e}")
        return None
    
    return all_results


def main():
    """Run comprehensive test suite."""
    results = run_comprehensive_tests()
    
    if results:
        print(f"\n💾 Test results summary:")
        for category, result in results.items():
            print(f"  {category}: {len(result) if isinstance(result, dict) else 'N/A'} metrics collected")
    
    return results


if __name__ == "__main__":
    main()
