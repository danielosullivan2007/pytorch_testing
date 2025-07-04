#!/usr/bin/env python3
"""
Master test runner for the PyTorch training pipeline.

This script coordinates all testing utilities and provides a comprehensive
testing framework for your machine learning pipeline.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import time
from datetime import datetime
import json

# Import all test modules
from .test_minibatch_overfit import main as test_minibatch
from .comprehensive_tests import run_comprehensive_tests
from .hyperparameter_tests import main as test_hyperparameters
from .model_validation import run_validation_suite


def run_quick_tests():
    """Run quick tests to verify basic functionality."""
    print("🚀 QUICK TESTS")
    print("="*50)
    print("Running essential tests to verify setup...")
    
    start_time = time.time()
    
    # Test 1: Minibatch overfitting
    print("\n1. Testing minibatch overfitting...")
    try:
        model, history = test_minibatch()
        if history['accuracies'][-1] > 0.9:
            print("   ✅ Minibatch overfitting: PASSED")
            quick_results = {'minibatch_overfit': True}
        else:
            print("   ❌ Minibatch overfitting: FAILED")
            quick_results = {'minibatch_overfit': False}
    except Exception as e:
        print(f"   ❌ Minibatch overfitting: ERROR - {e}")
        quick_results = {'minibatch_overfit': False}
    
    # Test 2: Basic data integrity
    print("\n2. Testing data integrity...")
    try:
        comprehensive_results = run_comprehensive_tests()
        data_integrity = comprehensive_results['data_integrity']
        
        if (data_integrity['nan_values'] == 0 and 
            data_integrity['inf_values'] == 0 and 
            data_integrity['feature_consistency']):
            print("   ✅ Data integrity: PASSED")
            quick_results['data_integrity'] = True
        else:
            print("   ❌ Data integrity: FAILED")
            quick_results['data_integrity'] = False
    except Exception as e:
        print(f"   ❌ Data integrity: ERROR - {e}")
        quick_results['data_integrity'] = False
    
    elapsed = time.time() - start_time
    print(f"\n⏱️  Quick tests completed in {elapsed:.1f} seconds")
    
    # Summary
    passed = sum(quick_results.values())
    total = len(quick_results)
    
    if passed == total:
        print("🎉 ALL QUICK TESTS PASSED! Ready for full testing.")
        return True
    else:
        print(f"⚠️  {passed}/{total} quick tests passed. Review issues before proceeding.")
        return False


def run_full_tests():
    """Run comprehensive test suite."""
    print("\n🔬 FULL TEST SUITE")
    print("="*70)
    print("Running comprehensive tests...")
    
    start_time = time.time()
    all_results = {}
    
    # Test 1: Comprehensive system tests
    print("\n1. Running comprehensive system tests...")
    try:
        comprehensive_results = run_comprehensive_tests()
        all_results['comprehensive'] = comprehensive_results
        print("   ✅ Comprehensive tests completed")
    except Exception as e:
        print(f"   ❌ Comprehensive tests failed: {e}")
        all_results['comprehensive'] = {'error': str(e)}
    
    # Test 2: Hyperparameter testing
    print("\n2. Running hyperparameter tests...")
    try:
        hyperparam_results = test_hyperparameters()
        all_results['hyperparameters'] = hyperparam_results
        print("   ✅ Hyperparameter tests completed")
    except Exception as e:
        print(f"   ❌ Hyperparameter tests failed: {e}")
        all_results['hyperparameters'] = {'error': str(e)}
    
    # Test 3: Model validation
    print("\n3. Running model validation tests...")
    try:
        validation_results = run_validation_suite()
        all_results['validation'] = validation_results
        print("   ✅ Model validation completed")
    except Exception as e:
        print(f"   ❌ Model validation failed: {e}")
        all_results['validation'] = {'error': str(e)}
    
    elapsed = time.time() - start_time
    print(f"\n⏱️  Full test suite completed in {elapsed:.1f} seconds")
    
    return all_results


def save_test_results(results, filename=None):
    """Save test results to file."""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"test_results_{timestamp}.json"
    
    try:
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"📁 Test results saved to: {filename}")
    except Exception as e:
        print(f"❌ Failed to save results: {e}")


def generate_test_report(results):
    """Generate a human-readable test report."""
    print("\n📊 TEST REPORT")
    print("="*70)
    
    # Quick summary
    total_tests = 0
    passed_tests = 0
    failed_tests = 0
    
    for category, result in results.items():
        if isinstance(result, dict):
            if 'error' in result:
                failed_tests += 1
                print(f"❌ {category.upper()}: FAILED - {result['error']}")
            else:
                total_tests += 1
                # Count specific test results
                if category == 'comprehensive':
                    # Count individual comprehensive tests
                    for test_type, test_results in result.items():
                        if isinstance(test_results, dict):
                            for key, value in test_results.items():
                                if isinstance(value, bool):
                                    if value:
                                        passed_tests += 1
                                    else:
                                        failed_tests += 1
                elif category == 'hyperparameters':
                    # Count hyperparameter test results
                    grid_results = result.get('grid_search', {})
                    successful = sum(1 for r in grid_results.values() if not r.get('failed', False))
                    failed = len(grid_results) - successful
                    passed_tests += successful
                    failed_tests += failed
                elif category == 'validation':
                    # Count validation test results
                    validation_passed = 0
                    validation_total = 4  # 4 main validation test categories
                    
                    if result.get('calibration', {}).get('calibrated', False):
                        validation_passed += 1
                    if result.get('distribution_shift', {}).get('consistency', False):
                        validation_passed += 1
                    if result.get('edge_cases', {}).get('scale_sensitivity', 1.0) < 0.5:
                        validation_passed += 1
                    if result.get('robustness', {}).get('baseline_accuracy', 0) > 0.7:
                        validation_passed += 1
                    
                    passed_tests += validation_passed
                    failed_tests += (validation_total - validation_passed)
    
    # Overall summary
    print(f"\nOVERALL SUMMARY:")
    print(f"✅ Passed: {passed_tests}")
    print(f"❌ Failed: {failed_tests}")
    print(f"📊 Success Rate: {passed_tests/(passed_tests + failed_tests)*100:.1f}%")
    
    # Recommendations
    print(f"\nRECOMMENDATIONS:")
    if failed_tests == 0:
        print("🎉 Excellent! Your pipeline is robust and ready for production.")
        print("💡 Consider running periodic tests to maintain quality.")
    elif failed_tests <= 3:
        print("⚠️  Minor issues detected. Address failed tests before production.")
        print("💡 Most components are working well.")
    else:
        print("🚨 Multiple issues detected. Review and fix before proceeding.")
        print("💡 Focus on critical failures first.")
    
    # MLflow reminder
    print(f"\n📊 VIEW DETAILED RESULTS:")
    print("Run 'mlflow ui' and open http://localhost:5000 to see detailed metrics")


def main():
    """Main test runner."""
    parser = argparse.ArgumentParser(description='PyTorch Training Pipeline Test Suite')
    parser.add_argument('--quick', action='store_true', 
                       help='Run only quick tests for basic verification')
    parser.add_argument('--full', action='store_true', 
                       help='Run full comprehensive test suite')
    parser.add_argument('--save', type=str, 
                       help='Save results to specified file')
    parser.add_argument('--report', action='store_true', 
                       help='Generate detailed test report')
    
    args = parser.parse_args()
    
    print("🧪 PYTORCH TRAINING PIPELINE TEST SUITE")
    print("="*70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    if args.quick:
        # Run quick tests only
        success = run_quick_tests()
        if success:
            print("\n✅ Quick tests passed! Run --full for comprehensive testing.")
        else:
            print("\n❌ Quick tests failed! Fix issues before running full tests.")
        return
    
    # Always run quick tests first
    print("Running quick tests first...")
    quick_success = run_quick_tests()
    
    if not quick_success:
        print("\n🛑 Quick tests failed! Fix basic issues before running full tests.")
        return
    
    if args.full or not args.quick:
        # Run full test suite
        results = run_full_tests()
        
        # Save results if requested
        if args.save:
            save_test_results(results, args.save)
        
        # Generate report
        if args.report or not args.save:
            generate_test_report(results)
        
        print(f"\n🏁 Testing completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        return results
    else:
        print("\nUse --full to run comprehensive tests.")


if __name__ == "__main__":
    main()
