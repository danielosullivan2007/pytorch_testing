#!/usr/bin/env python3
"""
Quick test script to demonstrate enhanced live gradient flow monitoring in MLflow.
This will run a short training session and show you how to monitor gradients in real-time.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_model import main

def demo_live_gradient_monitoring():
    """
    Run a quick training demo with enhanced gradient flow monitoring.
    """
    print("="*70)
    print("LIVE GRADIENT FLOW MONITORING DEMO")
    print("="*70)
    print("This demo will:")
    print("1. Start MLflow tracking with enhanced gradient flow metrics")
    print("2. Track gradient statistics every 5 epochs")
    print("3. Show you how to access the MLflow UI for live monitoring")
    print("4. Provide gradient health alerts during training")
    print("\nStarting training with live gradient monitoring...")
    print("="*70)

    # Run the main training pipeline
    main()

    print("\n" + "="*70)
    print("DEMO COMPLETED!")
    print("="*70)
    print("✓ Gradient flow metrics are now being tracked in MLflow")
    print("✓ Enhanced gradient statistics include:")
    print("  - Per-layer gradient averages and maximums")
    print("  - Overall gradient flow health indicators")
    print("  - Gradient ratio warnings for vanishing/exploding gradients")
    print("  - Min/max gradient ranges across layers")
    print("\nTo continue monitoring:")
    print("1. Keep MLflow UI open (http://localhost:5000)")
    print("2. Refresh the run page to see new metrics")
    print("3. Watch for gradient flow patterns and anomalies")
    print("="*70)

if __name__ == "__main__":
    demo_live_gradient_monitoring()
