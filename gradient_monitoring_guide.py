"""
Gradient Flow Monitoring Guide for MLflow

This guide explains how to interpret the enhanced gradient flow metrics
that are now tracked live in MLflow during neural network training.
"""

def explain_gradient_metrics():
    """Explain what each gradient flow metric means and how to interpret it."""

    guide = """

================================================================================
                        LIVE GRADIENT FLOW MONITORING GUIDE
================================================================================

OVERVIEW:
The enhanced train_model.py now tracks comprehensive gradient flow statistics
in MLflow every 5 epochs, allowing real-time monitoring of training health.

KEY METRICS TO MONITOR:
================================================================================

1. OVERALL GRADIENT HEALTH INDICATORS:
   ────────────────────────────────────
   • grad_flow_avg_mean: Average gradient magnitude across all layers
     - Normal range: 1e-5 to 1e-2
     - Too small (<1e-7): Vanishing gradient problem
     - Too large (>1e-1): Exploding gradient problem

   • grad_flow_ratio: Ratio of max to min gradient across layers
     - Healthy range: 1 to 50
     - Warning (>100): Large gradient imbalance, possible exploding gradients
     - Critical (>1000): Severe gradient flow problems

   • grad_flow_range: Difference between max and min gradients
     - Shows gradient variation across network layers
     - Large values indicate uneven learning rates across layers

2. LAYER-SPECIFIC METRICS:
   ───────────────────────
   • grad_avg_[layer_name]: Average gradient magnitude for specific layer
   • grad_max_[layer_name]: Maximum gradient magnitude for specific layer
   • grad_min_[layer_name]: Minimum gradient magnitude for specific layer
   • grad_std_[layer_name]: Standard deviation of gradients for specific layer

3. AGGREGATE STATISTICS:
   ─────────────────────
   • grad_flow_avg_min/max: Min/max of average gradients across layers
   • grad_flow_max_min/max: Min/max of maximum gradients across layers

WHAT TO LOOK FOR:
================================================================================

🟢 HEALTHY GRADIENT FLOW:
   - Gradients between 1e-5 and 1e-2
   - Gradient ratio < 100
   - Steady or gradually decreasing gradient magnitudes
   - Similar gradient scales across layers

🟡 WARNING SIGNS:
   - Gradients approaching 1e-7 (vanishing)
   - Gradients approaching 1e-1 (exploding)
   - Gradient ratio > 100
   - Sudden spikes or drops in gradient magnitude

🔴 CRITICAL ISSUES:
   - Gradients < 1e-8 (severe vanishing)
   - Gradients > 1 (severe exploding)
   - Gradient ratio > 1000
   - NaN or infinite gradient values

HOW TO ACCESS LIVE MONITORING:
================================================================================

1. Start training with: python train_model.py
2. Open new terminal and run: mlflow ui
3. Open browser to: http://localhost:5000
4. Click on your experiment run
5. Navigate to the "Metrics" tab
6. Watch gradient flow metrics update every 5 epochs

QUICK MLFLOW UI TIPS:
================================================================================

• Use the search box to filter metrics (e.g., "grad_flow" or "grad_avg")
• Pin important metrics to the top for easy monitoring
• Use the chart view to see gradient trends over time
• Set up metric comparisons between different runs
• Enable auto-refresh to see updates in real-time

TROUBLESHOOTING GRADIENT ISSUES:
================================================================================

If you see vanishing gradients:
• Reduce learning rate
• Use residual connections
• Apply gradient clipping
• Check activation functions (avoid sigmoid/tanh in deep networks)

If you see exploding gradients:
• Apply gradient clipping
• Reduce learning rate
• Use batch normalization
• Initialize weights more conservatively

================================================================================
    """

    return guide

def main():
    """Print the gradient monitoring guide."""
    print(explain_gradient_metrics())

    print("\nREADY TO START MONITORING:")
    print("Run 'python demo_gradient_monitoring.py' to see this in action!")

if __name__ == "__main__":
    main()
