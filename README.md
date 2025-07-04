# PyTorch Neural Network Training with Multi-Dataset Support and Live MLflow Gradient Flow Monitoring

## Overview
This project provides a complete PyTorch neural network training pipeline with **live gradient flow monitoring** through MLflow. The system supports both **binary and multi-class classification** with modular data processing for different datasets.

## 📊 Supported Datasets
- **Adult Census Dataset**: Multi-class classification (41 native countries)
  - Features: Age, workclass, education, occupation, etc.
  - Task: Predict native country from demographic data
  - 32,561 samples with 13 features after preprocessing

- **Bank Marketing Dataset**: Binary classification (marketing campaign success)
  - Features: Age, job, marital status, education, balance, etc.
  - Task: Predict if client will subscribe to term deposit
  - 45,211 samples with 51 features after one-hot encoding

## 🔥 Key Features
- **Multi-Dataset Support**: Flexible training pipeline for both Adult Census and Bank Marketing datasets
- **Live Gradient Flow Monitoring**: Real-time gradient statistics tracked in MLflow every 5 epochs
- **Modular Design**: Separate modules for data processing and training with dataset-specific preprocessing
- **Adaptive Model Architecture**: Dynamic model sizing based on dataset features and task type
- **MLflow Integration**: Complete experiment tracking with metrics, parameters, and model artifacts
- **Gradient Health Alerts**: Automatic warnings for vanishing/exploding gradients during training
- **No Matplotlib Dependencies**: All visualization moved to MLflow for better live monitoring

## 🚀 Quick Start

### 1. Train on Adult Census Dataset (Multi-class)
```bash
python train_model.py adult --epochs 100
```

### 2. Train on Bank Marketing Dataset (Binary)
```bash
python train_model.py bank --epochs 100
```

### 3. Run Setup Verification Tests
```bash
# Test Adult dataset pipeline
python train_model.py --test adult

# Test Bank dataset pipeline  
python train_model.py --test bank
```

### 4. Access Live Gradient Flow Monitoring
```bash
# In a new terminal
mlflow ui
# Open browser to: http://localhost:5000
```

### 5. Demo Enhanced Monitoring
```bash
python demo_gradient_monitoring.py
```

### 6. View Monitoring Guide
```bash
python gradient_monitoring_guide.py
```

## 📊 Live Gradient Flow Metrics

The enhanced training pipeline tracks these key metrics in real-time:

### Overall Health Indicators
- `grad_flow_avg_mean`: Average gradient magnitude across all layers
- `grad_flow_ratio`: Ratio of max to min gradients (detects vanishing/exploding)
- `grad_flow_range`: Gradient variation across layers
- `grad_flow_cv`: Coefficient of variation for gradient stability

### Per-Layer Statistics
- `grad_avg_[layer_name]`: Average gradient magnitude per layer
- `grad_max_[layer_name]`: Maximum gradient magnitude per layer
- `grad_min_[layer_name]`: Minimum gradient magnitude per layer
- `grad_std_[layer_name]`: Standard deviation of gradients per layer

### Gradient Health Warnings
The system automatically detects and warns about:
- **Vanishing gradients**: When gradients < 1e-7
- **Exploding gradients**: When gradient ratio > 100
- **Training instability**: Large gradient variations

## 🏗️ Modular Data Processing Architecture

The project features a modular preprocessing system that adapts to different datasets:

### Adult Census Dataset (`data_prep_adult.py`)
- **Missing Value Handling**: Replaces '?' values with mode
- **Categorical Encoding**: Label encoding for 7 categorical features
- **Target Processing**: Multi-class encoding for 41 native countries
- **Feature Normalization**: Min-max scaling for numerical features
- **Output**: 13 features → 41 classes (multi-class classification)

### Bank Marketing Dataset (`data_prep.py`)
- **Data Cleaning**: Handles header row and quote characters
- **One-Hot Encoding**: Expands categorical variables to binary indicators
- **Feature Engineering**: Combines numerical and categorical features
- **Target Processing**: Binary encoding (yes/no → 1/0)
- **Output**: 51 features → 1 output (binary classification)

### Flexible Training Pipeline (`train_model.py`)
- **Dynamic Model Architecture**: Adapts to dataset feature dimensions
- **Task-Specific Configuration**: 
  - Multi-class: CrossEntropyLoss, argmax predictions, macro F1
  - Binary: BCEWithLogitsLoss, sigmoid predictions, binary F1
- **Unified CLI**: Single interface for both datasets
- **MLflow Integration**: Separate experiments for each dataset type

## 📁 Project Structure

The project follows a clean, modular organization:

```
pytorch-testing/
├── train_model.py              # Main training script with dual-dataset support
├── demo_gradient_monitoring.py # Gradient monitoring demonstrations
├── gradient_monitoring_guide.py # Gradient monitoring guide
├── main.py                     # Legacy main script
├── pyproject.toml              # Project dependencies and configuration
├── README.md                   # This documentation
├── adult_dataset_encoded.csv   # Preprocessed Adult Census dataset
│
├── data_prep/                  # Data preprocessing modules
│   ├── __init__.py
│   ├── data_prep_adult.py      # Adult Census preprocessing pipeline
│   └── data_prep.py            # Bank Marketing preprocessing pipeline
│
├── tests/                      # Comprehensive testing suite
│   ├── __init__.py
│   ├── comprehensive_tests.py  # Data integrity and model validation tests
│   ├── hyperparameter_tests.py # Hyperparameter optimization tests
│   ├── model_validation.py     # Robustness and calibration tests
│   ├── run_tests.py           # Master test runner
│   ├── test_minibatch_overfit.py # Quick model sanity checks
│   ├── test_training.py        # Training pipeline tests
│   └── testing_guide.py        # Testing documentation
│
├── notebooks/                  # Jupyter notebooks for exploration
│   ├── Untitled-1.ipynb       # Adult Census data exploration
│   ├── Untitled-2.ipynb       # Additional experiments
│   └── bank.ipynb             # Bank Marketing data exploration
│
├── data/                       # Raw datasets
│   ├── adult/                  # Adult Census dataset files
│   └── bank/                   # Bank Marketing dataset files
│
├── mlruns/                     # MLflow experiment tracking
└── mlflow_artifacts/           # MLflow generated artifacts
```

## 🧪 Comprehensive Testing Framework

The project includes an extensive testing suite for reliability and robustness:

### Quick Setup Verification
```bash
# Test if everything is set up correctly
python tests/test_minibatch_overfit.py

# Or use the main script
python train_model.py --test adult
python train_model.py --test bank
```

### Master Test Runner
```bash
# Run all tests with master test runner
python tests/run_tests.py --quick      # Quick verification tests
python tests/run_tests.py --full       # Full comprehensive suite
python tests/run_tests.py --full --save results.json --report
```

### Individual Test Modules

#### 1. **Data Integrity Tests** (`tests/comprehensive_tests.py`)
- ✅ NaN/Inf value detection
- ✅ Feature dimension consistency
- ✅ Target distribution analysis
- ✅ Data range validation
- ✅ Memory usage profiling
- ✅ Performance benchmarking

#### 2. **Model Architecture Tests**
- ✅ Model instantiation validation
- ✅ Forward pass with different batch sizes
- ✅ Gradient computation verification
- ✅ Parameter counting and memory footprint

#### 3. **Training Stability Tests**
- ✅ Learning rate sensitivity analysis
- ✅ Training convergence validation
- ✅ Gradient explosion/vanishing detection
- ✅ Loss function behavior testing

#### 4. **Hyperparameter Testing** (`tests/hyperparameter_tests.py`)
- ✅ Grid search automation
- ✅ Learning rate schedule comparison
- ✅ Architecture comparison
- ✅ Batch size optimization
- ✅ MLflow experiment tracking

#### 5. **Model Validation** (`tests/model_validation.py`)
- ✅ **Robustness Testing**: Noise resilience, feature importance
- ✅ **Calibration Analysis**: Confidence vs accuracy alignment
- ✅ **Distribution Shift**: Performance under different data splits
- ✅ **Edge Case Testing**: Extreme input handling

#### 6. **Minibatch Overfitting** (`tests/test_minibatch_overfit.py`)
- ✅ Sanity check for model learning capability
- ✅ Setup verification (architecture, loss, optimizer)
- ✅ Quick convergence testing

### Test Results & Reporting
- 📊 **Automated Reports**: Detailed pass/fail analysis
- 💾 **JSON Export**: Save results for comparison
- 📈 **MLflow Integration**: All tests tracked in experiments
- 🎯 **Success Metrics**: Clear criteria for each test

### Example Test Workflow
```bash
# 1. Quick verification (30 seconds)
python tests/run_tests.py --quick

# 2. Full testing suite (5-10 minutes)
python tests/run_tests.py --full --report

# 3. Hyperparameter exploration
python tests/hyperparameter_tests.py

# 4. Model robustness validation
python tests/model_validation.py
```
