# 🌌 EXOPLANET-360: Exoplanet Discovery Method Classification Using PyTorch ANN

A Deep Learning project that uses a **PyTorch Artificial Neural Network (ANN)** to classify exoplanets into four major discovery methods using planetary, orbital, and host-star physical measurements.

The model learns patterns from astrophysical features to distinguish between **Transit, Radial Velocity, Microlensing, and Direct Imaging** discovery methods.

## 🎯 Project Overview

Exoplanets are planets that orbit stars outside our solar system. Astronomers use different observational techniques to detect them, including transit observations, radial velocity measurements, gravitational microlensing, and direct imaging.

The objective of this project is to build a multiclass classification model that predicts an exoplanet's discovery method based on its physical and orbital characteristics.

**Project Highlights:**
- Built a Feed-Forward Artificial Neural Network using PyTorch.
- Selected 22 astrophysical features for classification.
- Implemented leakage-free preprocessing.
- Applied median imputation, logarithmic transformation, and feature standardization.
- Used Batch Normalization, SiLU activation, and Dropout.
- Implemented AdamW optimization, learning rate scheduling, and early stopping.
- Evaluated the model using accuracy, precision, recall, F1-score, and confusion matrices.

## 📊 Dataset Information

- **Dataset:** `exoplanet_360_master.csv`
- **Original records:** 6,150 confirmed exoplanets
- **Original features:** 76
- **Selected records:** 6,068
- **Selected features:** 22
- **Classification classes:** 4

The four selected discovery methods cover approximately 98.7% of the original dataset.

### Target Classes

| Discovery Method | Records |
|---|---:|
| Transit | 4,517 |
| Radial Velocity | 1,182 |
| Microlensing | 275 |
| Imaging | 94 |
| **Total** | **6,068** |

### Selected Astrophysical Features

The model uses 22 physical measurements, including:

- Orbital period
- Planet mass
- Planet radius
- Orbital eccentricity
- Semi-major axis
- Equilibrium temperature
- Stellar temperature
- Stellar mass
- Stellar radius
- Stellar age
- Stellar metallicity
- Distance from Earth
- Planet density
- Surface gravity
- Escape velocity
- Stellar luminosity
- Incident flux
- Circular orbital velocity
- Number of stars
- Number of planets
- Stellar surface gravity
- Apparent stellar magnitude

Columns that could directly reveal or act as proxies for the discovery method, including discovery facility, discovery year, planet name, host star, cluster identifiers, and sky coordinates, were excluded from model features.

## 🔍 Exploratory Data Analysis

EDA was performed to understand the class distribution and relationships between astrophysical measurements.

### 1. Discovery Method Distribution

![Class Distribution](images/01_class_distribution.png)

The dataset is naturally imbalanced, with Transit representing the majority of observations.

### 2. Orbital Period vs Planet Mass

![Orbital Period vs Mass](images/02_period_vs_mass.png)

A log-log scatter plot used to explore relationships between orbital period, planetary mass, and discovery methods.

### 3. Model Learning Curves

![Learning Curves](images/03_learning_curves.png)

Training and validation loss and accuracy were monitored to understand model convergence and generalization.

### 4. Confusion Matrix

![Confusion Matrix](images/04_confusion_matrix.png)

The confusion matrix provides a detailed comparison between actual and predicted discovery methods.

### 5. Per-Class Performance

![Per Class Metrics](images/05_per_class_metrics.png)

Precision, recall, and F1-score comparisons across all four discovery classes.

## ⚙️ Data Preprocessing

To minimize data leakage and improve model performance, the following preprocessing pipeline was implemented:

1. Filtered the dataset to retain the four primary discovery methods.
2. Selected 22 relevant astrophysical features.
3. Encoded the target labels using LabelEncoder.
4. Performed stratified splitting:
   - Training: 70% (4,247 records)
   - Validation: 15% (910 records)
   - Testing: 15% (911 records)
5. Applied median imputation using training-set medians.
6. Applied `np.log1p()` transformations to highly skewed positive features.
7. Standardized features using StandardScaler fitted exclusively on training data.

The validation and test sets were transformed using the training-set preprocessing parameters.

## 🧠 PyTorch ANN Architecture

A custom Feed-Forward Neural Network was implemented using `torch.nn`.

### Architecture

| Layer | Configuration |
|---|---|
| Input | 22 features |
| Hidden Layer 1 | 128 neurons |
| Batch Normalization | 128 |
| Activation | SiLU |
| Dropout | 0.25 |
| Hidden Layer 2 | 64 neurons |
| Batch Normalization | 64 |
| Activation | SiLU |
| Dropout | 0.20 |
| Hidden Layer 3 | 32 neurons |
| Batch Normalization | 32 |
| Activation | SiLU |
| Dropout | 0.10 |
| Output | 4 neurons |

**Total trainable parameters:** 13,860

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | AdamW |
| Learning Rate | 0.002 |
| Weight Decay | 0.0001 |
| Loss Function | CrossEntropyLoss |
| Label Smoothing | 0.05 |
| Batch Size | 64 |
| Maximum Epochs | 60 |
| Early Stopping Patience | 12 |
| LR Scheduler | ReduceLROnPlateau |
| Random Seed | 42 |

The model uses early stopping based on validation loss and saves the best-performing model checkpoint.

## 📈 Model Evaluation

The final model was evaluated on a held-out test set containing 911 unseen records.

### Test Results

| Evaluation Metric | Score |
|---|---:|
| Test Accuracy | **97.69%** |
| Macro F1-Score | **0.9809** |
| Weighted F1-Score | **0.9767** |

### Classification Report

| Discovery Method | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Imaging | 1.00 | 1.00 | 1.00 |
| Microlensing | 1.00 | 1.00 | 1.00 |
| Radial Velocity | 0.97 | 0.91 | 0.94 |
| Transit | 0.98 | 0.99 | 0.98 |

The model achieved strong classification performance across all four classes, including the less-represented Imaging and Microlensing categories.

## 🔮 Sample Predictions

The trained model uses Softmax to generate class probabilities for unseen exoplanet observations.

Example predictions from the held-out test set:

| Exoplanet | Actual Class | Predicted Class | Confidence |
|---|---|---|---:|
| kap And b | Imaging | Imaging | 98.6% |
| KMT-2023-BLG-1454L b | Microlensing | Microlensing | 98.0% |
| HD 67087 c | Radial Velocity | Radial Velocity | 95.6% |
| TOI-5232 b | Transit | Transit | 97.1% |

These examples demonstrate how the trained ANN produces class predictions and confidence scores.

## 🛠️ Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab

## 🔮 Future Improvements

- Develop an interactive Streamlit application for exoplanet classification.
- Implement model explainability using SHAP or permutation feature importance.
- Explore alternative deep learning architectures.
- Improve model evaluation using additional validation strategies.
- Save and package the trained model and preprocessing objects for deployment.

---
