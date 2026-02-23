# Diabetes Prediction with a Feedforward Neural Network

Binary classification of the **Pima Indians Diabetes** dataset using a deep neural network built with TensorFlow/Keras.

---

## Problem

The Pima Indians Diabetes dataset (UCI ML Repository) contains **768 samples** and **8 diagnostic features** collected exclusively from female patients of Pima Indian heritage, aged 21 and older. The task is to predict whether a patient has diabetes (`Outcome = 1`) or is healthy (`Outcome = 0`).

The dataset presents two key challenges:
- **Class imbalance** — roughly 65 % healthy vs. 35 % diabetic
- **Missing data encoded as zeros** — biologically impossible zero values in columns such as Glucose, BMI, and Insulin

| Feature | Description |
|---------|-------------|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration (2-h oral glucose test) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin-fold thickness (mm) |
| Insulin | 2-hour serum insulin (µU/mL) |
| BMI | Body mass index (kg/m²) |
| DiabetesPedigreeFunction | Genetic diabetes risk score |
| Age | Age in years |

---

## Approach

### 1. Data Preprocessing
- Replaced biologically impossible zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` with `NaN`, then imputed using column **medians**
- Applied **StandardScaler** (zero mean, unit variance) to all features
- Stratified **80 / 20 train-test split** with `random_state=42`

### 2. Model Architecture
A single feedforward network built with the Keras Functional API:

```
Input (8)
  └─ Dense(128) → BatchNorm → LeakyReLU(0.1) → Dropout(0.40)
  └─ Dense(64)  → BatchNorm → LeakyReLU(0.1) → Dropout(0.30)
  └─ Dense(32)  → BatchNorm → LeakyReLU(0.1) → Dropout(0.20)
  └─ Dense(16)  → BatchNorm → LeakyReLU(0.1)
  └─ Dense(1, sigmoid)  → Outcome probability
```

Design choices:
- **LeakyReLU (α = 0.1)** — avoids dead neurons by preserving a small negative-side gradient
- **BatchNormalization** — stabilizes and accelerates training by normalizing layer inputs
- **Dropout** (40 % → 30 % → 20 %) — progressive regularization to prevent overfitting
- **Sigmoid output** — outputs a probability for binary cross-entropy optimization

### 3. Training Strategy
| Setting | Value |
|---------|-------|
| Optimizer | Adam (lr = 0.001) |
| Loss | Binary cross-entropy |
| Batch size | 16 |
| Max epochs | 300 |
| Early stopping patience | 20 (monitors `val_loss`, restores best weights) |
| LR scheduler | ReduceLROnPlateau — factor 0.5, patience 8, min lr 1e-6 |
| Class weights | Balanced (computed from training set) |

Class weights are computed from the training set and passed to the optimizer so the diabetic class receives proportionally higher loss contribution.

---

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | **74.03 %** |
| Test Loss | 0.5288 |
| ROC AUC | **0.8091** |
| Epochs run | 41 (early stopping) |

### Classification Report (test set, 154 samples)

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| Healthy (0) | 0.83 | 0.75 | 0.79 | 100 |
| Diabetes (1) | 0.61 | 0.72 | 0.66 | 54 |
| **Weighted avg** | **0.75** | **0.74** | **0.74** | 154 |

- Diabetes recall of 72 % — 39 of 54 diabetic patients correctly identified
- Healthy precision of 83 % — low false-alarm rate when predicting no diabetes
- ROC AUC of 0.81 — discriminates well across all classification thresholds
- Stopped at epoch 41 out of 300 (early stopping)

### Output Files (`results/`)
| File | Contents |
|------|----------|
| `metrics_summary.txt` | Full classification report and all scalar metrics |
| `training_curves.png` | Loss and accuracy curves over training epochs |
| `confusion_matrix.png` | Confusion matrix on the test set |
| `roc_curve.png` | ROC curve with AUC annotation |

---

## Repository Structure

```
neural-network-diabetes/
├── diabetes.csv                  # (optional local copy of dataset)
├── pima_diabetes_nn.ipynb         # Main notebook
├── README.md                     # This file
└── results/
    ├── metrics_summary.txt
    ├── training_curves.png
    ├── confusion_matrix.png
    └── roc_curve.png
```

---

## Requirements

```
tensorflow >= 2.x
scikit-learn
pandas
numpy
matplotlib
seaborn
```

Install with:

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
```

---

## How to Run

1. Clone / download the repository
2. Install dependencies
3. Open `pima_diabetes_nn.ipynb` in VS Code or JupyterLab
4. Run all cells — the dataset is downloaded automatically and results are saved to `results/`

---

## References

- Smith, J.W. et al. (1988). *Using the ADAP Learning Algorithm to Forecast the Onset of Diabetes Mellitus*. Proceedings of the Symposium on Computer Applications and Medical Care.
- UCI Machine Learning Repository — [Pima Indians Diabetes Database](https://archive.ics.uci.edu/ml/datasets/diabetes)
