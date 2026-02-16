# Formula 1 Winner Prediction using Deep Learning (TensorFlow)

## Project Overview

This project builds a deep learning model to predict whether a driver will win a Formula 1 race.

The model is trained on a historical F1 dataset (2000–2025) containing race-level, driver-level, constructor-level, and environmental features.

The objective is binary classification:

* 0 → Driver did not win
* 1 → Driver won the race

This project focuses on:

* Handling high-dimensional categorical data
* Managing class imbalance
* Evaluating performance beyond simple accuracy
* Improving minority-class prediction using class weights

---

## Dataset Description

Source: Cleaned F1 historical dataset (Excel format)

Target Variable:

* `Winner`

Class Distribution:

* Non-winner: 9903
* Winner: 495

This is a highly imbalanced dataset (~5% winners), making accuracy alone misleading.

---

## Data Preprocessing

1. One-hot encoding applied to:

   * CircuitID
   * Country
   * Constructor ID
   * Constructor Nationality
   * Driver Name
   * Driver Nationality

2. Removed columns:

   * ConstructorName
   * DriverID
   * Position
   * Status
   * Full Name
   * PositionChange
   * Podium
   * DNF
   * Winner (target separated)

3. Train-test split:

   * 80% training
   * 20% testing
   * Random state: 42

4. Feature Scaling:

   * StandardScaler applied to input features

Final feature size: 297 columns

---

## Model Architecture

Framework: TensorFlow / Keras

Architecture:

* Dense (20 units, ReLU)
* Dense (20 units, ReLU)
* Dense (1 unit, Sigmoid)

Loss Function:

* Binary Crossentropy

Optimizer:

* Adam

Batch Size:

* 32

Epochs:

* 30 (initial)
* Extended to 50 with validation split

---

## Initial Model Performance

Test Accuracy:
0.9803

Confusion Matrix:

[[1960   22]
[  19   79]]

Classification Report:

Class 0 (Non-winner)

* Precision: 0.99
* Recall: 0.99
* F1-score: 0.99

Class 1 (Winner)

* Precision: 0.78
* Recall: 0.81
* F1-score: 0.79

Observation:
Although overall accuracy is high (98%), minority class (Winner) performance is significantly lower.

---

## Handling Class Imbalance

Class weights were computed using:

```
sklearn.utils.class_weight.compute_class_weight
```

These weights were applied during training:

```
model.fit(x_train, y_train, class_weight=class_weights_dict)
```

Training was extended to 50 epochs with validation split = 0.1.

---

## Final Model Performance

Test Accuracy:
0.9798

Confusion Matrix:

[[1965   17]
[  25   73]]

Classification Report:

Class 0 (Non-winner)

* Precision: 0.99
* Recall: 0.99
* F1-score: 0.99

Class 1 (Winner)

* Precision: 0.81
* Recall: 0.74
* F1-score: 0.78

Macro Average F1-score:
0.88

Weighted Average F1-score:
0.98

---

## Key Insights

1. High accuracy does not mean balanced performance.
2. The dataset is heavily imbalanced (~5% winners).
3. Class weighting improved minority class precision.
4. Recall for winners remains challenging due to data imbalance.
5. F1-score is a better metric than accuracy in this case.

---

## Technical Stack

* Python
* pandas
* scikit-learn
* TensorFlow / Keras
* NumPy
* Matplotlib

---

## How to Run

1. Install dependencies:

```
pip install tensorflow pandas scikit-learn matplotlib openpyxl
```

2. Update dataset path in the script.

3. Run:

```
python f1_winner_prediction.py
```

---

## Limitations

* Severe class imbalance
* No temporal split (potential data leakage across seasons)
* No cross-validation
* No hyperparameter tuning
* No advanced architectures (e.g., deeper networks, regularization, dropout)

---

## Future Improvements

* Time-series based train-test split (train on past seasons, test on future seasons)
* Add Dropout layers
* Try focal loss for imbalance
* Use deeper architecture
* Feature importance analysis
* Add SHAP explainability
* Try ensemble methods
* Calibrate probability thresholds

---

## Conclusion

This project demonstrates the application of deep learning to sports outcome prediction using structured tabular data. It highlights the importance of:

* Handling class imbalance
* Using appropriate evaluation metrics
* Interpreting confusion matrices carefully
* Avoiding over-reliance on accuracy

The model achieves high overall accuracy but reveals the inherent difficulty of predicting race winners due to dataset imbalance and real-world complexity.

---
