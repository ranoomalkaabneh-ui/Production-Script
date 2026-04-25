# Production-Script

# Petra Telecom Model Comparison CLI

Production-ready command-line tool for comparing machine learning models for customer churn prediction.

---

##  Run

bash
python compare_models.py --data-path data/telecom_churn.csv
```

---

##  Options

data-path → path to input dataset (required)
output-di` → output folder (default: ./output)
n-folds → number of cross-validation folds (default: 5)
random-seed → random seed (default: 42)
dry-run→ validate only (no training)

---

##  Output Files

The script saves the following files:

* `comparison_table.csv` → model performance metrics
* `pr_curves.png` → Precision-Recall curves
* `calibration_curves.png` → calibration plots
* `best_model.joblib` → best trained model
* `threshold_sweep.csv` → threshold results
* `threshold_sweep.png` → threshold plot
* `comparison_summary.txt` → final summary

---

##  Threshold Optimization

The script tests thresholds from **0.10 to 0.90** and selects the best one based on:

* Maximum **150 alerts per month**
* Highest possible **recall**

---

##   Run

```bash
python compare_models.py --data-path data/telecom_churn.csv --dry-run
```

Validates data and prints configuration without training models.

---

##  Goal

This project demonstrates how to move from a notebook workflow to a **production CLI pipeline** that is reusable and easy to run.

---

## Author

Petra Telecom Churn Prediction Project
