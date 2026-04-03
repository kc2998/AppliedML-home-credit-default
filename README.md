# From Trees to Neural Networks: GBDT vs MLP on Home Credit Default Risk

COMS4995 Applied Machine Learning, Spring 2026

## Overview

This project compares Gradient Boosted Decision Trees (XGBoost) and Multi-Layer Perceptrons (scikit-learn MLPClassifier) on a loan default prediction task. The dataset contains 307,511 applications from the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) Kaggle competition, with a binary target indicating whether the applicant defaulted (8%) or repaid (92%).

Both models are trained on the same 70/15/15 stratified split and evaluated on identical held-out test data. XGBoost outperforms the MLP on four of five metrics, with AUC-PR of 0.255 versus 0.190. Full results and discussion are in the accompanying report.

## Results

### Data Overview

![EDA Overview](figures/fig1_eda_overview.png)

**a**, TARGET class distribution showing severe imbalance. **b**, Top-20 columns by missing value percentage. **c**, Pearson correlation heatmap for the 10 features most correlated with TARGET. **d**, Distribution of the engineered credit-to-income ratio by TARGET class.

### XGBoost Training Dynamics

![GBDT Training](figures/fig2_gbdt_training_dynamics.png)

**a**, Training versus validation log-loss for the tuned model. **b**, Top-15 features by importance (gain). **c**, Validation loss curves for three learning rates. **d**, Overfitting gap for the unregularized baseline versus the tuned model.

### MLP Training Dynamics

![MLP Training](figures/fig3_mlp_training_dynamics.png)

**a**, Training loss curve for the best model. **b**, Validation F1 and AUC-PR across three architectures; the simplest network performs best. **c**, ReLU versus tanh convergence. **d**, Loss curves for three learning rates.

### Test Set Comparison

| Metric    | XGBoost   | MLP       |
|-----------|-----------|-----------|
| Accuracy  | **0.732** | 0.676     |
| Precision | **0.180** | 0.152     |
| Recall    | 0.653     | **0.658** |
| F1        | **0.283** | 0.247     |
| AUC-PR    | **0.255** | 0.190     |

![Confusion Matrices](figures/fig5_supplementary_analysis.png)

**a**, XGBoost confusion matrix. **b**, MLP confusion matrix. Both models achieve similar recall on the default class, but XGBoost produces fewer false positives.

## Setup

```bash
bash setup_env.sh
```

Download `application_train.csv` from the [Kaggle competition page](https://www.kaggle.com/c/home-credit-default-risk) and place it in `data/`.

## Repository Structure

```
hw2_home_credit.ipynb    Main notebook (all code)
figures/                 Composite panel figures
data/                    Dataset (gitignored)
setup_env.sh             Dependency installation
```
