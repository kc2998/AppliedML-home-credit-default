# From Trees to Neural Networks: GBDT vs MLP on Home Credit Default Risk

COMS4995 Applied Machine Learning, Spring 2026

## Introduction

This report compares Gradient Boosted Decision Trees (XGBoost) and Multi-Layer Perceptrons (scikit-learn MLPClassifier) on a binary classification task using the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset. The objective is to predict whether a loan applicant will default (`TARGET = 1`) given application, credit and demographic information.

The dataset contains 307,511 loan applications described by 122 features spanning income, credit amounts, employment history, housing characteristics and external credit bureau scores. The target is heavily imbalanced: 8.07% of applicants default versus 91.93% who repay. A classifier that predicts the majority class for every sample achieves 92% accuracy while catching zero defaults. For this reason we adopt AUC-PR (average precision) as the primary evaluation metric, supplemented by accuracy, precision, recall and F1.

## Data Preparation

Of the 122 original columns, 67 contain at least one missing value. Columns with more than 60% missingness were dropped (30 columns, predominantly housing detail variants). The 60% threshold was chosen to preserve `EXT_SOURCE_1` (56% missing), which is the third strongest predictor of default despite its sparsity. Remaining missing values were imputed with the column median, fit exclusively on the training set to prevent data leakage.

The `DAYS_EMPLOYED` column contained an anomalous placeholder value of 365,243 in 18% of rows, corresponding to pensioners and unemployed applicants. This value was replaced with NaN for imputation and a binary indicator was created to preserve the signal. Four rows with invalid `CODE_GENDER` entries were removed.

Five ratio features were constructed to capture relative financial burden: credit-to-income ratio, annuity-to-income ratio, credit-to-annuity ratio, employment-to-age ratio and income per family member. These ratios are motivated by the observation that raw dollar amounts are less discriminative than the relationships between them.

All categorical columns were label-encoded. The dataset was split into train (70%), validation (15%) and test (15%) sets, stratified on TARGET. For the MLP, all features were standardized using `StandardScaler` fit on the training set only. Standardization is necessary for neural networks because gradient descent updates are sensitive to feature scale. Tree-based models are invariant to monotonic transformations, making scaling unnecessary.

![Figure 1](figures/fig1_eda_overview.png)
> **Figure 1.** Data overview. **a** TARGET class distribution showing severe imbalance (92% non-default vs 8% default). **b** Top-20 columns by missing value percentage before imputation. **c** Pearson correlation heatmap for the 10 features most correlated with TARGET. **d** Distribution of the engineered credit-to-income ratio separated by TARGET class. Defaulting applicants tend toward higher leverage.

## GBDT: XGBoost Results

An XGBClassifier was trained with `scale_pos_weight` set to the class ratio (11.39) to upweight the minority class. Early stopping monitored validation log-loss, halting training if no improvement occurred within 50 rounds.

Three learning rates were evaluated: 0.01, 0.1 and 0.3. At lr = 0.01 the model achieved the best validation AUC-PR (0.254) but required the full 3,000 rounds without triggering early stopping. At lr = 0.3 the model converged rapidly but overfitted, reaching its best iteration at round 1,130 with the lowest AUC-PR of 0.185.

`RandomizedSearchCV` (20 iterations, 3-fold CV, AUC-PR scoring) explored six parameters. The search selected `max_depth = 3`, `reg_alpha = 10.0`, `reg_lambda = 1.0`, `subsample = 0.8` and `learning_rate = 0.1` with a CV AUC-PR of 0.247. The shallow tree depth and strong L1 regularization represent a substantial departure from the baseline (`max_depth = 6`, no regularization), which showed a widening train-validation gap indicative of overfitting.

Feature importance reveals that external credit bureau scores (`EXT_SOURCE_2`, `EXT_SOURCE_3`, `EXT_SOURCE_1`) dominate the ranking, followed by days-based features and engineered ratios. External credit assessments aggregate a borrower's full repayment history and carry stronger signal than any single application-level feature.

![Figure 2](figures/fig2_gbdt_training_dynamics.png)
> **Figure 2.** XGBoost training dynamics. **a** Training versus validation log-loss for the tuned model. **b** Top-15 features by importance (gain). **c** Validation loss curves for three learning rates. **d** Overfitting gap (validation loss minus training loss) for the unregularized baseline versus the tuned model.

## MLP Results

An MLPClassifier was trained on standardized features with early stopping and a patience of 20 epochs. Because MLPClassifier provides no `class_weight` parameter, the minority class was oversampled to 50/50 balance using `RandomOverSampler` before training. Without oversampling the network learned to predict the majority class almost exclusively (F1 < 0.02).

Three architectures were compared: (64,), (128, 64) and (256, 128, 64). The simplest single-layer network achieved the best validation F1 (0.239) and AUC-PR (0.184). Deeper networks performed progressively worse, likely because larger architectures memorize the duplicated minority samples introduced by oversampling. ReLU outperformed tanh in both convergence speed and final validation metrics, consistent with its advantage of avoiding vanishing gradients.

Learning rate proved to be the most critical parameter. At lr = 0.01 the model achieved the best validation F1 (0.221) and AUC-PR (0.151). At lr = 0.1 the network diverged entirely, producing an AUC-PR of 0.081 (equivalent to the base rate), with early stopping triggering after only 22 epochs. The final model used an architecture of (64,), ReLU activation, lr = 0.01 and L2 regularization alpha = 0.001.

![Figure 3](figures/fig3_mlp_training_dynamics.png)
> **Figure 3.** MLP training dynamics. **a** Training loss curve for the best model showing smooth convergence. **b** Validation F1 and AUC-PR for three network architectures. The simplest network performs best. **c** ReLU versus tanh convergence. **d** Loss curves for three learning rates. lr = 0.1 diverges rapidly.

## GBDT vs MLP Comparison

Both models were evaluated on the identical held-out test set (46,127 samples).

| Metric    | XGBoost   | MLP       |
|-----------|-----------|-----------|
| Accuracy  | **0.732** | 0.676     |
| Precision | **0.180** | 0.152     |
| Recall    | 0.653     | **0.658** |
| F1        | **0.283** | 0.247     |
| AUC-PR    | **0.255** | 0.190     |

XGBoost outperforms the MLP on four of five metrics. The exception is recall, where the two models are effectively tied (65.3% versus 65.8%). AUC-PR favours XGBoost by a margin of 34% (0.255 versus 0.190). Training times were comparable at 20.3 s (XGBoost) and 24.3 s (MLP).

Both models sacrifice raw accuracy to achieve meaningful recall on the minority class. A naive majority-class predictor would achieve 92% accuracy but 0% recall. Precision remains low for both models (18% and 15%), meaning that most flagged applicants are false positives. In a deployed lending system the classification threshold would be tuned to the business cost of false positives relative to missed defaults.

![Figure 4](figures/fig5_supplementary_analysis.png)
> **Figure 4.** Confusion matrices on the held-out test set. **a** XGBoost. **b** MLP. Both models achieve similar recall on the default class but XGBoost produces fewer false positives.

## Discussion

The results confirm the widely observed advantage of gradient-boosted trees over basic neural networks on structured tabular data.

XGBoost offers multiple complementary regularization mechanisms: shallow tree depth, learning rate shrinkage, subsampling and L1/L2 penalties on leaf weights. The MLP relies on L2 weight decay and early stopping, with no built-in mechanism for class imbalance. The need for external oversampling introduced its own complication: duplicated minority samples allowed deeper networks to memorize training data, which is why the simplest architecture outperformed larger ones.

Interpretability differs qualitatively. XGBoost provides feature importance scores directly, revealing that external credit bureau scores carry the strongest signal. In a lending context where regulators require explanations for credit decisions this transparency is valuable. The MLP offers no comparable built-in explanation.

The two model families also differ in their handling of heterogeneous input. XGBoost natively learns optimal split directions for missing values and captures both ordinal and categorical structure through threshold comparisons. The MLP requires complete numeric input with standardized scale, imposing a heavier preprocessing burden.

The MLP proved far more sensitive to hyperparameter choices. A learning rate of 0.1 caused complete divergence, whereas XGBoost produced competitive results across learning rates spanning an order of magnitude. This fragility reinforces that tree-based ensembles offer a more favourable effort-to-performance ratio for practitioners working with structured data.

Several limitations should be noted. Only the main application table was used; incorporating bureau, installment and credit card history tables could improve both models. The MLPClassifier from scikit-learn lacks batch normalization, dropout and learning rate scheduling. Label encoding of high-cardinality categoricals may not be optimal for the MLP, where entity embeddings could better capture categorical structure.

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
