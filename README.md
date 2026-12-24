# IA26_P02_G05 — Heart Disease: Machine Learning Project

Project 02 of the Artificial Intelligence course (2026/27), Degree in Computer Systems Engineering, IPCA.

The goal is to apply different Machine Learning approaches to the
[Heart Failure Prediction dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
(918 patients, 11 clinical features and the target `HeartDisease`):

- **Classification**: predict whether a patient has heart disease;
- **Clustering**: group patients with similar clinical profiles;
- **Association rules**: find relationships between clinical characteristics (Apriori).

## Group

| Name | Number |
| :--- | :--- |
| Nuno Oliveira | 31550 |
| Marina Silva | 31029 |
| Nelson Cruz | 31103 |
| Ricardo Pinto | 14865 |

## Project structure

```
IA26_P02_G05/
├── data/
│   └── heart.csv          # dataset
├── models/
│   └── final_model.pkl    # final classification model (created by 02_classify.ipynb)
├── 01_eda.ipynb           # exploratory data analysis
├── 02_classify.ipynb      # classification
├── 03_clusters.ipynb      # clustering
├── 04_assoc_rules.ipynb   # association rules
├── requirements.txt
└── README.md
```

## How to run

Requires **Python 3.11 or later**.

1. Open a terminal in the project folder and create a virtual environment:
   ```
   python -m venv .venv
   ```
2. Activate it:
   - Windows: `.venv\Scripts\activate`
   - macOS / Linux: `source .venv/bin/activate`
3. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Start Jupyter and open the notebooks in order (`01` → `04`):
   ```
   jupyter notebook
   ```
5. In each notebook, choose **Run All**. The dataset is read from `data/heart.csv`, so no extra download is needed.

## Classification results

All models were tuned with **5-fold stratified cross-validation on the training set** (70% of the patients). The test set (30%, 276 patients) was used only once, for the final comparison.

| Model | Variable | Validation F1 | Test F1 |
| :--- | :--- | :---: | :---: |
| Random Forest | `rf_tuned` | 0.896 | 0.873 |
| Logistic Regression | `lr_tuned` | 0.896 | 0.854 |
| Stacking (without SVM) | `stack_tuned` | 0.894 | 0.861 |
| AdaBoost | `ada_tuned` | 0.893 | 0.875 |
| Bagging | `bag_tuned` | 0.891 | 0.847 |
| k-NN | `knn_tuned` | 0.890 | 0.864 |
| SVM | `svm_tuned` | 0.890 | 0.853 |
| Gradient Boosting | `gb_tuned` | 0.889 | 0.872 |
| Naive Bayes | `nb_tuned` | 0.886 | 0.841 |
| Decision Tree | `tree_tuned` | 0.853 | 0.864 |

**Final model: Random Forest** (100 trees, `max_features = 2`, `min_samples_leaf = 2`). It was chosen because it misses the fewest sick patients (15 false negatives out of 153), has the best and most stable cross-validation score, and has a small drop on the test set. On the test set: **F1 = 0.873, recall = 0.902, accuracy = 0.855**.

The final model is saved in `models/final_model.pkl`, together with the list of features, the training median of `Cholesterol` and the decision threshold. It must be loaded with the same version of scikit-learn listed in `requirements.txt`.