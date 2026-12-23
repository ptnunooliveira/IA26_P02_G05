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
IA26_P02_G##/
├── data/
│   └── heart.csv          # dataset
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


## Classify Results
| Model | Variable | Validation F1
| :--- | :--- |
| Logistic Regression | lr_tuned | 0.896 |
| Random Forest | rf_tuned | 0.896 |
| Stacking (without SVM) | stack_tuned | 0.894 |
| AdaBoost | ada_tuned | 0.893 |
| Bagging | bag_tuned | 0.891 |
| k-NN | knn_tuned | 0.890 | 
| SVM | svm_tuned | 0.890 |
| Gradient Boosting | gb_tuned | 0.889 |
| Naive Bayes | nb_tuned | 0.886 |
| Decision Tree | tree_tuned | 0.853 |