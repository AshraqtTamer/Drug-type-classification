# Drug Classification Model Comparison

This project analyzes a medical dataset to predict which of five drugs is most appropriate for a patient based on biological factors such as Age, Sex, Blood Pressure, and Cholesterol levels. It explores multiple classification algorithms and dimensionality reduction techniques.

---

## 📌 Project Overview

The goal is to automate drug prescription recommendations using machine learning. The pipeline includes:

1. **Categorical Encoding**: Converting text-based medical data (e.g., "HIGH" BP) into numerical format.
2. **Binary Target Transformation**: Focused analysis on specific drug types (e.g., `DrugB`).
3. **Model Benchmarking**: Evaluating Logistic Regression, SVM, and LDA.
4. **Dimensionality Reduction**: Using Linear Discriminant Analysis (LDA) to visualize class separation.

---

## 📊 Dataset Insights

The `drug200.csv` dataset contains 200 patient records with the following features:

* **Age**: Patient's age.
* **Sex**: Gender (Encoded: 0 for Female, 1 for Male).
* **BP**: Blood Pressure (Encoded: Low, Normal, High).
* **Cholesterol**: Cholesterol levels (Encoded: Normal, High).
* **Na_to_K**: Sodium-to-potassium ratio in the blood.
* **Drug (Target)**: The medication prescribed (DrugY, drugC, drugX, drugA, drugB).

---

## 🛠️ Tech Stack

* **Data Analysis**: Pandas, NumPy.
* **Visualization**: Matplotlib, Seaborn.
* **Machine Learning (Scikit-Learn)**:
* `LogisticRegression`
* `SVC` (Support Vector Classifier)
* `LinearDiscriminantAnalysis` (LDA)
* `LabelEncoder`



---

## 🚀 Key Experiments & Results

### 1. Model Comparison

The models were tested on their ability to classify the dataset (specifically focusing on binary outcomes like `drugB` detection):

| Model | Accuracy Score |
| --- | --- |
| **Logistic Regression** | 97.5% |
| **SVM (Default Kernel)** | 92.5% |
| **LDA (Classifier)** | 97.5% |

### 2. LDA Decomposition

Linear Discriminant Analysis was used to reduce the feature space into two components for visualization. This reveals how well-separated the different drug classes are based on patient attributes.

### 3. Combined LDA + SVM

By first transforming the data using LDA and then applying an SVM classifier, the model achieved a high accuracy of **97.5%**, demonstrating that reducing noise through dimensionality reduction can maintain or improve performance.

---

## ⚙️ How to Use

1. **Pre-processing**: The script uses `LabelEncoder` to transform `Sex`, `BP`, and `Cholesterol`.
2. **Splitting**: Data is split into 80% training and 20% testing using `train_test_split`.
3. **Inference**:
```python
# Example prediction call
y_pred = log_reg.predict(x_test)

```



**Would you like me to help you expand the code to handle multi-class classification for all five drugs simultaneously instead of just binary classification?**
