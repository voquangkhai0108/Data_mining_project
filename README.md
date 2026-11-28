# Heart Disease Classification – Data Mining Project
Data mining about heart disease

IT160IU - Data Mining, Fall 2026. A classification framework built from scratch on the
[Heart Disease dataset](https://www.kaggle.com/datasets/oktayrdeki/heart-disease)

## Project Overview
This project applies data mining and machine learning techniques to predict the presence of heart disease using patient health-related information.

The main objective is to build, train, and evaluate multiple classification models using the Weka machine learning library. The project compares different algorithms to investigate their performance in predicting whether a patient has heart disease.

The implemented classification algorithms include:
- J48 Decision Tree
- Naive Bayes
- Logistic Regression
- Random Forest

The project covers data preprocessing, exploratory data analysis, model training, prediction, and model evaluation using a 10-fold cross-validation approach.

The classification models are evaluated using a stratified 80/20 train-test split. Additionally, 10-fold cross-validation is used for further model evaluation and comparison.

## Team & Task Assignment

| Member    | Responsibilities  |
|-----------|-------------------------------|
| Vo Quang Khai  | Dataset collection, data preprocessing, and exploratory data analysis      |       
| Hua Thuy Hong Ngoc  | J48 Decision Tree, Naive Bayes, Logistic Regression, and Random Forest implementation   | 
| Nguyen Huynh Anh Thu  | Model evaluation using 10-fold cross-validation      | 

## Dataset

- **Raw file:** `code/dataset/heart_disease.csv` — 10,000 rows, 21 columns (20 attributes + target)
- **Target:** `Heart Disease Status` (`Yes` / `No`) — imbalanced, ~80% No / ~20% Yes
- **9 numeric attributes:** Age, Blood Pressure, Cholesterol Level, BMI, Sleep Hours, Triglyceride Level,
  Fasting Blood Sugar, CRP Level, Homocysteine Level
- **11 categorical attributes:** Gender, Exercise Habits, Smoking, Family Heart Disease, Diabetes,
  High Blood Pressure, Low HDL Cholesterol, High LDL Cholesterol, Alcohol Consumption, Stress Level,
  Sugar Consumption

## Project Structure

```
code/
├── src/
│   ├── Preprocessing.ipynb           (Python - data cleaning)
│   ├── DataAnalysis.java             (data analysis + ARFF export)
│   ├── LoadModel.java                (load and test saved classification models)
│   ├── DecisionTreeJ48.java          (train and evaluate J48 Decision Tree)
│   ├── NaiveBayesModel.java          (train and evaluate Naive Bayes)
│   ├── LogisticRegressionModel.java  (train and evaluate Logistic Regression)
│   └── RandomForestModel.java        (train and evaluate Random Forest)
├── lib/
│   └── weka.jar
├── dataset/
│   ├── heart_disease.csv            (raw)
│   ├── cleaned_heart_disease.csv    (output of Preprocessing.ipynb)
│   ├── train.arff                   (output of DataAnalysis.java)
│   └── test.arff                    (output of DataAnalysis.java)
├── models/
│   ├── j48.model
│   ├── logistic.model
│   ├── random_forest.model
│   └── naive_bayes.model
└── results/
    ├── j48_predictions.csv
    ├── LogisticRegression_predictions.csv
    ├── RandomForest_prediction.csv
    └── NaiveBayes_prediction.csv

```

---

## Dataset & Pre-processing

Per the instructor's guidance, this step is split across two languages: **Python is used only for
data cleaning and to export a clean CSV; all data analysis and the ARFF export are done in Java/Weka.**

### 1. `Preprocessing.ipynb` (Python) — Data Cleaning

Reads the raw CSV and performs:
- Duplicate check (0 found)
- Missing value handling:
  - `Alcohol Consumption` (~25.9% missing) → recoded as its own category, `"Unknown"`
  - All other columns (<0.3% missing each) → affected rows dropped (468 rows, 4.68% of data;
    class ratio unchanged, ≈80/20 before and after)
- Exports `code/dataset/cleaned_heart_disease.csv` (9,532 rows × 21 columns, 0 missing values)

**Run:** open in Jupyter / VS Code and Run All. Default paths assume the notebook sits in `code/src/`
and reads/writes relative to `code/dataset/`.

### 2. `DataAnalysis.java` (Java) — Data Analysis + ARFF Export

Reads `cleaned_heart_disease.csv` and, entirely in Java/Weka, performs:
- Target variable distribution
- Outlier detection (IQR rule) on all 9 numeric attributes
- Multicollinearity check among numeric attributes (Pearson correlation)
- Numeric attributes vs. target: correlation + t-test
- Categorical attributes vs. target: chi-square test of independence
- Stratified 80/20 train/test split (fixed seed, reproducible)
- ARFF export: `train.arff`, `test.arff`

**Key findings:**
- 0 outliers in any numeric attribute; max pairwise correlation between numeric attributes = 0.023
  (no multicollinearity)
- Only `BMI` is statistically significant vs. the target (r = 0.021, p = 0.039) — significant but
  practically negligible (very small correlation, large sample size n = 9,532)
- No categorical attribute is significantly associated with the target (all p > 0.3)
- **Conclusion:** no single attribute is individually predictive of heart disease in this dataset —
  relevant for interpreting Step 2-4 results (a model that only reaches ~80% accuracy may just be
  predicting the majority class; Precision/Recall/F1 of the "Yes" class should be reported, not
  Accuracy alone)

**Compile & run** (from `code/src/`):
```
javac -cp "../lib/weka.jar" -d . DataAnalysis.java
java --add-opens java.base/java.lang=ALL-UNNAMED -cp "../lib/weka.jar;." DataAnalysis
```
(On Linux/Mac, replace `;` with `:` in the classpath.)

### Requirements

- **Java JDK 8+** and **`weka.jar`** (place at `code/lib/weka.jar`) — needed for `DataAnalysis.java`
  and every other `.java` file in this project.
- **Python 3 + pandas** — needed only for `Preprocessing.ipynb`.

---

## Classification Algorithms

### 1. J48 Decision Tree 
J48 is a decision tree classification algorithm based on the C4.5 algorithm.
It constructs a decision tree by selecting attributes that provide useful information for splitting the training data.

Implementation file: `src/DecisionTreeJ48.java`

Main tasks:
- Load the training dataset.
- Build the J48 classification model.
- Measure training time.
- Display the generated decision tree.
- Save the trained model as models/j48.model.
- Predict class labels for the testing dataset.
- Export prediction results to results/J48_predictions.csv.
- Evaluate model performance using Weka.


Prediction time: 5.009 ms

Evaluation Results:
```
Correctly Classified Instances        1434               75.1966 %
Incorrectly Classified Instances       473               24.8034 %
Kappa statistic                         -0.0212
Mean absolute error                      0.3278
Root mean squared error                  0.4554
Relative absolute error                102.1889 %
Root relative squared error            113.6609 %
Total Number of Instances             1907     
```

=== Detailed Accuracy By Class ===
```
                 TP Rate  FP Rate  Precision  Recall   F-Measure  MCC      ROC Area  PRC Area  Class
                 0.927    0.943    0.796      0.927    0.857      -0.025   0.486     0.793     No
                 0.057    0.073    0.164      0.057    0.085      -0.025   0.486     0.192     Yes
Weighted Avg.    0.752    0.768    0.669      0.752    0.702      -0.025   0.486     0.672    
``` 

=== Confusion Matrix ===
```
    a    b   <-- classified as
 1412  112 |    a = No
  361   22 |    b = Yes
```

### 2. Naive Bayes
Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem. It assumes conditional independence between input features given the target class.

Implementation file: `src/NaiveBayesModel.java`

Main tasks:
- Load the training dataset.
- Build the Naive Bayes classification model.
- Measure training time.
- Save the trained model as models/naive_bayes.model.
- Predict class labels for the testing dataset.
- Export prediction results to results/NaiveBayes_predictions.csv.
- Evaluate model performance using Weka.


Prediction time: 21.583 ms

Evaluation Results:
```
Correctly Classified Instances        1524               79.9161 %
Incorrectly Classified Instances       383               20.0839 %
Kappa statistic                          0     
Mean absolute error                      0.3207
Root mean squared error                  0.4018
Relative absolute error                 99.9753 %
Root relative squared error            100.2803 %
Total Number of Instances             1907  
```   

=== Detailed Accuracy By Class ===
```
                 TP Rate  FP Rate  Precision  Recall   F-Measure  MCC      ROC Area  PRC Area  Class
                 1.000    1.000    0.799      1.000    0.888      ?        0.487     0.798     No
                 0.000    0.000    ?          0.000    ?          ?        0.487     0.198     Yes
Weighted Avg.    0.799    0.799    ?          0.799    ?          ?        0.487     0.678     
```

=== Confusion Matrix ===
```
    a    b   <-- classified as
 1524    0 |    a = No
  383    0 |    b = Yes
  ```

### 3. Logistic Regression
Logistic Regression is a statistical classification algorithm that estimates the probability of a categorical outcome using a logistic function. It is used to predict the probability of a patient belonging to the Yes or No heart disease class.

Implementation file: `src/LogisticRegressionModel.java`

Main tasks:
- Load the training dataset.
- Build the Logistic Regression classification model.
- Measure training time.
- Display the trained model.
- Save the trained model as models/logistic.model.
- Predict class labels for the testing dataset.
- Export prediction results to results/LogisticRegression_predictions.csv.
- Evaluate model performance using Weka.


Prediction time: 9.799 ms

Evaluation Results:
```
Correctly Classified Instances        1524               79.9161 %
Incorrectly Classified Instances       383               20.0839 %
Kappa statistic                          0     
Mean absolute error                      0.3205
Root mean squared error                  0.4015
Relative absolute error                 99.9022 %
Root relative squared error            100.2228 %
Total Number of Instances             1907     
```

=== Detailed Accuracy By Class ===
```
                 TP Rate  FP Rate  Precision  Recall   F-Measure  MCC      ROC Area  PRC Area  Class
                 1.000    1.000    0.799      1.000    0.888      ?        0.494     0.799     No
                 0.000    0.000    ?          0.000    ?          ?        0.494     0.202     Yes
Weighted Avg.    0.799    0.799    ?          0.799    ?          ?        0.494     0.679   
```  

=== Confusion Matrix ===
```
    a    b   <-- classified as
 1524    0 |    a = No
  383    0 |    b = Yes
```

### 4. Random Forest 
Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve classification performance and reduce overfitting.

Implementation file: `src/RandomForestModel.java`

Main tasks:
- Train a Random Forest classification model.
- Measure training time.
- Save the trained model as models/random_forest.model.
- Predict class labels for the testing dataset.
- Export prediction results.
- Evaluate model performance.


Prediction time: 120.139 ms

Evaluation Results:
```
Correctly Classified Instances        1524               79.9161 %
Incorrectly Classified Instances       383               20.0839 %
Kappa statistic                          0     
Mean absolute error                      0.3267
Root mean squared error                  0.4032
Relative absolute error                101.859  %
Root relative squared error            100.6332 %
Total Number of Instances             1907     
```

=== Detailed Accuracy By Class ===
```
                 TP Rate  FP Rate  Precision  Recall   F-Measure  MCC      ROC Area  PRC Area  Class
                 1.000    1.000    0.799      1.000    0.888      ?        0.520     0.812     No
                 0.000    0.000    ?          0.000    ?          ?        0.520     0.219     Yes
Weighted Avg.    0.799    0.799    ?          0.799    ?          ?        0.520     0.693   
```  

=== Confusion Matrix ===
```
    a    b   <-- classified as
 1524    0 |    a = No
  383    0 |    b = Yes
```