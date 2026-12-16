# Autism Traits Classification Using Machine Learning

## About the Project

This project was developed as a **university course project** for the CSCI441 – Machine Learning course at the Lebanese International University (LIU).

The project focuses on applying Machine Learning techniques to classify autism-related traits using behavioral screening data collected through the Q-Chat-10 questionnaire.

The main objective is to gain practical experience in data preprocessing, implementing classification algorithms, training models, evaluating their performance, and comparing different Machine Learning approaches.

The classification task predicts one of two classes:

- **Yes:** Potential autism traits.
- **No:** No potential autism traits according to the dataset's classification.

**Disclaimer:** This project is developed for academic and educational purposes only. It is not a medical diagnostic tool and cannot replace professional clinical assessment.

## Team Members

- Rama Al Moussawi
- Rasha Raad

## Course Information

| Detail | Information |
|---|---|
| Course | CSCI441 – Machine Learning |
| Instructor | Dr. Nayef Saleh |
| University | Lebanese International University (LIU) |
| Project Type | University Course Project |

## Dataset

The project uses the **Autistic Spectrum Disorder Screening Data for Toddlers** dataset.

### Dataset Overview

- **Number of Records:** 1,054
- **Original Attributes:** 18
- **Behavioral Features:** A1–A10
- **Target Variable:** `Class/ASD Traits`

The dataset contains behavioral screening responses collected through the Q-Chat-10 questionnaire.

The target class is derived from the Q-Chat-10 score. According to the dataset's classification rule, a score greater than 3 indicates potential autism traits.

## Data Preprocessing

Several preprocessing steps were performed to prepare the dataset for Machine Learning:

1. Loaded the dataset using Pandas.
2. Checked for missing values and duplicate records.
3. Removed unnecessary columns such as `Case_No` and `Qchat-10-Score` from the input features.
4. Applied One-Hot Encoding to categorical features.
5. Separated the dataset into input features (X) and target variable (y).
6. Split the dataset into training and testing sets.
7. Applied StandardScaler for the K-Nearest Neighbors (KNN) algorithm.

### Train-Test Split

The dataset was divided as follows:

| Dataset | Percentage | Number of Records |
|---|---:|---:|
| Training Set | 80% | 843 |
| Testing Set | 20% | 211 |

- **Random State:** 42

## Machine Learning Algorithms

Five classification algorithms were implemented and compared:

### 1. Naive Bayes

A probabilistic classification algorithm based on Bayes' theorem.

### 2. Decision Tree

A tree-based algorithm that makes predictions through a sequence of decision rules.

### 3. Random Forest

An ensemble learning algorithm that combines multiple decision trees to improve prediction performance.

### 4. Logistic Regression

A classification algorithm used to estimate the probability of belonging to a particular class.

### 5. K-Nearest Neighbors (KNN)

A distance-based classification algorithm that predicts a class based on the nearest data points. Different values of k were evaluated, and k = 9 was selected.

## Model Evaluation and Results

The models were evaluated using the testing dataset.

### Accuracy Comparison

| Algorithm | Accuracy |
|---|---:|
| Naive Bayes | 63.03% |
| Decision Tree | 95.26% |
| Random Forest | 97.63% |
| Logistic Regression | 100.00% |
| KNN (k = 9) | 93.84% |

### Best Performing Model

Logistic Regression achieved the highest accuracy of **100.00%** on the current test set.

Random Forest achieved the second-highest accuracy of **97.63%**, followed by Decision Tree, KNN, and Naive Bayes.

These results represent performance on the specific train-test split used in this project.

### Evaluation Metrics

The following evaluation methods were used:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

These metrics provide a more detailed understanding of model performance, including correct predictions and classification errors.

## Technologies and Tools

The following technologies and tools were used:

- **Python:** Main programming language.
- **Pandas:** Data loading and manipulation.
- **Scikit-learn:** Data preprocessing and Machine Learning algorithms.
- **Matplotlib:** Data visualization.
- **Jupyter Notebook:** Data exploration and experimentation.
- **Visual Studio Code:** Development environment.
- **Git and GitHub:** Version control, project sharing, and collaboration between team members.

## Project Structure

```text
AutismML/
│
├── dataset/
│   └── toddler_dataset.csv
│
├── models/
│   ├── DecisionTree.py
│   ├── KNN.py
│   ├── LogisticRegression.py
│   ├── NaiveBayes.py
│   ├── RandomForest.py
│   ├── X_test.csv
│   ├── X_train.csv
│   ├── y_test.csv
│   └── y_train.csv
│
├── notebooks/
│   └── DataUnderstanding.ipynb
│
├── results/
│
├── requirements.txt
│
└── README.md
```

### Folder Description

- **dataset/:** Contains the original dataset used in the project.
- **models/:** Contains the Python implementation files for the classification algorithms and the training/testing CSV files.
- **notebooks/:** Contains the Jupyter Notebook used for data understanding and exploration.
- **results/:** Reserved for evaluation results, graphs, and visualizations.
- **requirements.txt:** Contains the Python libraries required to run the project.

## Limitations and Future Improvements

Although the models achieved promising accuracy scores, the project has some important limitations:

- The target variable is derived from the same Q-Chat-10 behavioral responses used as input features.
- Therefore, the models may learn the dataset's label-generation rule rather than independently identify autism.
- The results do not demonstrate independent clinical diagnostic ability.
- Cross-validation could provide a more reliable evaluation of model performance.
- Preprocessing should ideally be fitted on the training data only to avoid data leakage.
- Testing on independent datasets would help evaluate how well the models generalize to unseen data.

### Future Improvements

Possible future improvements include:

- Applying cross-validation.
- Improving the preprocessing and evaluation pipeline.
- Testing the models on additional independent datasets.
- Exploring other classification algorithms.
- Investigating model interpretability.

## Conclusion

This university course project demonstrates the application of Machine Learning algorithms to autism-related screening data.

Through implementing and comparing five classification algorithms, we gained practical experience in data preprocessing, model training, classification, and performance evaluation.

The project also highlights the importance of understanding model limitations and interpreting evaluation results carefully.

---

**Developed as a university course project for CSCI441 – Machine Learning at Lebanese International University (LIU).**