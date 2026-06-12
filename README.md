# Titanic Survival Prediction Using Machine Learning

## Project Overview

This project aims to predict whether a passenger survived the RMS Titanic disaster using Machine Learning techniques. The project uses the Titanic dataset and applies data preprocessing, feature engineering, model training, and cross-validation to build and evaluate a classification model.

The objective is to determine the likelihood of survival based on passenger characteristics such as age, gender, ticket class, fare, and family relationships onboard.

---

## Problem Statement

The sinking of the RMS Titanic is one of the most well-known maritime disasters in history. Not all passengers had the same chance of survival, and factors such as gender, age, and passenger class influenced survival outcomes.

This project seeks to answer the question:

**Can we predict whether a passenger survived the Titanic disaster based on available passenger information?**

---

## Dataset

Dataset: Titanic Dataset

The dataset contains information about passengers aboard the Titanic, including:

* Passenger Class (Pclass)
* Gender (Sex)
* Age
* Number of Siblings/Spouses aboard (SibSp)
* Number of Parents/Children aboard (Parch)
* Fare
* Embarkation Port (Embarked)
* Survival Status (Target Variable)

### Target Variable

**Survived**

* 1 = Survived
* 0 = Did Not Survive

---

## Project Workflow

### 1. Data Exploration

The dataset was examined to understand its structure, identify missing values, and determine data types.

Methods used:

```python
df.head()
df.info()
df.isnull().sum()
```

### 2. Data Cleaning

Several preprocessing steps were performed to prepare the data for machine learning.

#### Removed Unnecessary Columns

The following columns were removed because they were not useful for prediction:

* PassengerId
* Name
* Ticket
* Cabin

#### Handling Missing Values

Missing values were filled using appropriate statistical techniques:

* Age → Median value
* Fare → Median value
* Embarked → Most frequent value (Mode)

### 3. Feature Engineering

Machine learning models require numerical input.

#### Gender Encoding

| Original Value | Encoded Value |
| -------------- | ------------- |
| Male           | 0             |
| Female         | 1             |

#### Embarkation Encoding

One-Hot Encoding was applied to convert embarkation categories into numerical features.

### 4. Feature Selection

#### Features (X)

* Pclass
* Sex
* Age
* SibSp
* Parch
* Fare
* Embarked

#### Target (y)

* Survived

### 5. Model Training

The classification model used in this project is:

**Logistic Regression**

Reason for selection:

* Suitable for binary classification problems
* Easy to interpret
* Efficient and widely used

```python
model = LogisticRegression(max_iter=1000)
```

### 6. Model Evaluation

To evaluate model performance reliably, 5-Fold Cross Validation was applied.

Cross-validation works by:

1. Splitting the dataset into 5 equal parts.
2. Training the model on 4 parts.
3. Testing on the remaining part.
4. Repeating the process 5 times.
5. Calculating the average accuracy.

Benefits:

* Reduces overfitting
* Provides a more reliable performance estimate
* Uses the entire dataset efficiently

```python
scores = cross_val_score(model, X, y, cv=5)
```

---

## Results

### Cross Validation Scores

(Add your actual scores here)

Example:

```text
[0.76, 0.79, 0.80, 0.75, 0.78]
```

### Average Accuracy

(Add your actual accuracy here)

Example:

```text
0.776
```

### Interpretation

The model correctly predicted passenger survival approximately 77.6% of the time on unseen data.

---

## Challenges Encountered

### Missing Values

The dataset contained missing values in:

* Age
* Fare
* Embarked

These were resolved using median and mode imputation techniques.

### Categorical Data

Machine learning algorithms cannot process text values directly. Encoding techniques were used to convert categorical variables into numerical form.

### Model Evaluation

Cross-validation was used instead of a single train-test split to ensure a more robust evaluation.

---

## Technologies Used

* Python
* Google Colab
* Pandas
* NumPy
* Scikit-Learn

---

## How to Run the Project

1. Open Google Colab.
2. Upload the Titanic dataset.
3. Run all notebook cells sequentially.
4. Perform data cleaning and preprocessing.
5. Train the Logistic Regression model.
6. Execute cross-validation.
7. Review the evaluation results.

---

## Learning Outcomes

Through this project, I learned how to:

* Explore and understand datasets
* Clean and preprocess data
* Handle missing values
* Encode categorical variables
* Build a classification model
* Apply cross-validation
* Interpret model performance

---

## Author

**Issa Rukayat Morayo**

Machine Learning Project – Titanic Survival Prediction
