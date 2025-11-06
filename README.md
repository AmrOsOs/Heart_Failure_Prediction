# ❤️ Heart Failure Prediction

## 📘 Overview
The **Heart Failure Prediction** project aims to predict the likelihood of heart failure in patients using clinical records.  
It applies multiple **machine learning models** to classify patients based on their medical data, helping to identify high-risk individuals early.

---

## 🎯 Project Goal
The goal of this project is **to predict and classify patients who are at risk of heart failure** using clinical features from patient records.  
By applying several machine learning models, we can compare performance and gain insights into the most effective predictors.

---

## 🧠 Machine Learning Models Used
This project implements multiple models to ensure robust predictions:  
- K-Nearest Neighbors (KNN)  
- Decision Tree Classifier  
- Gaussian Naive Bayes  
- Support Vector Classifier (SVC)  
- Random Forest Classifier  
- Gradient Boosting Classifier  

**Evaluation Metrics:**  
- Confusion Matrix  
- Classification Report (Accuracy, Precision, Recall, F1-Score)

---

## 🧰 Technologies & Libraries Used
| Category | Tools |
|-----------|--------|
| **Programming Language** | Python |
| **Data Analysis Libraries** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn |
| **Development Environment** | Jupyter Notebook |

---

## 📦 Python Imports
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, classification_report
