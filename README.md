# 🏠 House Price Prediction Using Machine Learning

## 1. Project Overview

The House Price Prediction project uses machine learning algorithms to classify houses into low-priced and high-priced categories based on their features. The system analyzes housing data and predicts whether a house belongs to the low-price or high-price category.

The project implements three machine learning algorithms: Logistic Regression, Decision Tree, and Random Forest. It also evaluates model performance using accuracy, precision, recall, F1-score, ROC curve, AUC score, True Positive Rate (TPR), and False Positive Rate (FPR).

## 2. Objectives

- To develop a machine learning model for house price classification.
- To analyze housing data and identify important property features.
- To classify houses into low-priced and high-priced categories.
- To implement and compare different machine learning algorithms.
- To evaluate model performance using accuracy and other classification metrics.
- To analyze different classification thresholds.
- To visualize model performance using ROC curves and comparison graphs.

## 3. Dataset Information

**Dataset Name:** Housing.csv

The project uses a housing dataset containing residential property information.

**Dataset features include:**
- Price – Actual price of the house.
- Area – Total area of the property.
- Bedrooms – Number of bedrooms.
- Bathrooms – Number of bathrooms.
- Stories – Number of floors.
- Mainroad – Whether the house is connected to the main road.
- Guestroom – Availability of a guest room.
- Basement – Availability of a basement.
- Hot Water Heating – Availability of hot water heating.
- Air Conditioning – Availability of air conditioning.
- Parking – Number of parking spaces.
- Furnishing Status – Furnishing condition of the house.

**Target Variable: Price_Category**
- 0 – Low-priced house.
- 1 – High-priced house.

The median house price is used as the classification cutoff. Houses priced above the median are classified as high-priced, while the remaining houses are classified as low-priced.

## 4. Technologies Used

- **Programming Language:** Python
- **IDE:** Visual Studio Code
- **Dataset Format:** CSV

**Python Libraries:**
- Pandas – Dataset loading and manipulation.
- NumPy – Numerical operations.
- Matplotlib – Graph visualization.
- Seaborn – Statistical data visualization.
- Scikit-learn – Machine learning and model evaluation.

**Machine Learning Algorithms:**
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

## 5. Project Workflow

1. **Dataset Loading:** Import the Housing.csv dataset using Pandas.
2. **Data Cleaning:** Remove duplicate records and missing target values.
3. **Price Classification:** Calculate the median price and create low-price and high-price categories.
4. **Data Preprocessing:** Handle missing values, scale numerical features, and encode categorical features.
5. **Train-Test Splitting:** Divide the dataset into 80% training data and 20% testing data.
6. **Model Training:** Train Logistic Regression, Decision Tree, and Random Forest classifiers.
7. **Threshold Selection:** Apply a classification threshold of 0.50 and compare performance using different threshold values.
8. **Model Evaluation:** Calculate accuracy, precision, recall, F1-score, TPR, FPR, and AUC.
9. **Confusion Matrix:** Generate confusion matrices for each machine learning model.
10. **ROC Curve Analysis:** Plot ROC curves to compare the classification performance of all three models.
11. **Model Comparison:** Compare accuracy and identify the best-performing model.
12. **Graph Visualization:** Generate graphs for accuracy, ROC curves, threshold comparison, and TPR-FPR comparison.

## 6. Conclusion

The House Price Prediction project demonstrates the application of machine learning classification algorithms in analyzing housing data. By implementing Logistic Regression, Decision Tree, and Random Forest, the project compares different models and evaluates their classification performance.

The use of accuracy, precision, recall, F1-score, ROC curves, AUC, TPR, and FPR provides a detailed understanding of model performance. Threshold comparison also helps analyze how different classification thresholds affect prediction results.

Overall, this project provides practical knowledge of machine learning, data preprocessing, classification algorithms, model evaluation, and data visualization.