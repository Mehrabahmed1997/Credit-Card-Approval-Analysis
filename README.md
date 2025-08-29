# Credit-Card-Approval-Analysis

This project focuses on building predictive models to determine whether a credit card application should be approved or not. It involves data preprocessing, training various machine learning algorithms, hyperparameter tuning, and comprehensive model analysis and visualization.

Dataset Overview
The dataset clean_dataset.csv contains various features related to credit card applicants, along with a target variable indicating approval status.

Initial Inspection
The dataset consists of 690 entries with 16 columns. There are no missing values, which simplifies the data cleaning process. The columns include both numerical (e.g., Age, Debt, Income, CreditScore) and categorical features (e.g., Industry, Ethnicity, Citizen).

The target variable, Approved, shows a nearly balanced distribution:

Class 0 (Not Approved): 383 applications (approx. 55.5%)

Class 1 (Approved): 307 applications (approx. 44.5%)

This balanced nature allows for a wider range of evaluation metrics, though we'll still focus on comprehensive measures like precision, recall, and F1-score.

First 5 rows of the dataset:
| Gender | Age | Debt | Married | BankCustomer | Industry | Ethnicity | YearsEmployed | PriorDefault | Employed | CreditScore | DriversLicense | Citizen | ZipCode | Income | Approved |
|:-------|:----|:-----|:--------|:-------------|:---------|:----------|:--------------|:-------------|:---------|:------------|:---------------|:--------|:--------|:-------|:---------|
| 1      | 30.83 | 0    | 1       | 1            | Industrials | White     | 1.25          | 1            | 1        | 1           | 0              | ByBirth | 202     | 0      | 1        |
| 0      | 58.67 | 4.46 | 1       | 1            | Materials | Black     | 3.04          | 1            | 1        | 6           | 0              | ByBirth | 43      | 560    | 1        |
| 0      | 24.5  | 0.5  | 1       | 1            | Materials | Black     | 1.5           | 1            | 0        | 0           | 0              | ByBirth | 280     | 824    | 1        |
| 1      | 27.83 | 1.54 | 1       | 1            | Industrials | White     | 3.75          | 1            | 1        | 5           | 1              | ByBirth | 100     | 3      | 1        |
| 1      | 20.17 | 5.625 | 1       | 1            | Industrials | White     | 1.71          | 1            | 0        | 0           | 0              | ByOtherMeans | 120     | 0      | 1        |

Dataset Info:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 690 entries, 0 to 689
Data columns (total 16 columns):
 #   Column          Non-Null Count  Dtype  
---  ------          --------------  -----  
 0   Gender          690 non-null    int64  
 1   Age             690 non-null    float64
 2   Debt            690 non-null    float64
 3   Married         690 non-null    int64  
 4   BankCustomer    690 non-null    int64  
 5   Industry        690 non-null    object 
 6   Ethnicity       690 non-null    object 
 7   YearsEmployed   690 non-null    float64
 8   PriorDefault    690 non-null    int64  
 9   Employed        690 non-null    int64  
 10  CreditScore     690 non-null    int64  
 11  DriversLicense  690 non-null    int64  
 12  Citizen         690 non-null    object 
 13  ZipCode         690 non-null    int64  
 14  Income          690 non-null    int64  
 15  Approved        690 non-null    int64  
dtypes: float64(3), int64(10), object(3)
memory usage: 86.4+ KB
None

Class Distribution:
|    | Approved |
|:---|:---------|
| 0  | 383      |
| 1  | 307      |

Preprocessing Steps
Before training any models, the data undergoes the following preprocessing steps:

Feature/Target Split: The dataset is divided into features (X) and the target variable (y, which is 'Approved').

Feature Identification: Features are categorized into numerical (Age, Debt, YearsEmployed, Income, CreditScore), categorical (Industry, Ethnicity, Citizen), and binary (remaining features like Gender, Married, etc.).

Numerical Feature Scaling: StandardScaler is applied to numerical features to normalize their range, preventing features with larger magnitudes from dominating the model.

Categorical Feature Encoding: OneHotEncoder is used for categorical features to convert them into a numerical format suitable for machine learning algorithms.

Data Splitting: The dataset is split into training (80%) and testing (20%) sets to ensure the model's performance is evaluated on unseen data.

Logistic Regression Model
Initial Model Training and Evaluation
A baseline Logistic Regression model was trained and evaluated.

Logistic Regression Classification Report:
              precision    recall  f1-score   support

           0       0.81      0.85      0.83        68
           1       0.85      0.80      0.82        70

    accuracy                           0.83       138
   macro avg       0.83      0.83      0.83       138
weighted avg       0.83      0.83      0.83       138

The initial model achieved an accuracy of 83%, providing a solid starting point.

Hyperparameter Tuning
To optimize the Logistic Regression model, GridSearchCV was employed to tune the C parameter (regularization strength) and penalty type (l1 or l2).

Best Parameters found by GridSearchCV:
{'classifier__C': 1, 'classifier__penalty': 'l1'}

Best F1 Score on Cross-Validation Set:
0.87

Tuned Logistic Regression Classification Report:
              precision    recall  f1-score   support

           0       0.84      0.84      0.84        68
           1       0.84      0.84      0.84        70

    accuracy                           0.84       138
   macro avg       0.84      0.84      0.84       138
weighted avg       0.84      0.84      0.84       138

The tuning process improved the model's performance, resulting in an accuracy of 84% and an F1-score of 0.84 for both classes, indicating a well-balanced classifier.

ROC Curve and Feature Coefficients
The Receiver Operating Characteristic (ROC) curve visualizes the model's ability to discriminate between classes.

<img width="691" height="545" alt="image" src="https://github.com/user-attachments/assets/3d0d8c5c-abef-4a65-a162-4aad867fb8d3" />


The AUC (Area Under the Curve) score of 0.90 signifies excellent discrimination power.

The feature coefficients highlight the influence of each variable on the approval prediction:

Feature

Coefficient

remainder__PriorDefault

3.53

num__Income

2.76

cat__Industry_Utilities

1.99

cat__Citizen_Temporary

1.61

cat__Industry_InformationTechnology

1.11

cat__Industry_Healthcare

-0.97

cat__Citizen_ByBirth

-0.92

cat__Citizen_ByOtherMeans

-0.88

remainder__Employed

0.51

cat__Ethnicity_Asian

-0.50

Key Insight: PriorDefault and Income are the most influential features. A positive coefficient indicates a higher likelihood of approval (e.g., higher Income), while a negative coefficient suggests a lower likelihood (e.g., cat__Industry_Healthcare).

Random Forest Model
Model Training and Evaluation
A Random Forest Classifier was also trained, known for its ability to handle complex relationships and provide robust predictions.

Random Forest Classification Report:
              precision    recall  f1-score   support

           0       0.82      0.90      0.86        68
           1       0.89      0.81      0.85        70

    accuracy                           0.86       138
   macro avg       0.86      0.86      0.85       138
weighted avg       0.86      0.86      0.85       138

The Random Forest model achieved an accuracy of 86%, outperforming the Logistic Regression model. It shows high precision for class 1 (approved applications), meaning fewer false positives.

ROC Curve and Feature Importance
The Random Forest ROC Curve boasts an AUC of 0.91, indicating excellent performance in distinguishing between approved and not-approved applications.

<img width="800" height="600" alt="image" src="https://github.com/user-attachments/assets/a33c1f48-a0d6-4dd5-a298-28cc081e7443" />


The feature importance scores for the Random Forest model are as follows:

Feature

Importance

remainder__PriorDefault

0.25

num__CreditScore

0.10

num__YearsEmployed

0.10

num__Income

0.08

num__Debt

0.07

num__Age

0.07

remainder__ZipCode

0.06

remainder__Employed

0.05

cat__Ethnicity_Black

0.02

remainder__Married

0.01

Key Insight: PriorDefault remains the most important feature, consistent with Logistic Regression. However, CreditScore, YearsEmployed, and Debt also show significant importance, highlighting the non-linear relationships captured by the Random Forest.

Individual Tree Rules (Truncated)
Visualizing a single tree helps understand its decision-making process. Due to the complexity, only a truncated text representation is shown here, and a simplified visual tree (max depth 3, top 5 features) was also generated.

Rules for a single Decision Tree (truncated):

The simplified visualization clearly shows how splits on features like num__YearsEmployed and remainder__PriorDefault guide the decision path.

<img width="512" height="340" alt="image" src="https://github.com/user-attachments/assets/57275344-1c2a-4190-8755-6ccd2b42b439" />


Key Insights:

PriorDefault: The plot shows a clear step function, indicating a significant change in the probability of approval when PriorDefault changes from 0 to 1.

CreditScore: As CreditScore increases, the predicted probability of approval also tends to increase.

YearsEmployed: Similar to CreditScore, higher YearsEmployed generally correlates with a higher predicted probability of approval.

Permutation Importance
Permutation Importance measures the increase in the prediction error of the model after permuting (shuffling) the values of a single feature. This indicates how much the model relies on that feature.

feature

importance

std

remainder__PriorDefault

0.23

0.021

num__CreditScore

0.07

0.007

num__YearsEmployed

0.07

0.007

num__Income

0.05

0.006

num__Debt

0.04

0.003

num__Age

0.04

0.005

remainder__ZipCode

0.03

0.003

remainder__Employed

0.03

0.003

cat__Industry_Energy

0.00

0.001

cat__Industry_Real Estate

0.00

0.001

Key Insight: Permutation importance confirms PriorDefault as the most crucial feature, followed by CreditScore, YearsEmployed, and Income. This reinforces the findings from both Logistic Regression coefficients and Random Forest feature importance.

Conclusion
This project successfully developed and evaluated machine learning models for credit card approval prediction.

The Random Forest model emerged as the top performer with an accuracy of 86% and an AUC of 0.91, slightly outperforming the tuned Logistic Regression model.

PriorDefault consistently proved to be the most influential feature across both models and all analysis techniques. Other important factors include Income, CreditScore, and YearsEmployed.

Visualizations like ROC curves, simplified decision trees provided clear insights into model performance and feature influence.

