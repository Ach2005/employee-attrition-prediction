# Employee Attrition Prediction and Analytics using Machine Learning and Power BI

A data science course project that finds out why employees leave a company, predicts which employees are at risk of leaving, and presents the results in an interactive Power BI dashboard and a small Streamlit app.

## Problem
Replacing employees is costly, and HR teams usually find out only after someone resigns. This project uses historical HR data to understand attrition and to flag employees who are likely to leave, so HR can act early.

## Dataset
IBM HR Analytics Employee Attrition & Performance dataset (Kaggle, uploaded by pavansubhasht): 1,470 employees, 35 columns, about 16% attrition. It is a simulated dataset released by IBM for practice.

## What was done
1. **Cleaning:** checked missing values and duplicates (none found); dropped 4 columns with no useful information (EmployeeCount, StandardHours, Over18, EmployeeNumber).
2. **Encoding:** Label Encoding for binary columns, One-Hot Encoding for multi-category columns.
3. **Outlier check:** boxplots; outliers were genuine senior or high-earning employees, so they were kept.
4. **EDA:** attrition compared across overtime, income, age, department and job satisfaction.
5. **Modelling:** Logistic Regression, Decision Tree and Random Forest, evaluated with accuracy, precision, recall and F1-score.
6. **Dashboard and app:** Power BI dashboard and a Streamlit predictor.

## Key findings
- Employees working overtime leave far more often (30.5% vs 10.4%).
- Employees who left earned about 30% less on average and were younger.
- Sales has the highest attrition rate (20.6%).
- Low job satisfaction nearly doubles attrition risk.

## Model results
| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression (scaled) | 86.05% | 61.54% | 34.04% | **43.84%** |
| Decision Tree | 83.33% | 45.00% | 19.15% | 26.87% |
| Random Forest | 83.33% | 41.67% | 10.64% | 16.95% |

The data is imbalanced (about 84% stayed, 16% left), so F1-score was used to choose the best model. Logistic Regression performed best.

## Project files
- `attrition_analysis.ipynb`: full analysis and model training
- `app.py`: Streamlit app for predicting the chance of an employee leaving
- `attrition_model.pkl`: saved Logistic Regression model, scaler and column list
- `WA_Fn-UseC_-HR-Employee-Attrition.csv`: original dataset
- `HR_Attrition_Cleaned_for_PowerBI.csv`: cleaned data with model predictions
- `Employee_Attrition_Dashboard.pbix`: Power BI dashboard (open with Power BI Desktop)

## How to run
```
pip install -r requirements.txt
```
1. Open `attrition_analysis.ipynb` and click **Run All**. The last cell saves `attrition_model.pkl`.
2. From the project folder, start the app:
```
python -m streamlit run app.py
```

## Limitations
- The app asks for 12 inputs and fills the other columns with typical dataset values, so its output is an estimate.
- The dataset is simulated, and the model shows association, not cause.
- The class imbalance was not corrected. SMOTE or class weighting could improve recall.

## Tech stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, joblib, Streamlit, Power BI.