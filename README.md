# Health Insurance Cost Prediction

End-to-end machine learning project predicting medical insurance charges using **Linear Regression** on the US Health Insurance Dataset. Includes comprehensive EDA, outlier treatment via winsorization, and model evaluation.

## Dataset

**Source:** [US Health Insurance Dataset — Kaggle](https://www.kaggle.com/datasets/teertha/ushealthinsurancedataset)

The dataset contains **1,338 records** with the following features:

| Feature | Description |
|---|---|
| `age` | Age of the insured |
| `sex` | Gender (male/female) |
| `bmi` | Body Mass Index |
| `children` | Number of dependents |
| `smoker` | Smoking status |
| `region` | Residential region in the US |
| `charges` | Medical insurance cost (target) |

## Objectives

- Perform exploratory data analysis to understand feature distributions and relationships
- Identify and treat outliers in `bmi` and `charges` using IQR method and winsorization
- Build a Linear Regression model to predict medical insurance charges based on BMI
- Evaluate model performance using R² score and Mean Squared Error

## Key Techniques

| Technique | Purpose |
|---|---|
| Boxplot Analysis | Identify outliers across all numerical features |
| IQR Method | Quantify outlier boundaries for `bmi` and `charges` |
| Winsorization | Cap extreme values instead of removing them (preserving ~10% of data) |
| Linear Regression | Predict `charges` from `bmi` |
| Train/Test Split | Evaluate model generalization |
| R² & MSE Metrics | Quantify prediction accuracy |

## Project Structure

```
health-insurance-cost-prediction/
├── health_insurance_prediction.ipynb   # Main analysis and modeling notebook
├── data_cleaning.ipynb                 # Data cleaning and preprocessing steps
├── insurance.csv                       # Dataset
└── README.md
```

## Key Findings

- No null values were found in the dataset
- `bmi` has a few high outliers (BMI > 47) but they represent real clinical values — preserved
- `charges` has significant right-skewed distribution with ~10% of values as outliers — treated with winsorization
- Linear Regression on BMI alone provides a baseline model; `smoker` status is a much stronger predictor

## How to Run

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn plotly scikit-learn

# Launch notebook
jupyter notebook health_insurance_prediction.ipynb
```

## Technologies

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Plotly](https://img.shields.io/badge/Plotly-Interactive_Viz-purple)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-teal)
