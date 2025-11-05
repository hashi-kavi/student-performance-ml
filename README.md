# 🎓 Student Performance Prediction using Machine Learning

## 📘 Overview
This project predicts students’ **Math Scores** based on features such as **gender, race/ethnicity, parental education, lunch type, and test preparation**.  
By applying **Linear Regression** and **Random Forest Regression**, we compare their prediction accuracy and visualize the most important features influencing student performance.

---

## 🧠 Objective
To analyze student-related data and build ML models that predict academic performance using:
- **Regression algorithms**
- **Categorical encoding (OneHotEncoder)**
- **Feature importance analysis**

---

## 🧩 Dataset
The dataset includes the following columns:

| Feature | Description |
|----------|-------------|
| gender | Male or Female |
| race/ethnicity | Group classification |
| parental level of education | Highest education level of parents |
| lunch | Standard or free/reduced |
| test preparation course | Completed or not completed |
| reading score | Student’s reading test score |
| writing score | Student’s writing test score |
| math score | Target variable (what we predict) |

---

## ⚙️ Steps and Code Workflow

### 1️⃣ Import Libraries
```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
```

---

### 2️⃣ Load and Inspect Data
```python
df = pd.read_csv("student_performance.csv")
print(df.head())
print(df.info())
print(df.describe())
```

---

### 3️⃣ Visualize Data Relationships
```python
sns.pairplot(df, x_vars=["reading score", "writing score"], y_vars="math score", height=5, aspect=1)
plt.show()
```
**Explanation:**  
Displays scatter plots to visualize how reading and writing scores relate to math score.

---

### 4️⃣ Encode Categorical Features
```python
categorical_features = ["gender", "race/ethnicity", "parental level of education", "lunch", "test preparation course"]
ct = ColumnTransformer(transformers=[("encoder", OneHotEncoder(), categorical_features)], remainder="passthrough")
X = df.drop("math score", axis=1)
y = df["math score"]
X = ct.fit_transform(X)
```
**Explanation:**  
- Converts categorical columns into numeric (binary) form using **OneHotEncoder**.  
- Keeps numeric columns (reading/writing scores) unchanged using `remainder="passthrough"`.

---

### 5️⃣ Convert Encoded Data to DataFrame
```python
cat_columns = ct.named_transformers_['encoder'].get_feature_names_out(categorical_features)
numeric_columns = [col for col in df.columns if col not in categorical_features + ['math score']]
all_columns = list(cat_columns) + numeric_columns
X_df = pd.DataFrame(X, columns=all_columns)
```
**Explanation:**  
This step rebuilds the transformed array into a readable DataFrame with meaningful column names.

---

### 6️⃣ Split Data
```python
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

---

### 7️⃣ Train Linear Regression Model
```python
lr_model = LinearRegression()
lr_model.fit(x_train, y_train)

y_pred_lr = lr_model.predict(x_test)
mse_lr = mean_squared_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)
print("Linear Regression MSE:", mse_lr)
print("Linear Regression R2:", r2_lr)
```
**Explanation:**  
- **MSE (Mean Squared Error)**: lower is better.  
- **R² (Coefficient of Determination)**: closer to 1 means better fit.

---

### 8️⃣ Train Random Forest Regressor
```python
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(x_train, y_train)

y_pred_rf = rf_model.predict(x_test)
mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)
print("Random Forest MSE:", mse_rf)
print("Random Forest R2:", r2_rf)
```
**Explanation:**  
- Builds an ensemble of decision trees to reduce overfitting and improve prediction accuracy.

---

### 9️⃣ Compare Model Results
| Model | MSE | R² Score |
|--------|------|-----------|
| Linear Regression | ~29.09 | 0.88 |
| Random Forest | ~35.02 | 0.85 |

**Observation:**  
Linear Regression performs slightly better in this dataset.

---

### 🔟 Feature Importance (Random Forest)
```python
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
feature_names = ct.get_feature_names_out()

print("Top 10 Important Features:")
for i in range(10):
    print(f"{feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
```
**Explanation:**  
Shows which features contribute most to predicting the math score.

---

### 11️⃣ Visualize Feature Importance
```python
plt.figure(figsize=(10,6))
plt.barh(feature_names[indices[:10]], importances[indices[:10]])
plt.gca().invert_yaxis()
plt.xlabel("Feature Importance")
plt.title("Top 10 Important Features in Random Forest")
plt.show()
```
**Explanation:**  
Creates a horizontal bar chart to visualize which input variables matter most.

---

## 📊 Insights
- Reading and writing scores have the strongest relationship with math performance.  
- Categorical variables like **parental education** and **test preparation** also have measurable impact.  
- Linear regression achieved better overall predictive accuracy in this dataset.

---

## 🧾 Requirements
Install dependencies with:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## 🚀 Future Improvements
- Try **Gradient Boosting** or **XGBoost** for better accuracy.
- Use **cross-validation** for more reliable performance.
- Deploy as a **Flask or Streamlit web app** for live prediction.

---

## 💡 Author
**Kavindya Ranaweera**  
📚 Computer Engineering Student  
🌐 Passionate about AI/ML and data-driven applications
