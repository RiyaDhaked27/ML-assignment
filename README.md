# 🚀 Machine Learning & Data Science Workspace
---

## 🏎️ Assignment 2: End-to-End Tesla ML Pipeline
An implementation of a multi-stage machine learning system trained on historical vehicle production, pricing, and distribution records spanning 2015 to 2025.

### 🛠️ Pipeline Architecture & Implementation
1. **Data Preprocessing & Cleaning:** Integrated robust schema handling, checked for missing variables, and structured a reliable temporal order index to handle data leakage during splitting.
2. **Exploratory Data Analysis (EDA):** Conducted bivariate statistical linear analysis using continuous features (such as measuring the tight correlation between physical battery capacity and vehicle range matrices) along with calculating a downward-sloping customer volume-to-price density using regression lines.
3. **Feature Engineering:** Calculated explicit operational operational metric tracking parameters (`Delivery_Deficit` variance profiles) and linked data types into an automated `ColumnTransformer` running standard feature scalers paired with categorical single-hot encoders.
4. **Regression Modeling:** Connected the preprocessing matrix features to a high-capacity `RandomForestRegressor` to estimate delivery volumes.
5. **Hyperparameter Tuning:** Conducted optimization sweeps targeting overall estimator depth and counts via cross-validated Grid Search (`GridSearchCV`) to maximize validation $R^2$ performance metrics.
6. **Time Series Forecasting:** Constructed rolling timeline features (including 3-Month Moving Average trend forecasts) over a chronological date series continuum to forecast future operational scaling trajectories.

### 📈 Predictive Models & Code Stack
* **Language/Environment:** Python 3.x, Google Colab
* **Libraries Used:** `scikit-learn`, `pandas`, `numpy`, `scipy.stats`, `seaborn`, `matplotlib`

---

## 📘 Assignment 1: Machine Learning Foundations
A comprehensive workbook solving the core mathematical and programming building blocks required for complex data science applications.

### 🧠 Topics Mastered
* **Python Fundamentals:** Conditional code optimization, standard dictionaries, mapping logic, type checking, and isolated lambda logic.
* **NumPy Matrix Manipulation:** Multi-dimensional axis reshaping, vectorized boolean extraction masks, and dot product calculations.
* **Pandas Data Pipelines:** Positional slicing comparisons (`loc` vs `iloc`), aggregate conditional multi-filtering strings, median mapping replacements for missing attributes, and group-by pipelines.
* **Linear Algebra Applications:** Computing geometric vector lengths, algebraic proofs testing non-commutative operations ($PQ \neq QP$), Eigen-decomposition verifications, and Singular Value Decomposition (SVD) dimensionality reduction.
* **Classical Statistics & Probability:** Extracting multi-quantile ranges, running single-sample parametric t-tests, checking distribution normality via Kolmogorov-Smirnov benchmarks, computing stationary trends (ADF tests), and mapping Population Stability Index (PSI) drift limits to automate pipeline retraining schedules.
