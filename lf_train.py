import pickle
import pandas as pd
import numpy as np


from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# =====================
# Load dataset
# =====================
df = pd.read_csv("diabetes.csv")

print(df)




print("\nShape of the dataset :")
print(df.shape)
cols_with_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']


df[cols_with_zero] = df[cols_with_zero].replace(0, np.nan)

df.fillna(df.median(), inplace=True)

print("Missing values after handling missing values:")
print(df.isnull().sum())
#Remove outliers
def remove_outliers(data, columns):
    for col in columns:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        
        data = data[(data[col] >= lower) & (data[col] <= upper)]
    return data

df = remove_outliers(df, df.columns)

print("Shape after outlier removal:", df.shape)
##Scaling
X = df.drop('Outcome', axis=1)
y = df['Outcome']


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

##display(X_scaled.head())
## Feature engineering
def bmi_category(bmi):
    if bmi < 18.5:
        return "Under Weight"
    elif bmi < 25:
        return   "Normal"
    elif bmi < 30:
        return "Over Weight" 
    else:
        return "Obese" 

df['BMI_Category'] = df['BMI'].apply(bmi_category)

print("After applying feature engineering:")
df[['BMI', 'BMI_Category']]

X = df.drop(['Outcome', 'BMI_Category'], axis=1)
print(X.columns)
y = df['Outcome']
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
numeric_features = X.columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features)
    ]
)
## Full PipeLine
pipeline = Pipeline(steps=[
    ('preprocessing', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

cv = 5
cv_scores = cross_val_score(pipeline,X_train,y_train,cv=cv, scoring='accuracy' )

cv_logreg = cv_scores

print(cv_logreg)
print(cv_logreg.mean())
print(cv_logreg.std())

param_grid = {
    'classifier__C': [0.01, 0.1, 1, 10, 100],
    'classifier__penalty': ['l1', 'l2'],
    'classifier__solver': ['liblinear']
}
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)
print("Parameters Tested:\n")
print(param_grid)

print("\nBest Parameters Found:\n")
print(grid_search.best_params_)

print("\nBest Cross-Validation Score: {:.4f}".format(grid_search.best_score_))

best_model = grid_search.best_estimator_


y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("Accuracy: ",accuracy_score(y_test, y_pred))
print("Precision:",precision_score(y_test, y_pred))
print("Recall: ",recall_score(y_test, y_pred))
print("F1 Score: ",f1_score(y_test, y_pred))
print("ROC-AUC Score: ",roc_auc_score(y_test, y_prob))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

## Save Model
with open("Lf_pipeline.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("✅ Linear Regression pipeline saved as Lf_pipeline.pkl")





