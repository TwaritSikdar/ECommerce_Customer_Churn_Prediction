# Importing all the important libraries
import pandas as pd
import sklearn, xgboost, joblib, json
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

# Importing the data
data = pd.read_excel('E Commerce Dataset.xlsx', sheet_name='E Comm')
print(data.head())

# Filling the null values in the dataset
columns = data.columns.tolist()
for column in columns:
    if data[column].isnull().sum() > 0:
        data[column].fillna(data[column].median(), inplace=True)

# Splitting the data
X = data.drop(['CustomerID', 'Churn'], axis=1)
Y = data['Churn']

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=47)

# Prepeocessing the data: Encoding and Scaling
columns_to_encode = X.select_dtypes('object').columns.tolist()
columns_to_scale = X.select_dtypes(['int', 'float']).columns.tolist()
columns_to_leave_alone = ['Complain', 'CityTier', 'SatisfactionScore']
columns_to_scale = [column for column in columns_to_scale if column not in columns_to_leave_alone]

# Creating a preprocessor using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers = [
        ('numerical', StandardScaler(), columns_to_scale),
        ('categorical', OneHotEncoder(drop='first', sparse_output=False), columns_to_encode),
        ('passthrough', 'passthrough', columns_to_leave_alone)
    ],
    remainder='drop'
)

# Creating a full pipeline
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', XGBClassifier(random_state=29))
])
# Training the pipeline
pipeline.fit(x_train, y_train)
print('[Info] The model has been trained.')

# Prediction
y_pred = pipeline.predict(x_test)

# Scores
print(f'[Info] Model Accuracy: {round(accuracy_score(y_test, y_pred) * 100, 2)}%')
print('\n')
print('[Info] Classification report')
print(classification_report(y_test, y_pred))

# Saving the model and feature_names
joblib.dump(pipeline, 'EComm_Churn.pkl')

col_list = X.columns.tolist()
with open('Column_list_before_training.json', 'w') as f:
    json.dump(col_list, f)