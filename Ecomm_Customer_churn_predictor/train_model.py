# Importing all the important libraries
import pandas as pd
import sklearn, xgboost, joblib, json
from sklearn.model_selection import train_test_split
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
columns_to_scale = [column for column in columns if column not in columns_to_leave_alone]

# Encoding the data
ohe = OneHotEncoder(drop='first', sparse_output=False, dtype='int')
x_train_encoded = pd.DataFrame(ohe.fit_transform(x_train[columns_to_encode]), index=x_train.index, columns=ohe.get_feature_names_out())
x_test_encoded = pd.DataFrame(ohe.transform(x_test[columns_to_encode]), index=x_test.index, columns=ohe.get_feature_names_out())

# Scaling the data
scaler = StandardScaler()
x_train_scaled = pd.DataFrame(scaler.fit_transform(x_train[columns_to_scale]), index=x_train.index, columns=scaler.get_feature_names_out())
x_test_scaled = pd.DataFrame(scaler.transform(x_test[columns_to_scale]), index=x_test.index, columns=scaler.get_feature_names_out())

# Combining the data
x_train_final = pd.concat([x_train_scaled, x_train[columns_to_leave_alone], x_train_encoded], axis=1)
x_test_final = pd.concat([x_test_scaled, x_test[columns_to_leave_alone], x_test_encoded])

# Training the model
model = XGBClassifier()
model.fit(x_train_final, y_train)
print('[Info] The model has been trained.')

# Prediction
y_pred = model.predict(x_test_final)

# Scores
print(f'[Info] Model Accuracy: {round(accuracy_score(y_test, y_pred) * 100, 2)}%')
print('\n')
print('[Info] Classification report')
print(classification_report(y_test, y_pred))

# Saving the model and feature_names
joblib.dump(model, 'EComm_Churn.pkl')

col_list1 = X.columns.tolist()
with open('Column_list_before_training.json', 'w') as f1:
    json.dump(col_list1, f1)

col_list2 = x_test.columns.tolist()
with open('Column_list after_training.json', 'w') as f2:
    json.dump(col_list2, f2)