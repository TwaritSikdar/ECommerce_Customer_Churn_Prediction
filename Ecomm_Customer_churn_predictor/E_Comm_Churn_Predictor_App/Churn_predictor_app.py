# Importing the required libraries
import joblib, json
import pandas as pd
from flask import Flask, render_template, request

# Importing our predictor or model
try:
    churn_predictor = joblib.load('EComm_Churn.pkl')
except FileNotFoundError as mnfe:
    churn_predictor = None

# Importing features of the data
try: 
    with open('Column_list_before_training.json' \
    '', 'r') as f:
        features = json.load(f)
    print(features)
except FileNotFoundError as fnfe:
    print(fnfe)

# Initializing the App
predictor_app = Flask(__name__)

# Defining a singel route to the frontend and prediction
@predictor_app.route("/", methods=['GET', 'POST'])
def predict():
    outcome = ''

    # Accepting only 'POST' request on form submisssion
    if request.method == 'POST':

        # If the model file is not found
        if churn_predictor is None:
            return render_template('index.html', outcome=mnfe)
        
        # Extracting the data from form request
        input_data = {}
        for feature in features:
            value = request.form.get(feature)

            if value is None:
                error_msg = f"Missing field required: {feature}. Please complete the form."
                return render_template('index.html', outcome=error_msg)
            
            input_data[feature] = value

        input_df = pd.DataFrame([input_data])
        input_df = input_df[features] # Reordering them according to the list

        # Sorting out numeric types in the data
        for column in features:
            if input_df[column].dtype == 'object':
                continue
            try:
                input_df[column] = pd.to_numeric(input_df[column])
            except ValueError as v:
                pass

        # Prediction
        prediction = churn_predictor.predict(input_df)[0]

        # Creating the Result
        result = "YES, the customer is likely to CHURN." if prediction == 1 else "NO, the customer is NOT likely to churn."

        # Retrning the resultant text in the page
        return render_template('index.html', outcome=result)
    
    # Handling the get request (Initial Page load)
    return render_template('index.html')

# Running the app
if __name__ == "__main__":
    predictor_app.run(debug=True)