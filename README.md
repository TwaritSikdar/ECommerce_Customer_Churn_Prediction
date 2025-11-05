# 🛍️ E-commerce Customer Churn and Segmentation Analysis
## 1. 🌟 Overview
This project utilizes Machine Learning to address two critical business problems in the E-commerce domain: **Customer Churn Prediction (Supervised Learning)** and **Customer Segmentation (Unsupervised Learning)**. The goal is to identify which customers are at high risk of leaving the company and group customers into meaningful segments for targeted marketing and retention strategies. 
### Problem Solved
The primary goal is to predict customer churn (whether a customer will leave the company or not, represented by the `Churn` target variable). This early prediction allows the business to implement proactive measures to retain at-risk customers.
## 💾 Data and Preprocessing
### Data Source
The dataset used for this analysis was **sourced from Kaggle**, containing a variety of customer demographics, transaction history, and engagement metrics.
### Original Features
The initial dataset included 20 features, covering customer details, device usage, payment modes, order history, and feedback:
* `CustomerID`, `Churn` **(Target)**, `Tenure`, `PreferredLoginDevice`, `CityTier`, `WarehouseToHome`, `PreferredPaymentMode`, `Gender`, `HourSpendOnApp`, `NumberOfDeviceRegistered`, `PreferedOrderCat`, `SatisfactionScore`, `MaritalStatus`, `NumberOfAddress`, `Complain`, `OrderAmountHikeFromlastYear`, `CouponUsed`, `OrderCount`, `DaySinceLastOrder`, `CashbackAmount`.
### ⚙️ Data Preparation and Feature Engineering
1. **Missing Value Imputation:** Missing values in numerical columns (`Tenure`, `WarehouseToHome`, `HourSpendOnApp`, etc.) were imputed prior to modeling.
2. **Scaling:** All numerical features were scaled using **StandardScaler** to ensure equal contribution during model training and clustering.
3. **Encoding:** Categorical features (`PreferredLoginDevice`, `PreferredPaymentMode`, `Gender`, etc.) were converted using **OneHotEncoder** with `drop='first'` to prepare them for both supervised and unsupervised models while avoiding multicollinearity.
4. **Final Input Features:** The final feature matrix (`x_train_final`) used 29 engineered features derived from the original dataset.
## 🎯 Unsupervised Learning: Customer Segmentation
The unsupervised phase was dedicated to understanding the underlying structure of the customer base through **Clustering Analysis**.
### Methodology
* **Hierarchical Clustering:** Used Dendrograms and the `fcluster` method to explore natural groupings in the data.
* **K-Means Clustering:** Used the Elbow Method and **Silhouette Scores** to determine the optimal number of clusters and evaluate the quality of the resulting segments.
### Outcome
This analysis provides a segmentation map of the customer base, which can be cross-referenced with the churn risk predicted by the supervised model to tailor retention campaigns (e.g., targeting a high-risk cluster with specific offers).
## 📈 Supervised Learning: Churn Prediction
This component focuses on building a robust model to predict the binary outcome (Churn: 1 for Churn, 0 for No-Churn).
### Model Selection
A wide array of classification algorithms were evaluated, including:
* **Linear:** Logistic Regression, Linear SVC
* **Tree/Ensemble:** Decision Tree, Random Forest, Ada Boost, Gradient Boosting, **XGBoost**, LightGBM
* **Other:** Support Vector Classifier, K Neighbors Classifier, Gaussian Naive Bayes, Bernoulli Naive Bayes, Voting Classifier
### Final Model
The best-performing model, based on comprehensive evaluation metrics, was the **XGBoost Classifier**.
### 📊 Performance and Evaluation
The model's performance was evaluated using a classification report, which is essential for binary classification problems, focusing on **Precision** and **Recall** for the minority class (Churn=1).
| Metric | No-Churn (0) | Churn (1) | Interpretation |
| :--- | :--- | :--- | :--- |
| **Precision** | 0.99 | 0.94 | When the model predicts Churn (1), it is correct 94% of the time. |
| **Recall** | 0.99 | 0.93 | The model correctly identifies 93% of all actual Churn cases. |
| **F1 Score** | 0.99 | 0.94 | The harmonic mean of Precision and Recall. |
| **Accuracy** | 0.98 |  | The model is 98% of time successful in predicting Churn or No-Churn correctly. |

The high **F1-Score (0.94)** for the Churn class indicates that the XGBoost Classifier is highly effective at identifying customers likely to leave, providing a reliable signal for intervention.
## 💻 Installation and Deployment
### Dependencies
To run this project and its associated API locally, install the required Python libraries stored in the file requirements.txt:
``` Bash
pip install -r requirements.txt
```
### 🗂️ Project Structure
```
├── Customer_Churn_Prediction(E-Commerce)-Raw_Performance.ipynb
├── Customer_Churn_Prediction(E-Commerce)-SMOTE_Sampling.ipynb
├── Customer_Churn_Prediction(E-Commerce)-Clustering_Analysis.ipynb
├── E Commerce Dataset.xlsx
├── Ecomm_Customer_churn_predictor/
│    ├── E_Comm_Churn_Predictor_App
│    │    ├── Resources/
│    │    │    ├── Column_list_before_training.json
│    │    │    └── EComm_Churn.pkl  
│    │    ├── static/
│    │    │    ├── fonts/
│    │    │    │    ├── Inter-VariableFont_opsz,wght.woff2
│    │    │    │    ├── OpenSans-VariableFont_wdth,wgth.woff2
│    │    │    │    ├── Poppins-Black.woff2
│    │    │    │    ├── Poppins-Bold.woff2
│    │    │    │    ├── Poppins-ExtraBold.woff2
│    │    │    │    ├── Poppins-ExtraLight.woff2
│    │    │    │    ├── Poppins-Light.woff2
│    │    │    │    ├── Poppins-Medium.woff2
│    │    │    │    ├── Poppins-Regular.woff2
│    │    │    │    ├── Poppins-SemiBold.woff2
│    │    │    │    └── RobotoMono-VariableFont_wght.woff2
│    │    │    └── style.css
│    │    ├── templates/
│    │    │    └── index.html
│    │    ├── Churn_predictor_app.py
│    │    └── requirements.txt
│    ├── E Commerce Dataset.xlsx
│    ├── requirements.txt
│    ├── train_model.py
│    └── training.py
├── README.md
└── requirements.txt
```
### 🚀 API Deployment
The best-performing XGBoost Classifier is saved and deployed via a RESTful API using Flask.
* API Folder: `Ecomm_Customer_churn_predictor/EComm_Churn_Predictor_App`
* How to Run the API:
``` Bash
cd Ecomm_Customer_churn_predictor/EComm_Churn_Predictor_App
python Churn_predictor_app.py
```
* *This starts a local API server, allowing real-time prediction of churn risk based on new customer data inputs.*