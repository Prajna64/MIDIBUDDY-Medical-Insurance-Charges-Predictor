# MIDIBUDDY-Medical-Insurance-Charges-Predictor

📌 Project Overview
------
MIDIBUDDY is an end-to-end machine learning application that predicts medical insurance charges (in INR) based on a person’s demographic and lifestyle features.   
The project aims to assist in data-driven insurance pricing by estimating the expected medical cost of an individual before any illness occurs.   

-------
🎯 Problem Statement
---------

Insurance companies need to determine how much premium to charge each individual. However, health risks vary based on factors like age, BMI, and smoking habits.  

This project solves the problem by:    

- Predicting expected medical costs
- Identifying high-risk individuals
- Supporting fair and transparent pricing decisions   
🧠 How It Works    
The model learns from historical data where:    
Input → Age, BMI, Smoker status, etc.   
Output → Actual insurance charges    

Using this, the model predicts charges for new individuals.   

---------
📊 Dataset Features
----------
- age	(Age of the individual)
- sex	(Gender)
- bmi	(Body Mass Index)
- children (Number of dependents)
- smoker	(Smoking status)
- region	(Residential region)
- charges_in_inr	(Medical insurance cost (target))

------------
🔍 Exploratory Data Analysis (EDA)
-------------

Key insights:   

- 🚬 Smoker status is the strongest factor affecting charges
- ⚖️ Higher BMI → Higher medical costs
- 🎂 Age has moderate impact
- 👨‍👩‍👧 Children, sex, region have smaller effects
- 📉 Charges are right-skewed with some high-cost outliers
------------
⚙️ Data Preprocessing
------------
- Removed irrelevant column (policy_no)
- Applied One-Hot Encoding for categorical variables
- Split data into train and test sets (80/20)
------------
🤖 Model Development
-----------
1. Linear Regression (Baseline)   
R² Score: 0.73   
2. Random Forest Regressor (Final Model)   
R² Score: 0.85   
MAE: ~2650   
RMSE: ~4557    
Chosen due to its ability to capture non-linear relationships   
-----------
🔧 Model Tuning
-------
- Used GridSearchCV
Tuned parameters like:   
- n_estimators
- max_depth
- min_samples_split   

Result: Improved model performance and reduced errors.   

---------
📈 Model Insights
-----------
Feature Importance:    

- Smoker status 🚬
- BMI ⚖️
- Age 🎂
----------
🖥️ Streamlit Web Application
------------
An interactive web app built using Streamlit that allows:  

✅ Single Prediction   
- Input user details manually
- Get instant predicted charges   
✅ Batch Prediction
- Upload CSV file
- Predict charges for multiple individuals
- Download results as CSV
- 📊 Visualizations
- 📌 Predicted Charges Distribution
- Shows spread of predicted values
- 📌 Predicted vs Actual Plot
- Evaluates model accuracy visually
-----------
💡 Example Prediction
 --------
Input:   

Age: 35    
BMI: 28.5    
Smoker: Yes   

Output:    

💰 Predicted Charges: ₹8556.34    

----------------
🚀 Tech Stack
--------
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib
- Streamlit
--------------
🎯 Key Learnings
---------
- End-to-end ML pipeline
- Data preprocessing & feature engineering
- Model comparison and tuning
- Real-world deployment using Streamlit
- Translating data into business insights
---------
🌍 Real-World Impact
------
- Helps insurance companies with risk-based pricing
- Provides transparency in premium calculation
- Encourages healthier lifestyle choices
-------
🙌 Conclusion
---------

MIDIBUDDY demonstrates how machine learning can be applied to solve real-world problems by transforming health data into actionable insights.

---------
👩‍💻 Author   

Prajna C  
B.Tech CSE | Aspiring Data Analyst   
