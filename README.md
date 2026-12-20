🍔 Food Delivery Time Prediction

📌 Project Overview

This project predicts food delivery time (in minutes) based on factors such as delivery distance, weather conditions, traffic level, food preparation time, and courier experience.

The project uses Machine Learning regression algorithms to estimate delivery time and provides an interactive dashboard built with Streamlit.

Note: This project uses a simulated dataset created for learning and demonstration purposes. It does not contain real company delivery records.

🎯 Project Objectives

- Predict estimated food delivery time.
- Analyze how distance affects delivery time.
- Understand the impact of traffic and weather conditions.
- Explore the relationship between preparation time and delivery time.
- Compare different regression models.

📂 Dataset Information

The dataset contains 1,000 records and 6 columns.

Column- Description

Distance_km- Delivery distance in kilometres

Weather- Weather condition

Traffic_Level- Traffic condition

Preparation_Time_min- Food preparation time

Courier_Experience_yrs- Courier experience

Delivery_Time_min- Target variable

🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

🔍 Exploratory Data Analysis

The following analyses were performed:

- Delivery time distribution
- Distance vs delivery time analysis
- Traffic level comparison
- Weather impact analysis
- Preparation time analysis
- Courier experience analysis
- Correlation heatmap

Key Insights

- Delivery distance has a positive relationship with delivery time.
- Higher preparation time generally increases total delivery time.
- Rainy weather is associated with longer delivery times.
- High traffic conditions generally result in longer deliveries.
- Courier experience has a weak negative relationship with delivery time.

🤖 Machine Learning Models

Three regression algorithms were implemented and compared:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression

Model Evaluation

The models were evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

Best Model

Ridge Regression was selected as the final model based on the evaluation results.

Metric - Ridge Regression

MAE- 2.7214

MSE- 11.7946

RMS- 3.4343

R² Score- 0.92759

The model achieved an R² score of approximately 92.76% on the test dataset.

🌐 Streamlit Web Application

The interactive application includes:

- Project overview and dataset summary
- Exploratory data visualizations
- Model performance comparison
- Actual vs predicted visualization
- Residual analysis
- Interactive delivery time prediction

Users can enter delivery details and get an estimated delivery time.


💡 Conclusion

This project demonstrates how Machine Learning can be used to estimate food delivery time using different delivery-related factors. It combines data analysis, visualization, regression modelling, model evaluation, and Streamlit deployment in one application.

