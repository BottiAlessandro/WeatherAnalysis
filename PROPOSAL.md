Project title:
Weather Analysis

Category: 
Regression, Classification and Forecasting

Problem statement:
Monitoring climate signals and their connection to extreme natural events as well as anticipating future risks is essential for informed decision-making and effective strategies to protect our planet. In recent decades, human activities have intensified climate change, contributing to rising temperatures and potentially increasing the frequency and severity of natural disasters. This project uses public datasets on temperature anomalies, CO2 emissions, historical natural disasters, geographic variables, and weather variables to apply the core data science methods covered in class. Specifically, the project investigates: 

- Regression model: fit a multivariate model that relates annual disaster counts to temperature anomalies and CO₂ emissions, visualized as a fitted plane to support interpretation. In parallel, train a model to predict temperature from weather measurements combined with location and time information, and evaluate performance using MAE, RMSE, and R2.

- Classification model: predict storm-related disaster subtypes using weather and geographic features (e.g., temperature, precipitation, seasonality, event duration, and location). The models are evaluated on countries held out by subregion to assess generalization to unseen geographic contexts.

- Forecasting model: use a time-series approach to estimate annual economic costs (in thousands of dollars) resulting from damages caused by natural disasters. 

Planned approach: 
- Define a research question and scope
- Data loading, cleaning, and feature engineering 
- Exploratory data analysis and visualization 
- Regression modeling and interpretation
- Classification modeling and comparison across algorithms 
- Forecasting modeling and stationary
- Discussion of results, limitations, and conclusions 

Challenges: 
- Ensure consistent joins across sources, aligns units/time periods and handle missing values
- Avoid leakage and ensure reproducibility across runs
- Evaluate models meaningfully and interpret results cautiously

Success criteria: 
The project can be considered successful if it produces clear and reproducible outputs (plots and tables), demonstrates correct application of regression, classification, and forecasting methods, and supports well-justified conclusions that are consistent with the observed data and model evaluation results.