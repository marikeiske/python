# Social Media Regression — Python Prototype

Educational analysis using pandas, scikit-learn, Plotly and Flask. `app.py` fits linear regression using shares/retweets to predict likes/reactions, uses an 80/20 train/test split and computes R² for both subsets. It also attempts to render a scatter plot with an OLS trendline.

Install compatible dependencies in an isolated environment, including statsmodels for the Plotly trendline. Replace the machine-specific CSV path and configure Flask template discovery before running. Dataset provenance and model scores have not been verified; no predictive accuracy or causal relationship is claimed.
