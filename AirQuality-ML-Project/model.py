import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

def prepare_features(df):
    df = df.copy()
    # Extract time-based features from datetime
    df['hour'] = df['time'].dt.hour
    df['day'] = df['time'].dt.day
    df['month'] = df['time'].dt.month
    df['dayofweek'] = df['time'].dt.dayofweek
    return df

def train_model(df):
    df_feat = prepare_features(df)
    
    # Drop rows where target variable or features are missing
    df_train = df_feat.dropna(subset=['pm2_5', 'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m'])
    
    features = ['temperature_2m', 'relative_humidity_2m', 'wind_speed_10m', 'hour', 'day', 'month', 'dayofweek']
    X = df_train[features]
    y = df_train['pm2_5']
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train a Random Forest model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate the model
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    
    return model, rmse, features
    
def make_predictions(model, df, features):
    df_feat = prepare_features(df)
    # Get rows where weather features are available (for forecasting)
    df_pred = df_feat.dropna(subset=['temperature_2m', 'relative_humidity_2m', 'wind_speed_10m']).copy()
    
    X_pred = df_pred[features]
    predictions = model.predict(X_pred)
    df_pred['predicted_pm2_5'] = predictions
    return df_pred
