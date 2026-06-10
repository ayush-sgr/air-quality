import requests
import pandas as pd

def get_karnataka_cities():
    return {
        "Bengaluru": {"lat": 12.9716, "lon": 77.5946},
        "Mysuru": {"lat": 12.2958, "lon": 76.6394},
        "Hubballi": {"lat": 15.3647, "lon": 75.1240},
        "Mangaluru": {"lat": 12.9141, "lon": 74.8560},
        "Belagavi": {"lat": 15.8497, "lon": 74.4977}
    }

def fetch_data(lat, lon, past_days=90):
    # Fetch Weather Data
    weather_url = "https://api.open-meteo.com/v1/forecast"
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "past_days": past_days,
        "forecast_days": 7,
        "timezone": "auto"
    }
    weather_resp = requests.get(weather_url, params=weather_params).json()
    
    # Fetch Air Quality Data
    aq_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    aq_params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "pm2_5,pm10,us_aqi",
        "past_days": past_days,
        "forecast_days": 7,
        "timezone": "auto"
    }
    aq_resp = requests.get(aq_url, params=aq_params).json()
    
    # Process Weather
    df_weather = pd.DataFrame(weather_resp.get("hourly", {}))
    if df_weather.empty:
        raise ValueError("Failed to fetch weather data")
    df_weather["time"] = pd.to_datetime(df_weather["time"])
    
    # Process Air Quality
    df_aq = pd.DataFrame(aq_resp.get("hourly", {}))
    if df_aq.empty:
        raise ValueError("Failed to fetch air quality data")
    df_aq["time"] = pd.to_datetime(df_aq["time"])
    
    # Merge datasets on time
    df = pd.merge(df_weather, df_aq, on="time", how="inner")
    return df
