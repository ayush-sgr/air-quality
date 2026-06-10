import streamlit as st
import plotly.express as px
import pandas as pd
from data_fetcher import get_karnataka_cities, fetch_data
from model import train_model, make_predictions
from datetime import datetime
import pytz

# Setup Page Configuration
st.set_page_config(page_title="Karnataka Air Quality Forecaster", layout="wide", page_icon="🌤️")

# Custom CSS for premium UI
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        box-shadow: 0 4px 8px 0 rgba(0,0,0,0.2);
    }
    h1, h2, h3 {
        color: #e0e0e0;
    }
</style>
""", unsafe_allow_html=True)

st.title("🌤️ Karnataka Air Quality & Climate Forecaster")
st.markdown("Analyze historical air quality and predict future **PM2.5** levels using Machine Learning.")

# Sidebar Configuration
st.sidebar.header("Settings")
cities = get_karnataka_cities()
selected_city = st.sidebar.selectbox("Select a City in Karnataka", list(cities.keys()))

st.sidebar.markdown("---")
st.sidebar.info(
    "**How it works:**\n"
    "This app fetches 90 days of past weather and air quality data. "
    "It trains a **Random Forest** model to learn the relationship between weather "
    "(temp, humidity, wind) and PM2.5 levels. "
    "Finally, it uses the 7-day weather forecast to predict future air quality!"
)

# Main Action Button
if st.button(f"🚀 Fetch Data & Train Model for {selected_city}"):
    try:
        # Step 1: Fetch Data
        with st.spinner("🌍 Fetching weather and air quality data from Open-Meteo..."):
            lat = cities[selected_city]["lat"]
            lon = cities[selected_city]["lon"]
            df = fetch_data(lat, lon, past_days=90)
        
        # Step 2: Train Model
        with st.spinner("🤖 Training Random Forest Model..."):
            model, rmse, feature_cols = train_model(df)
            st.success(f"✅ Model trained successfully! Root Mean Squared Error (RMSE): **{rmse:.2f} µg/m³**")
            
        # Step 3: Generate Predictions
        with st.spinner("🔮 Generating 7-Day Forecast..."):
            df_pred = make_predictions(model, df, feature_cols)
            
        st.markdown("---")
            
        # Display Tabs
        tab1, tab2, tab3 = st.tabs(["📊 Historical Analysis", "📈 AI Forecast", "🗄️ Raw Data"])
        
        with tab1:
            st.subheader(f"Historical Air Quality in {selected_city} (Past 90 Days)")
            df_past = df.dropna(subset=['pm2_5'])
            fig_aq = px.line(df_past, x="time", y="pm2_5", title="Historical PM2.5 Levels")
            fig_aq.update_layout(xaxis_title="Date", yaxis_title="PM2.5 (µg/m³)")
            st.plotly_chart(fig_aq, use_container_width=True)
            
            st.subheader("Correlation: Temperature & Humidity vs PM2.5")
            fig_scatter = px.scatter(df_past, x="temperature_2m", y="pm2_5", color="relative_humidity_2m", 
                                     title="Does Temperature affect Air Quality?",
                                     color_continuous_scale=px.colors.sequential.Plasma)
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        with tab2:
            st.subheader(f"🔮 7-Day PM2.5 Forecast for {selected_city}")
            
            # Prepare data for plotting
            past_cut = df_past[['time', 'pm2_5']].copy()
            past_cut['Data Type'] = 'Actual (Historical)'
            
            # Get current time using timezone aware datetime to match the dataframe if possible
            # or just simple comparison if both are timezone naive
            now = pd.Timestamp.utcnow().tz_localize(None) 
            future_cut = df_pred[df_pred['time'].dt.tz_localize(None) > now][['time', 'predicted_pm2_5']].copy()
            future_cut.rename(columns={'predicted_pm2_5': 'pm2_5'}, inplace=True)
            future_cut['Data Type'] = 'Predicted (Forecast)'
            
            # Combine last 7 days of actuals with 7 days of forecast
            combined_df = pd.concat([past_cut.tail(24*7), future_cut])
            
            fig_pred = px.line(combined_df, x="time", y="pm2_5", color="Data Type", 
                               title="Actual vs Predicted PM2.5 (14-day window)",
                               color_discrete_map={"Actual (Historical)": "#00BFFF", "Predicted (Forecast)": "#FF4500"})
            fig_pred.update_traces(line=dict(width=3))
            fig_pred.add_vline(x=now.timestamp() * 1000, line_dash="dash", line_color="white", annotation_text="Today")
            st.plotly_chart(fig_pred, use_container_width=True)
            
            st.info("💡 The orange line represents the Machine Learning model's predictions based on the 7-day weather forecast.")
            
        with tab3:
            st.subheader("Data Preview")
            st.write("Here is the underlying data including our model's predictions for the future:")
            st.dataframe(df_pred[['time', 'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m', 'pm2_5', 'predicted_pm2_5']].tail(168))

    except Exception as e:
        st.error(f"An error occurred: {e}")
