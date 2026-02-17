import streamlit as st
import pandas as pd
import datetime
from src.data_loader import fetch_stock_data, check_stationarity, make_stationary
from src.visualization import plot_time_series, plot_acf_pacf_interactive, plot_residuals
# Using train_model from models.py, but need to adapt import to match file structure if needed. 
# Assuming src is a package.
from src.models import train_model, predict_future
from src.evaluation import get_model_metrics

# Page Config
st.set_page_config(page_title="Stock Price Modeling (AR/MA)", layout="wide", page_icon="📈")

# Custom CSS for "Professional" Look
st.markdown("""
<style>
    /* Global Styles */
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }

    /* Metric Cards */
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem !important;
        color: #4CAF50 !important;
    }
    
    /* Buttons */
    .stButton>button {
        color: #ffffff;
        background-color: #4CAF50;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #45a049;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 4px;
        color: #8b949e;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #21262d;
        color: #58a6ff !important;
    }

</style>
""", unsafe_allow_html=True)

st.title("📈 Stock Price Modeling: AR & MA Models")
st.markdown("### 🚀 Professional Time Series Analysis")
st.markdown("Model short-term stock price behavior using **Autoregressive (AR)**, **Moving Average (MA)**, and **ARMA** models. This tool provides a complete workflow from data ingestion to forecasting.")

# --- Sidebar Controls ---
st.sidebar.header("🛠️ Configuration")
st.sidebar.markdown("---")
ticker = st.sidebar.text_input("Stock Ticker", value="AAPL", help="Enter a valid stock ticker symbol (e.g., AAPL, MSFT, GOOG).")
start_date = st.sidebar.date_input("Start Date", value=datetime.date(2023, 1, 1))
end_date = st.sidebar.date_input("End Date", value=datetime.date.today())

st.sidebar.markdown("---")
st.sidebar.info("Adjust the dates to analyze different time periods.")

# --- Data Loading ---
if ticker:
    with st.spinner(f"Fetching data for {ticker}..."):
        # Fetch data
        data_series, is_synthetic = fetch_stock_data(ticker, start_date, end_date)

    if data_series is not None and not data_series.empty:
        if is_synthetic:
             st.sidebar.warning(f"⚠️ Live data unavailable for **{ticker}**. Using synthetic data for demonstration.")
        else:
            st.sidebar.success(f"✅ Data for **{ticker}** loaded successfully!")
        
        # --- Tab Layout ---
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Exploratory Analysis", "⚙️ Model Training", "🔮 Forecasting", "📝 Documentation"])

        # --- Tab 1: EDA ---
        with tab1:
            st.subheader(f"Time Series Analysis: {ticker}")
            
            # Key Metrics Row
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric("Current Price", f"${data_series.iloc[-1]:.2f}")
            with col_m2:
                daily_return = data_series.pct_change().iloc[-1] * 100
                st.metric("Daily Return", f"{daily_return:.2f}%", delta=f"{daily_return:.2f}%")
            with col_m3:
                st.metric("Observations", len(data_series))

            st.plotly_chart(plot_time_series(data_series, title=f"{ticker} Closing Price"), use_container_width=True)

            st.markdown("---")

            # Stationarity Check
            st.markdown("### 📉 Stationarity Test (ADF)")
            st.markdown("Stationarity is a key assumption for AR/MA models. We use the **Augmented Dickey-Fuller (ADF)** test.")
            
            adf_results = check_stationarity(data_series)
            is_stat = adf_results['is_stationary']
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.metric("ADF Statistic", f"{adf_results['Test Statistic']:.4f}")
                st.metric("p-value", f"{adf_results['p-value']:.4f}")
            with col2:
                if is_stat:
                    st.success("✅ **Data is Stationary**")
                    st.markdown("The p-value is less than 0.05, indicating we can reject the null hypothesis of a unit root.")
                else:
                    st.error("❌ **Data is Non-Stationary**")
                    st.markdown("The p-value is greater than 0.05. **Differencing is recommended** to make the data stationary for modeling.")

            # Differencing Option
            use_diff = st.checkbox("Apply 1st Order Differencing (Make Stationary)", value=not is_stat, help="Check this to difference the data once (d=1).")
            
            if use_diff:
                modeling_series = make_stationary(data_series)
                st.info("ℹ️ Using **Differenced Data** for Modeling")
                st.plotly_chart(plot_time_series(modeling_series, title=f"{ticker} (Differenced)"), use_container_width=True)
            else:
                modeling_series = data_series

            st.markdown("---")

            # ACF / PACF
            st.markdown("### 🔍 ACF & PACF Plots")
            st.markdown("Analyze these plots to estimate optimal **p (AR)** and **q (MA)** parameters.")
            lags = st.slider("Select Lags", min_value=10, max_value=100, value=40)
            
            fig_acf, fig_pacf = plot_acf_pacf_interactive(modeling_series, lags=lags)
            col_a, col_b = st.columns(2)
            with col_a:
                st.plotly_chart(fig_acf, use_container_width=True)
            with col_b:
                st.plotly_chart(fig_pacf, use_container_width=True)
            
            with st.expander("💡 How to interpret ACF/PACF?"):
                st.markdown("""
                - **AR(p) Model**: PACF cuts off after lag p, while ACF tails off.
                - **MA(q) Model**: ACF cuts off after lag q, while PACF tails off.
                - **ARMA(p, q)**: Both ACF and PACF tail off.
                """)

        # --- Tab 2: Modeling ---
        with tab2:
            st.subheader("⚙️ Model Configuration & Training")
            
            col_conf, col_desc = st.columns([1, 2])
            
            with col_conf:
                st.markdown("#### Parameters")
                model_type = st.radio("Select Model Type", ["AR (Autoregressive)", "MA (Moving Average)", "ARMA"])
                
                p = 0
                q = 0
                
                if model_type == "AR (Autoregressive)":
                    p = st.number_input("AR Order (p)", min_value=1, max_value=20, value=1, help="Lag order for Autoregressive model.")
                    order = (p, 0, 0)
                elif model_type == "MA (Moving Average)":
                    q = st.number_input("MA Order (q)", min_value=1, max_value=20, value=1, help="Lag order for Moving Average model.")
                    order = (0, 0, q)
                else: # ARMA
                    p = st.number_input("AR Order (p)", min_value=0, max_value=20, value=1)
                    q = st.number_input("MA Order (q)", min_value=0, max_value=20, value=1)
                    order = (p, 0, q)
                
                st.markdown(f"**Selected Order:** `(p={p}, d=0, q={q})`")

                if st.button("🚀 Train Model", use_container_width=True):
                    with st.spinner("Training Model..."):
                        # Cast to float to safely handle any object types
                        modeling_series = modeling_series.astype(float)
                        model_fit = train_model(modeling_series, order)
                    
                    if model_fit:
                        # Store in session state
                        st.session_state['model_fit'] = model_fit
                        st.session_state['modeling_series'] = modeling_series
                        st.session_state['model_type'] = model_type
                        st.session_state['order'] = order
                        st.success("Model Trained Successfully!")
                    else:
                        st.error("Model Training Failed. Try different parameters.")

            with col_desc:
                if 'model_fit' in st.session_state:
                    model_fit = st.session_state['model_fit']
                    modeling_series = st.session_state['modeling_series']
                    
                    # Metrics
                    predictions = model_fit.fittedvalues
                    metrics = get_model_metrics(model_fit, modeling_series, predictions)
                    
                    st.markdown("#### 📊 Model Evaluation")
                    m_col1, m_col2, m_col3 = st.columns(3)
                    m_col1.metric("AIC (Lower is better)", f"{metrics['AIC']:.2f}")
                    m_col2.metric("BIC (Lower is better)", f"{metrics['BIC']:.2f}")
                    rmse_val = metrics.get('RMSE', 'N/A')
                    m_col3.metric("RMSE (Lower is better)", f"{rmse_val:.4f}" if isinstance(rmse_val, float) else rmse_val)
                    
                    st.markdown("#### Fitted vs Actual")
                    df_res = pd.DataFrame({"Actual": modeling_series, "Fitted": predictions})
                    st.plotly_chart(plot_time_series(df_res, title="Actual vs Fitted Values"), use_container_width=True)
                    
                    with st.expander("View Statistical Summary (Details)"):
                        st.text(model_fit.summary())

        # --- Tab 3: Forecasting ---
        with tab3:
            st.subheader("🔮 Future Forecasting")
            
            if 'model_fit' in st.session_state:
                st.markdown("Generate forecasts based on the trained model.")
                
                col_f1, col_f2 = st.columns([1, 3])
                with col_f1:
                    steps = st.number_input("Forecast Steps (Days)", min_value=1, max_value=30, value=5)
                    generate_btn = st.button("Generate Forecast", key="forecast_btn", use_container_width=True)
                
                if generate_btn:
                    forecast_res = predict_future(st.session_state['model_fit'], steps)
                    
                    with col_f2:
                        st.success(f"Forecast generated for next {steps} days.")
                    
                    st.markdown("### Forecast Results")
                    col_table, col_plot = st.columns([1, 2])
                    
                    with col_table:
                        st.dataframe(forecast_res, use_container_width=True)
                    
                    with col_plot:
                        # Plot forecast logic check
                        history_series = st.session_state['modeling_series'].tail(50)
                        
                        # Create a combined dataframe for plotting if possible, or just plot separately
                        # For simplicity, let's just plot the history
                        fig_forecast = plot_time_series(history_series, title=f"Recent History (Last 50 pts)")
                        st.plotly_chart(fig_forecast, use_container_width=True)
                        st.caption("*Note: Forecast plot overlay would require combining series properly.*")

            else:
                st.warning("⚠️ Please train a model in the **Model Training** tab first.")

        # --- Tab 4: Documentation ---
        with tab4:
             st.markdown(r"""
            ## 📚 Project Documentation

            ### 🎯 Problem Statement
            Financial analytics firms require robust tools to analyze short-term stock price movements. Traditional trend lines fail to capture the complex temporal dependencies and autocorrelation present in financial markets.
            
            ### 🏁 Project Objective
            1.  **Develop** Autoregressive (AR) and Moving Average (MA) models.
            2.  **Analyze** structural differences between AR, MA, and ARMA.
            3.  **Optimize** lag parameters (p, q) using ACF/PACF diagnostics.
            4.  **Evaluate** model performance using AIC, BIC, and RMSE.
            
            ### 🧠 Model Theory
            
            #### 1. Autoregressive (AR) Model
            *   **Concept**: Predicts the current value ($Y_t$) based on its own past values ($Y_{t-1}, Y_{t-2}, \dots$).
            *   **Equation**: $Y_t = c + \phi_1 Y_{t-1} + \dots + \phi_p Y_{t-p} + \epsilon_t$
            
            #### 2. Moving Average (MA) Model
            *   **Concept**: Predicts the current value based on past forecast errors (shocks).
            *   **Equation**: $Y_t = \mu + \epsilon_t + \theta_1 \epsilon_{t-1} + \dots + \theta_q \epsilon_{t-q}$
            
            #### 3. ARMA Model
            *   **Concept**: specific combination of AR and MA parts to capture both momentum and shock effects.
            
            ### 🛠️ Methodology
            1.  **Data Ingestion**: Fetch historical data via `yfinance`.
            2.  **Stationarity Check**: Apply Augmented Dickey-Fuller (ADF) test. If $p > 0.05$, apply differencing ($d=1$).
            3.  **Parameter Identification**: Use ACF & PACF plots to identify $p$ and $q$.
            4.  **Model Fitting**: Train the selected model on the processed series.
            5.  **Validation**: Check residuals and information criteria (AIC/BIC).
            """)

    else:
        st.error("No data found. Please check the ticker symbol and try again.")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### 🎓 Elective ML Project")
st.sidebar.caption("Advanced Time Series Modeling Tool")

