import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Enhanced Settings and Styling
st.set_page_config(
    page_title="Stock Price Prediction Dashboard", 
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="📈"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    /* Main container styling */
    .main > div {
        padding-top: 2rem;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #1f4e79 0%, #2e86ab 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    
    /* Metrics card styling */
    .metric-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #2e86ab;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #f0f2f6;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #2e86ab 0%, #1f4e79 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    /* Success message styling */
    .stSuccess {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 8px;
        padding: 1rem;
    }
    
    /* Section headers */
    .section-header {
        color: #1f4e79;
        font-size: 1.5rem;
        font-weight: 600;
        margin: 2rem 0 1rem 0;
        border-bottom: 2px solid #2e86ab;
        padding-bottom: 0.5rem;
    }
    
    /* Info boxes */
    .info-box {
        background: #e8f4f8;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2e86ab;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Set color palette for plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Load data function (unchanged functionality)
@st.cache_data
def load_data(path):
    data = pd.read_csv(path)
    data['Date'] = pd.to_datetime(data['Date'])
    data = data.sort_values('Date')
    
    # Remove commas and convert to numeric
    numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in numeric_cols:
        data[col] = data[col].astype(str).str.replace(',', '')  # remove commas
        data[col] = pd.to_numeric(data[col], errors='coerce')  # convert to float
    
    data = data.dropna()  # drop rows with invalid numbers
    return data  # <-- must return the DataFrame

# Use "data" variable instead of "df"
data = load_data('data/stock.csv')

# Enhanced Header
st.markdown("""
<div class="main-header">
    <h1>📈 Stock Price Prediction Dashboard</h1>
    <p>Advanced Machine Learning Analytics for Stock Market Forecasting</p>
</div>
""", unsafe_allow_html=True)

# Enhanced Sidebar
with st.sidebar:
    st.markdown("## 🔧 Model Configuration")
    st.markdown("---")
    
    model_option = st.selectbox(
        "🤖 Choose Predictive Model",
        ["Linear Regression", "Random Forest", "XGBoost"],
        help="Select the machine learning model for predictions"
    )
    
    st.markdown("---")
    st.markdown("### 📊 Model Information")
    
    model_info = {
        "Linear Regression": "Best for linear relationships and interpretability",
        "Random Forest": "Excellent for non-linear patterns and feature importance",
        "XGBoost": "High performance gradient boosting algorithm"
    }
    
    st.info(model_info[model_option])

# Load selected model (unchanged functionality)
model_paths = {
    "Linear Regression": "models/linear_regression.pkl",
    "Random Forest": "models/random_forest.pkl",
    "XGBoost": "models/xgboost.pkl"
}
model = joblib.load(model_paths[model_option])

# Features and Target (unchanged functionality)
features = ['Open', 'High', 'Low', 'Volume']
target = 'Close'
X = data[features]
y = data[target]

# Split for test set visualization (unchanged functionality)
split_index = int(len(data)*0.8)
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# Predictions (unchanged functionality)
y_pred = model.predict(X_test)

# Metrics (unchanged functionality)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Enhanced Metrics Display
st.markdown(f'<h2 class="section-header">📊 Model Performance: {model_option}</h2>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <h4 style="color: #1f4e79; margin-bottom: 0.5rem;">Mean Absolute Error</h4>
        <h2 style="color: #2e86ab; margin: 0;">{mae:.2f}</h2>
        <small style="color: #666;">Lower is better</small>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <h4 style="color: #1f4e79; margin-bottom: 0.5rem;">Root Mean Squared Error</h4>
        <h2 style="color: #2e86ab; margin: 0;">{rmse:.2f}</h2>
        <small style="color: #666;">Lower is better</small>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <h4 style="color: #1f4e79; margin-bottom: 0.5rem;">Mean Squared Error</h4>
        <h2 style="color: #2e86ab; margin: 0;">{mse:.2f}</h2>
        <small style="color: #666;">Lower is better</small>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <h4 style="color: #1f4e79; margin-bottom: 0.5rem;">R² Score</h4>
        <h2 style="color: #2e86ab; margin: 0;">{r2:.3f}</h2>
        <small style="color: #666;">Higher is better (max: 1.0)</small>
    </div>
    """, unsafe_allow_html=True)

# Enhanced Actual vs Predicted Plot
st.markdown('<h2 class="section-header">📈 Price Prediction Visualization</h2>', unsafe_allow_html=True)

fig, ax = plt.subplots(figsize=(16, 8))
ax.plot(y_test.values, label='Actual Prices', linewidth=3, color='#1f4e79', alpha=0.8)
ax.plot(y_pred, label='Predicted Prices', linewidth=3, linestyle='--', color='#e74c3c', alpha=0.9)
ax.fill_between(range(len(y_test)), y_test.values, y_pred, alpha=0.2, color='#3498db')
ax.set_xlabel("Days in Test Set", fontsize=12, fontweight='bold')
ax.set_ylabel("Stock Price ($)", fontsize=12, fontweight='bold')
ax.set_title("Actual vs Predicted Stock Prices", fontsize=16, fontweight='bold', pad=20)
ax.legend(fontsize=12, loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
st.pyplot(fig)

# Enhanced EDA Section
st.markdown('<h2 class="section-header">🔍 Exploratory Data Analysis</h2>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    if st.checkbox("📊 Show Closing Price Distribution", help="Analyze the distribution of closing prices"):
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(data['Close'], kde=True, bins=40, ax=ax, color='#2e86ab', alpha=0.7)
        ax.set_title("Distribution of Closing Prices", fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel("Closing Price ($)", fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        plt.tight_layout()
        st.pyplot(fig)

with col2:
    if st.checkbox("🔥 Show Correlation Heatmap", help="Visualize feature correlations"):
        fig, ax = plt.subplots(figsize=(10, 6))
        mask = np.triu(np.ones_like(data.corr(), dtype=bool))
        sns.heatmap(data.corr(), annot=True, cmap="RdYlBu_r", fmt=".2f", ax=ax, 
                   mask=mask, square=True, cbar_kws={"shrink": .8})
        ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight='bold', pad=15)
        plt.tight_layout()
        st.pyplot(fig)

# Enhanced Prediction Section
st.markdown('<h2 class="section-header">🎯 Future Price Prediction</h2>', unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
    <strong>💡 Tip:</strong> Enter the market parameters below to predict the closing price. 
    Default values are based on the latest available data.
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    open_price = st.number_input(
        "💰 Open Price ($)", 
        value=float(data['Open'].iloc[-1]),
        help="The opening price of the stock"
    )

with col2:
    high_price = st.number_input(
        "📈 High Price ($)", 
        value=float(data['High'].iloc[-1]),
        help="The highest price during the trading day"
    )

with col3:
    low_price = st.number_input(
        "📉 Low Price ($)", 
        value=float(data['Low'].iloc[-1]),
        help="The lowest price during the trading day"
    )

with col4:
    volume = st.number_input(
        "📊 Volume", 
        value=int(data['Volume'].iloc[-1]),
        help="The number of shares traded"
    )

# Center the predict button
col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    if st.button("🔮 Predict Closing Price", use_container_width=True):
        future_pred = model.predict(np.array([[open_price, high_price, low_price, volume]]))
        st.balloons()
        st.success(f"🎉 **Predicted Closing Price: ${future_pred[0]:.2f}**")
        
        # Additional prediction insights
        current_price = data['Close'].iloc[-1]
        price_change = future_pred[0] - current_price
        change_percent = (price_change / current_price) * 100
        
        if price_change > 0:
            st.info(f"📈 **Predicted Change:** +${price_change:.2f} (+{change_percent:.1f}%)")
        else:
            st.warning(f"📉 **Predicted Change:** ${price_change:.2f} ({change_percent:.1f}%)")

# Enhanced Insights Section
st.markdown('<h2 class="section-header">💡 Insights & Recommendations</h2>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="info-box">
        <h4>⚠️ Risk Disclaimer</h4>
        <ul>
            <li>Stock prices are highly volatile and unpredictable</li>
            <li>Predictions are based on historical data patterns</li>
            <li>Past performance doesn't guarantee future results</li>
            <li>Always consult financial advisors before investing</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-box">
        <h4>🚀 Enhancement Opportunities</h4>
        <ul>
            <li><strong>Feature Engineering:</strong> Add moving averages, RSI, MACD</li>
            <li><strong>Advanced Models:</strong> Try LSTM, Prophet, or Transformer models</li>
            <li><strong>Real-time Data:</strong> Integrate live market data feeds</li>
            <li><strong>Ensemble Methods:</strong> Combine multiple model predictions</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>📈 Stock Price Prediction Dashboard | Built with Streamlit & Machine Learning</p>
    <small>Data-driven insights for informed investment decisions</small>
</div>
""", unsafe_allow_html=True)