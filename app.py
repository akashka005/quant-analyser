import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.stats import norm

#CSS
st.markdown(
    """
    <style>

    /* ===== APP BACKGROUND ===== */
    .stApp {
        background:
            radial-gradient(circle at 20% 20%, rgba(120, 119, 255, 0.25), transparent 40%),
            radial-gradient(circle at 80% 30%, rgba(255, 119, 198, 0.25), transparent 40%),
            radial-gradient(circle at 50% 80%, rgba(0, 255, 200, 0.18), transparent 40%),
            linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: white;
    }

    /* ===== GLASS CARD ===== */
    .glass {
        background: rgba(255, 255, 255, 0.12);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-radius: 20px;
        padding: 1.8rem;
        border: 1px solid rgba(255, 255, 255, 0.25);
        box-shadow:
            0 8px 32px rgba(0, 0, 0, 0.35),
            inset 0 0 0.5px rgba(255, 255, 255, 0.4);
        margin-bottom: 2rem;
    }

    /* ===== SIDEBAR GLASS ===== */
    section[data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(25px);
        border-right: 1px solid rgba(255, 255, 255, 0.15);
    }

    /* ===== METRICS ===== */
    div[data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(15px);
        border-radius: 16px;
        padding: 1.2rem;
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 6px 20px rgba(0,0,0,0.25);
    }

    /* ===== BUTTONS ===== */
    button {
        background: linear-gradient(135deg, #7f7cff, #ff7ac8) !important;
        border-radius: 14px !important;
        color: white !important;
        font-weight: 600;
        border: none;
        padding: 0.6rem 1.2rem;
    }

    /* ===== HOVER GLOW ===== */
    .glass:hover {
        box-shadow:
            0 0 30px rgba(127, 124, 255, 0.35),
            0 0 60px rgba(255, 122, 200, 0.25);
        transition: 0.35s ease;
    }

    </style>
    """,
    unsafe_allow_html=True
)

#Streamlit page configuration
st.set_page_config(
    page_title = "Quant Finance Dashboard",
    layout = "wide",
    initial_sidebar_state = "expanded"
)

#GBM Price Simulation
def simulate_gbm(
        S0: float,
        mu: float,
        sigma: float,
        T: float,
        steps: int,
        n_paths: int,
        seed:int | None = None
) -> np.ndarray:
    if seed is not None:
        np.random.seed(seed)

    dt = T / steps
    Z = np.random.normal(0, 1, (steps, n_paths))
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * Z
    log_returns = drift + diffusion
    log_price = np.vstack([np.zeros(n_paths), np.cumsum(log_returns, axis=0)])

    return S0 * np.exp(log_price)

#Black-Scholes

def black_scholes_call(S0, K, T, r, sigma):
    d1 = (np.log(S0 / K) + (r + 0.5 *sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

#streamlit app sidebar controls
st.sidebar.title("⚙️ Model Parameters")

S0 = st.sidebar.number_input("Initial Price S₀)", 50.0, 500.0, 100.0)
sigma = st.sidebar.slider("Volatility (σ)", 0.01, 1.0, 0.2, step = 0.01)
mu = st.sidebar.slider("Expected return (μ)", -0.2, 0.3, 0.05, step = 0.01)
r = st.sidebar.slider("Risk-Free Rate (r)", 0.0, 0.1, 0.03, step = 0.005)

T = st.sidebar.slider("Time Horizon (Years)", 0.25, 5.0, 1.0)
steps = st.sidebar.selectbox("Steps per Year", [126, 252, 504], index=1)
n_paths = st.sidebar.slider("Monte Carlo Paths", 100, 10000, 2000, step = 500)

risk_neutral = st.sidebar.toggle("Risk-neutral Pricing (Options)", value = True)
seed = st.sidebar.number_input("Random Seed", value = 42)

K = st.sidebar.number_input("Strike Price (K)", 50.0, 500.0, 100.0)

#Main Dashboard
st.title("📈 Quant GBM Monte Carlo Dashboard!")
st.caption("Stochastic Price Simulation and Option Pricing Engine")

drift_rate = r if risk_neutral else mu

prices = simulate_gbm(
    S0=S0,
    mu=drift_rate,
    sigma=sigma,
    T=T,
    steps=int(steps * T),
    n_paths=n_paths,
    seed=seed
)

time = np.linspace(0, T, prices.shape[0])

#Confidence bands

p5 = np.percentile(prices, 5, axis = 1)
p50 = np.percentile(prices, 50, axis = 1)
p95 = np.percentile(prices, 95, axis = 1)

#Plot
fig, ax = plt.subplots(figsize = (12, 6))

ax.plot(time, prices[:, :50], alpha = 0.15)
ax.plot(time, p50, label = "Median", linewidth = 2)
ax.fill_between(time, p5, p95, alpha = 0.3, label = "90% Confidence Band")

ax.set_title("GBM Stock Price Simulation")
ax.set_xlabel("Time (Years)")
ax.set_ylabel("Price")
ax.legend()

st.pyplot(fig)

#Option Pricing
payoffs = np.maximum(prices[-1] - K, 0)
mc_call_price = np.exp(-r * T) * payoffs.mean()
bs_call_price = black_scholes_call(S0, K, T, r, sigma)

col1, col2, col3 = st.columns(3)
col1.metric("📊 Monte Carlo Call Price", f"{mc_call_price:.2f}")
col2.metric("📐 Black–Scholes Call", f"{bs_call_price:.2f}")
col3.metric("⚠️ Pricing Error", f"{abs(mc_call_price - bs_call_price):.4f}")

#Data Export
df_prices = pd.DataFrame(prices)
csv = df_prices.to_csv(index = False).encode("utf-8")
st.download_button(
    label = "📥 Download Simulated Prices as CSV",
    data = csv,
    file_name = "gbm_simulated_prices.csv",
    mime = "text/csv"
)

#Footer
st.markdown("---")
st.markdown(
    """
    Built for Quant Finance Enthusiasts
    """
)