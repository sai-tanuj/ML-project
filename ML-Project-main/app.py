import streamlit as st
import pickle
import joblib
import numpy as np
import pandas as pd

# Page config
st.set_page_config(page_title="Cricket Win Predictor", page_icon="🏏", layout="wide")

# Custom CSS for colors and animations
st.markdown("""
<style>
    .main {
        background-color: #90EE90;  /* Light green cricket field */
        color: #1E90FF;  /* Blue text */
    }
    .stMetric > label {
        color: #FFD700 !important;  /* Gold labels */
    }
    .stMetric > div > div > div {
        color: #228B22 !important;  /* Green values */
    }
    .wickets-metric {
        background: linear-gradient(45deg, #FF4500, #DC143C);  /* Red gradient for wickets */
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    .predict-btn {
        background-color: #32CD32 !important;  /* Lime green button */
        color: white !important;
        border-radius: 20px !important;
        box-shadow: 0 4px 8px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)


st.title("🏏 Cricket Win Predictor V2 - Wickets, Runs, Balls Left")
st.markdown("Enter current match situation for required run rate and win probability prediction.")

@st.cache_resource
def load_model():
    model_path = 'cricket_win_predictor_model_v2.pkl'
    try:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        st.success(f"V2 Model loaded! Features: {model_data['feature_names']}")
        return model_data
    except Exception as e:
        st.error(f"Failed to load V2 model: {e}")
        return None

model_data = load_model()
if model_data is None:
    st.stop()

# Session state for live tracking (V2: runs, wickets, balls_left)
if 'runs' not in st.session_state:
    st.session_state.runs = 0
if 'wickets' not in st.session_state:
    st.session_state.wickets = 0
if 'balls_left' not in st.session_state:
    st.session_state.balls_left = 120


# Assume 4 features: balls_played, score, wickets, current_rr
# Dynamically get feature names if available
# Feature names from model_data
feature_names = model_data['feature_names'] if model_data else None

# Inputs in centered boxes
st.markdown("### 🏏 Match Teams")
team_col1, team_col2, _ = st.columns([2,2,1])
batting_team = team_col1.text_input("Batting Team", value="Team A", help="Enter batting team name")
bowling_team = team_col2.text_input("Bowling Team", value="Team B", help="Enter bowling team name")

st.markdown("### 📊 Live Score Tracker")
# Live metrics display
metric_col1, metric_col2, metric_col3 = st.columns(3)
metric_col1.metric("⏳ Balls Left", st.session_state.balls_left)
metric_col2.metric("🏃‍♂️ Current Runs", st.session_state.runs)
st.markdown('<div class="wickets-metric">🔴 Wickets Lost: ' + str(st.session_state.wickets) + '</div>', unsafe_allow_html=True)


# Separate input boxes
input_col1, input_col2, input_col3 = st.columns(3)
st.session_state.balls_left = input_col1.number_input("Input Balls Left", min_value=0, max_value=300, value=st.session_state.balls_left, step=1)
st.session_state.runs = input_col2.number_input("Input Current Runs", min_value=0, max_value=500, value=st.session_state.runs, step=1)
st.session_state.wickets = input_col3.number_input("Input Wickets Lost", min_value=0, max_value=10, value=st.session_state.wickets, step=1)

# Reset button
if st.button("🔄 Reset Score", type="primary"):
    st.session_state.runs = 0
    st.session_state.wickets = 0
    st.session_state.balls_left = 120
    st.rerun()




st.markdown("### 🎯 Match Details")
col5, col6 = st.columns(2)
target = col5.number_input(f"{bowling_team} Target", 100, 500, 200)
total_balls = col6.number_input("Total Balls (Overs x 6)", 120, 300, 240)


_, middle, _ = st.columns([1,2,1])
if middle.button("🏏 Predict Win Probability", type="primary", use_container_width=True, key="predict", help="Click for animated prediction!"):

    # Use live state (V2)
    wickets_live = st.session_state.wickets
    runs_live = st.session_state.runs
    balls_remaining = st.session_state.balls_left
    
    # Required runs
    req_runs = max(1, target - runs_live)
    
    # Required RR
    if balls_remaining > 0:
        rrr = (req_runs / balls_remaining) * 6
    else:
        rrr = 0 if score_live >= target else float('inf')
    
    # Prepare input features: [balls, score, wickets, current_rr, balls_remaining]
    input_features = np.array([[wickets_live, runs_live, balls_remaining]])
    scaled_features = model_data['scaler'].transform(input_features)

    
    # Predict
    try:
        prob = model_data['model'].predict_proba(scaled_features)[0]
        win_prob = prob[1] * 100
        
        st.success("Prediction Updated! 🏏")
        
        # Results columns
        result_col1, result_col2, result_col3 = st.columns(3)
        result_col1.metric("⚡ Required RR", f"{rrr:.2f}")
        result_col2.metric("⭐ Win Prob", f"{win_prob:.1f}%")
        status = "🏆 Likely to Win!" if win_prob > 50 else "⚡ Accelerate!"
        result_col3.metric("Status", status)
        
        # Animated Progress
        st.subheader("🏏 Win Probability")
        _, prog_col, _ = st.columns([1,2,1])
        my_bar = prog_col.progress(win_prob / 100)
        
        # Info
        st.info(f"**Balls remaining:** {balls_remaining} | **Req runs:** {req_runs}")

        
        if feature_names:
            st.caption(f"Used features: {feature_names}")
            
    except Exception as e:
        st.error(f"Prediction error: {e}")


st.caption(f"V2 Live tracking: wickets, runs, balls_left. RRR, Win Prob. Teams: {batting_team} vs {bowling_team}")


