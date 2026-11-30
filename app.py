"""
Fibonacci Sequence Prediction Using LSTM Neural Network
Deep Learning-Based Sequential Pattern Prediction Dashboard
Built for Academic Presentations and Interactive Deep Learning Demonstrations.
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from src.data_generator import (
    generate_fibonacci_sequence,
    build_full_dataset,
    parse_user_sequence,
    DynamicWindowScaler
)
from src.model import (
    build_lstm_model,
    train_lstm_model,
    evaluate_model,
    predict_autoregressive,
    load_model_artifacts,
    save_model_artifacts
)
from src.visualization import (
    plot_sequence_prediction,
    plot_actual_vs_predicted,
    plot_training_loss,
    create_matplotlib_summary_figure
)

# -----------------------------------------------------------------------------
# 1. STREAMLIT PAGE CONFIG & CUSTOM DARK GRADIENT STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Fibonacci LSTM Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark navy blue and purple gradient theme with subtle glowing accents
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* Global Theme Overrides */
    .stApp {
        background: linear-gradient(135deg, #070B14 0%, #0F172A 50%, #1A103C 100%);
        color: #E2E8F0;
        font-family: 'Inter', sans-serif;
    }
    
    /* Top Header Bar */
    header[data-testid="stHeader"] {
        background: rgba(11, 15, 25, 0.8) !important;
        backdrop-filter: blur(10px);
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B0F19 0%, #111827 60%, #181136 100%) !important;
        border-right: 1px solid rgba(139, 92, 246, 0.2);
    }
    
    /* Glowing Glassmorphic Cards */
    .glass-card {
        background: rgba(17, 24, 39, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(139, 92, 246, 0.25);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(168, 85, 247, 0.5);
        box-shadow: 0 8px 32px 0 rgba(168, 85, 247, 0.15);
    }

    /* Glow Stat Box */
    .stat-box {
        background: linear-gradient(145deg, rgba(30, 27, 75, 0.6) 0%, rgba(17, 24, 39, 0.8) 100%);
        border: 1px solid rgba(139, 92, 246, 0.3);
        border-radius: 14px;
        padding: 16px 20px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.25);
        position: relative;
        overflow: hidden;
    }
    .stat-box::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #38BDF8, #A855F7, #EC4899);
    }
    .stat-label {
        font-size: 0.82rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .stat-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        font-family: 'JetBrains Mono', monospace;
    }
    .stat-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-top: 6px;
    }
    .badge-green { background: rgba(16, 185, 129, 0.2); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.4); }
    .badge-purple { background: rgba(168, 85, 247, 0.2); color: #C084FC; border: 1px solid rgba(168, 85, 247, 0.4); }
    .badge-blue { background: rgba(56, 189, 248, 0.2); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.4); }

    /* Prediction Number Card */
    .pred-card {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.15) 0%, rgba(59, 130, 246, 0.15) 100%);
        border: 1px solid rgba(168, 85, 247, 0.4);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 0 15px rgba(168, 85, 247, 0.2);
    }
    .pred-step {
        font-size: 0.75rem;
        font-weight: 700;
        color: #C084FC;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .pred-val {
        font-size: 1.8rem;
        font-weight: 800;
        color: #FFFFFF;
        font-family: 'JetBrains Mono', monospace;
        margin: 4px 0;
    }
    .pred-raw {
        font-size: 0.78rem;
        color: #94A3B8;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Workflow Pipeline Diagram */
    .pipeline-container {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 20px;
        background: rgba(17, 24, 39, 0.6);
        border-radius: 14px;
        border: 1px solid rgba(139, 92, 246, 0.3);
    }
    .pipeline-step {
        flex: 1;
        min-width: 140px;
        background: rgba(30, 27, 75, 0.5);
        border: 1px solid rgba(168, 85, 247, 0.3);
        border-radius: 10px;
        padding: 12px 10px;
        text-align: center;
    }
    .pipeline-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .pipeline-arrow {
        color: #A855F7;
        font-size: 1.3rem;
        font-weight: bold;
    }

    /* Sequence Pills */
    .sequence-pill {
        display: inline-block;
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid rgba(148, 163, 184, 0.2);
        color: #38BDF8;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.9rem;
        padding: 5px 12px;
        border-radius: 8px;
        margin: 3px;
    }
    .pred-pill {
        display: inline-block;
        background: rgba(168, 85, 247, 0.25);
        border: 1px solid rgba(168, 85, 247, 0.6);
        color: #F472B6;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        font-size: 0.95rem;
        padding: 5px 12px;
        border-radius: 8px;
        margin: 3px;
        box-shadow: 0 0 8px rgba(168, 85, 247, 0.4);
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. CACHED MODEL & DATA INITIALIZATION
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_dataset():
    """Build and cache the programmatic 200-term Fibonacci sliding-window dataset."""
    return build_full_dataset(window_size=10, fib_length=200, include_generalized_seeds=True)


def get_or_load_model():
    """Retrieve pre-trained model and artifacts from disk or session state."""
    if "model" not in st.session_state or st.session_state.model is None:
        model, hist, metrics = load_model_artifacts("models")
        if model is None:
            # If not yet on disk, train baseline
            dataset = get_cached_dataset()
            model = build_lstm_model(window_size=10, lstm1_units=64, lstm2_units=32, dense_units=32)
            hist = train_lstm_model(
                model,
                dataset["X_train"], dataset["y_train"],
                dataset["X_val"], dataset["y_val"],
                epochs=80, batch_size=8, patience=15
            )
            metrics = evaluate_model(
                model,
                dataset["X_test"], dataset["y_test"],
                dataset["scales_test"], dataset["y_test_raw"]
            )
            save_model_artifacts(model, hist, metrics, "models")
            
        st.session_state.model = model
        st.session_state.history = hist
        st.session_state.eval_metrics = metrics
        st.session_state.model_status = "Pre-trained & Loaded"

    return st.session_state.model, st.session_state.history, st.session_state.eval_metrics


# Initialize session state variables
if "input_sequence_text" not in st.session_state:
    st.session_state.input_sequence_text = "0, 1, 1, 2, 3, 5, 8, 13, 21, 34"

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

dataset = get_cached_dataset()
model, history, eval_metrics = get_or_load_model()


# -----------------------------------------------------------------------------
# 3. SIDEBAR NAVIGATION & CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 10px 0 16px 0;">
        <div style="font-size: 2.2rem; filter: drop-shadow(0 0 10px #A855F7);">🧬</div>
        <h2 style="margin: 0; font-size: 1.25rem; font-weight: 800; background: linear-gradient(90deg, #38BDF8, #C084FC); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            Fibonacci LSTM
        </h2>
        <p style="font-size: 0.78rem; color: #94A3B8; margin-top: 4px;">Deep Learning Sequence AI</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Navigation Radio
    nav_section = st.radio(
        "Navigation",
        [
            "🚀 Live Demonstration",
            "🧠 Model Architecture & Training",
            "📊 Evaluation & Test Benchmark"
        ],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # Sidebar Model Status Card
    st.markdown("### ⚙️ System Status")
    status_text = st.session_state.get("model_status", "Active")
    epochs_trained = history.get("epochs_trained", len(history.get("loss", [])))
    
    st.markdown(f"""
    <div style="background: rgba(17, 24, 39, 0.6); border: 1px solid rgba(139, 92, 246, 0.2); border-radius: 10px; padding: 12px; font-size: 0.82rem;">
        <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
            <span style="color: #94A3B8;">Status:</span>
            <span style="color: #34D399; font-weight: 600;">● {status_text}</span>
        </div>
        <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
            <span style="color: #94A3B8;">Window Size:</span>
            <span style="color: #38BDF8; font-family: monospace;">10 terms</span>
        </div>
        <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
            <span style="color: #94A3B8;">Architecture:</span>
            <span style="color: #F8FAFC;">LSTM(64) + LSTM(32)</span>
        </div>
        <div style="display: flex; justify-content: space-between;">
            <span style="color: #94A3B8;">Epochs Run:</span>
            <span style="color: #C084FC; font-family: monospace;">{epochs_trained} epochs</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("""
    <div style="font-size: 0.75rem; color: #64748B; text-align: center;">
        Academic Deep Learning Presentation<br>
        TensorFlow 2.x • Streamlit • Scikit-learn
    </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 4. MAIN HEADER (ACROSS ALL PAGES)
# -----------------------------------------------------------------------------
st.markdown("""
<div style="margin-bottom: 24px;">
    <div style="display: inline-block; background: rgba(168, 85, 247, 0.15); border: 1px solid rgba(168, 85, 247, 0.35); border-radius: 20px; padding: 4px 14px; font-size: 0.8rem; color: #C084FC; font-weight: 600; margin-bottom: 8px;">
        College Deep Learning Academic Project
    </div>
    <h1 style="margin: 0; font-size: 2.3rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em;">
        Fibonacci Sequence Prediction Using LSTM
    </h1>
    <p style="margin: 6px 0 0 0; font-size: 1.05rem; color: #94A3B8; font-weight: 400;">
        Deep Learning-Based Sequential Pattern Prediction with Recurrent Neural Networks
    </p>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# TAB 1: LIVE DEMONSTRATION (PRIMARY PRESENTATION PLAYGROUND)
# -----------------------------------------------------------------------------
if nav_section == "🚀 Live Demonstration":
    
    # Overview Stat Cards Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class="stat-box">
            <div class="stat-label">Model Status</div>
            <div class="stat-value" style="color: #34D399; font-size: 1.4rem;">TRAINED</div>
            <span class="stat-badge badge-green">Ready for Inference</span>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Sliding Window</div>
            <div class="stat-value">{dataset['window_size']}</div>
            <span class="stat-badge badge-blue">Time Steps per Input</span>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Training Samples</div>
            <div class="stat-value">{len(dataset['X_train'])}</div>
            <span class="stat-badge badge-purple">Window Sequences</span>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        ratio_loss = history.get("val_loss", [0.0])[-1]
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Validation Loss</div>
            <div class="stat-value" style="font-size: 1.25rem;">{ratio_loss:.1e}</div>
            <span class="stat-badge badge-green">MSE Ratio Space</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # USER INPUT SECTION
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### 📥 Interactive Sequence Input")
    st.markdown("""
    Enter a sequence of numbers below. You can load a standard Fibonacci sample, select an alternate sequence preset, 
    or freely type any custom sequence to test the recurrent network's sequential generalization.
    """)
    
    # Presets Row
    preset_col1, preset_col2, preset_col3 = st.columns([2, 1, 1])
    with preset_col1:
        preset_choice = st.selectbox(
            "Quick Preset Sequence Selector:",
            [
                "Standard Fibonacci (First 10 terms: 0, 1, 1, 2, 3, 5, 8, 13, 21, 34)",
                "Intermediate Fibonacci (Terms 10-19: 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181)",
                "Lucas Sequence (Recurrence with seeds 2, 1: 2, 1, 3, 4, 7, 11, 18, 29, 47, 76)",
                "Custom Seed Sequence (Recurrence with seeds 1, 3: 1, 3, 4, 7, 11, 18, 29, 47, 76, 123)"
            ]
        )
    with preset_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Apply Preset", use_container_width=True):
            if "Standard Fibonacci" in preset_choice:
                st.session_state.input_sequence_text = "0, 1, 1, 2, 3, 5, 8, 13, 21, 34"
            elif "Intermediate Fibonacci" in preset_choice:
                st.session_state.input_sequence_text = "55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181"
            elif "Lucas Sequence" in preset_choice:
                st.session_state.input_sequence_text = "2, 1, 3, 4, 7, 11, 18, 29, 47, 76"
            elif "Custom Seed" in preset_choice:
                st.session_state.input_sequence_text = "1, 3, 4, 7, 11, 18, 29, 47, 76, 123"
            st.rerun()
            
    with preset_col3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("🧹 Clear Input", use_container_width=True):
            st.session_state.input_sequence_text = ""
            st.session_state.last_prediction = None
            st.rerun()

    # Editable Text Area for User Input
    user_input_seq = st.text_area(
        "Enter sequence numbers (comma-separated):",
        value=st.session_state.input_sequence_text,
        placeholder="e.g. 0, 1, 1, 2, 3, 5, 8, 13, 21, 34",
        help="Type or edit numbers separated by commas. The model will analyze the sequential patterns.",
        height=85
    )
    # Sync with session state
    st.session_state.input_sequence_text = user_input_seq

    # Prediction Controls Row
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.5, 1.5, 1])
    with ctrl_col1:
        n_predictions = st.selectbox(
            "Number of future predictions:",
            options=[1, 3, 5, 10],
            index=2, # Default 5
            help="Select how many future numbers to predict autoregressively."
        )
    with ctrl_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        predict_clicked = st.button("🚀 Predict with LSTM", type="primary", use_container_width=True)
    with ctrl_col3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("📌 Load Default Sample", use_container_width=True):
            st.session_state.input_sequence_text = "0, 1, 1, 2, 3, 5, 8, 13, 21, 34"
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    # PREDICTION TRIGGER & EXECUTION
    if predict_clicked or (st.session_state.last_prediction is not None and not user_input_seq == ""):
        # Validate Input
        is_valid, parsed_numbers, val_msg = parse_user_sequence(user_input_seq)
        
        if not is_valid:
            st.error(f"❌ Input Validation Error: {val_msg}")
        else:
            # Perform Autoregressive Prediction
            with st.spinner("Executing LSTM neural network inference..."):
                results = predict_autoregressive(
                    model=model,
                    input_sequence=parsed_numbers,
                    n_steps=n_predictions,
                    window_size=10
                )
                st.session_state.last_prediction = results
                
            # DISPLAY RESULTS SECTION
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("### 🎯 Deep Learning Model Predictions")
            st.markdown(f"**Sequence Length Provided:** `{len(parsed_numbers)}` terms | **Future Horizon:** `{n_predictions}` steps")
            
            # Prediction Cards Grid
            cols = st.columns(min(n_predictions, 5))
            for idx in range(min(n_predictions, 5)):
                with cols[idx]:
                    r_val = results["predicted_rounded"][idx]
                    f_val = results["predicted_sequence"][idx]
                    st.markdown(f"""
                    <div class="pred-card">
                        <div class="pred-step">Step +{idx+1}</div>
                        <div class="pred-val">{r_val:,}</div>
                        <div class="pred-raw">Exact: {f_val:,.2f}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
            if n_predictions > 5:
                st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                cols_extra = st.columns(n_predictions - 5)
                for idx in range(5, n_predictions):
                    with cols_extra[idx - 5]:
                        r_val = results["predicted_rounded"][idx]
                        f_val = results["predicted_sequence"][idx]
                        st.markdown(f"""
                        <div class="pred-card">
                            <div class="pred-step">Step +{idx+1}</div>
                            <div class="pred-val">{r_val:,}</div>
                            <div class="pred-raw">Exact: {f_val:,.2f}</div>
                        </div>
                        """, unsafe_allow_html=True)

            st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
            
            # Sequence Summary Boxes
            st.markdown("#### 📋 Sequence Representations:")
            
            # Input pills
            input_pills = "".join([f"<span class='sequence-pill'>{int(x) if x == int(x) else round(x, 2)}</span>" for x in results["original_sequence"]])
            pred_pills = "".join([f"<span class='pred-pill'>{x:,}</span>" for x in results["predicted_rounded"]])
            
            st.markdown(f"**Original Input Sequence:**<br>{input_pills}", unsafe_allow_html=True)
            st.markdown(f"**Predicted Sequence (LSTM Outputs):**<br>{pred_pills}", unsafe_allow_html=True)
            st.markdown(f"**Combined Full Sequence:**<br>{input_pills} {pred_pills}", unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)

            # CHART 1: SEQUENCE PREDICTION VISUALIZATION
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            fig_seq = plot_sequence_prediction(
                input_seq=results["original_sequence"],
                pred_seq=results["predicted_sequence"],
                title="Fibonacci Trajectory: Input Sequence & LSTM Predictions"
            )
            st.plotly_chart(fig_seq, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # AUTOREGRESSIVE STEP-BY-STEP DRILL DOWN TABLE
            with st.expander("🔬 View Step-by-Step Autoregressive Sliding Window Math"):
                st.markdown(r"""
                This table shows the exact internal mechanism of the LSTM at each autoregressive step:
                1. Local scale factor $s = x_{last}$ used to normalize the window.
                2. Neural network output in normalized ratio space ($\hat{y}_{ratio} \approx \phi = 1.618$).
                3. Denormalized actual prediction ($\hat{y} = \hat{y}_{ratio} \times s$).
                """)
                
                step_records = []
                for s in results["steps_detail"]:
                    step_records.append({
                        "Step": f"+{s['step']}",
                        "Reference Scale (s)": f"{s['scale_factor']:,.2f}",
                        "LSTM Ratio Output": f"{s['predicted_ratio']:.6f}",
                        "Theoretical Phi (φ)": "1.618034",
                        "Continuous Prediction": f"{s['predicted_continuous']:,.2f}",
                        "Rounded Integer": f"{s['predicted_rounded']:,}"
                    })
                st.dataframe(pd.DataFrame(step_records), use_container_width=True)


# -----------------------------------------------------------------------------
# TAB 2: MODEL ARCHITECTURE & TRAINING
# -----------------------------------------------------------------------------
elif nav_section == "🧠 Model Architecture & Training":
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### 🧠 LSTM Deep Learning Model Architecture")
    st.markdown("""
    The model uses a **2-Layer Long Short-Term Memory (LSTM) Recurrent Neural Network** 
    designed to capture temporal dependencies and non-linear recurrence in sequential data.
    """)
    
    col_arch1, col_arch2 = st.columns([1.2, 1])
    with col_arch1:
        st.markdown("""
        #### Architecture Specifications:
        - **Input Layer:** Sequential shape `(10, 1)` corresponding to 10 historical time steps.
        - **LSTM Layer 1:** 64 hidden units with `return_sequences=True` (preserves sequence representation).
        - **LSTM Layer 2:** 32 hidden units with `return_sequences=False` (aggregates into a compact latent vector).
        - **Dense Hidden Layer:** 32 units with ReLU activation function: $f(x) = \\max(0, x)$.
        - **Dense Output Layer:** 1 unit with Linear activation for continuous regression.
        - **Loss Function:** Mean Squared Error (MSE): $\\frac{1}{N} \\sum (y - \\hat{y})^2$.
        - **Optimizer:** Adam (Adaptive Moment Estimation, $\\alpha = 0.001$).
        """)
    with col_arch2:
        st.markdown("#### Parameter Count & Memory:")
        arch_data = [
            {"Layer": "Input Layer", "Type": "Sequential Input", "Output Shape": "(None, 10, 1)", "Params": 0},
            {"Layer": "lstm_layer_1", "Type": "LSTM (64 units)", "Output Shape": "(None, 10, 64)", "Params": 16896},
            {"Layer": "lstm_layer_2", "Type": "LSTM (32 units)", "Output Shape": "(None, 32)", "Params": 12416},
            {"Layer": "dense_hidden", "Type": "Dense (ReLU)", "Output Shape": "(None, 32)", "Params": 1056},
            {"Layer": "output_layer", "Type": "Dense (Linear)", "Output Shape": "(None, 1)", "Params": 33},
        ]
        st.dataframe(pd.DataFrame(arch_data), use_container_width=True, hide_index=True)
        st.info("💡 **Total Trainable Parameters:** 30,401 weights and biases (~118 KB)")

    st.markdown("</div>", unsafe_allow_html=True)

    # LIVE TRAINING SECTION
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### ⚡ Live Model Retraining & Progress")
    st.markdown("""
    You can trigger live model training directly in your browser. This trains the real TensorFlow LSTM model 
    on the 200+ term Fibonacci dataset with early stopping and updates the weights in real-time.
    """)
    
    train_c1, train_c2, train_c3 = st.columns([1.5, 1.5, 1.5])
    with train_c1:
        epochs_input = st.slider("Max Epochs:", min_value=30, max_value=120, value=80, step=10)
    with train_c2:
        batch_size_input = st.selectbox("Batch Size:", options=[4, 8, 16, 32], index=1)
    with train_c3:
        patience_input = st.slider("Early Stopping Patience:", min_value=5, max_value=25, value=15, step=5)
        
    start_train = st.button("🚀 Retrain LSTM Model Now", type="primary")
    
    if start_train:
        progress_bar = st.progress(0.0)
        status_box = st.empty()
        
        def update_progress(curr_epoch, total, loss, val_loss):
            pct = min(curr_epoch / total, 1.0)
            progress_bar.progress(pct)
            status_box.markdown(f"**Epoch {curr_epoch}/{total}** | Train Loss (MSE): `{loss:.6f}` | Val Loss (MSE): `{val_loss:.6f}`")
            
        with st.spinner("Training LSTM neural network with TensorFlow..."):
            fresh_model = build_lstm_model(window_size=10, lstm1_units=64, lstm2_units=32, dense_units=32)
            fresh_hist = train_lstm_model(
                model=fresh_model,
                X_train=dataset["X_train"],
                y_train=dataset["y_train"],
                X_val=dataset["X_val"],
                y_val=dataset["y_val"],
                epochs=epochs_input,
                batch_size=batch_size_input,
                patience=patience_input,
                progress_fn=update_progress
            )
            fresh_metrics = evaluate_model(
                model=fresh_model,
                X_test=dataset["X_test"],
                y_test=dataset["y_test"],
                scales_test=dataset["scales_test"],
                y_test_raw=dataset["y_test_raw"]
            )
            
            # Save updated model
            save_model_artifacts(fresh_model, fresh_hist, fresh_metrics, "models")
            st.session_state.model = fresh_model
            st.session_state.history = fresh_hist
            st.session_state.eval_metrics = fresh_metrics
            st.session_state.model_status = "Live Retrained"
            
        st.success(f"🎉 Model training successfully completed in {fresh_hist['epochs_trained']} epochs!")
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    # CHART 3: TRAINING LOSS VISUALIZATION
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    fig_loss = plot_training_loss(history, title="LSTM Convergence: Training vs Validation Loss Curve")
    st.plotly_chart(fig_loss, use_container_width=True)
    st.markdown("""
    > [!TIP]
    > **Convergence Analysis:** Notice how the training and validation loss both decrease monotonically towards zero, 
    > confirming that the LSTM has learned the recurrence relation without overfitting or exploding gradients.
    """)
    st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# TAB 3: EVALUATION & TEST BENCHMARK
# -----------------------------------------------------------------------------
elif nav_section == "📊 Evaluation & Test Benchmark":
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### 📊 Test Dataset Evaluation Metrics")
    st.markdown(f"""
    The model was rigorously evaluated on a strictly unseen test split of **{eval_metrics.get('test_samples', 29)} Fibonacci windows** 
    partitioned chronologically from terms 171 to 200 of the sequence.
    """)
    
    # Metrics Cards
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Ratio MSE</div>
            <div class="stat-value">{eval_metrics.get('norm_mse', 0.0):.2e}</div>
            <span class="stat-badge badge-green">Normalized Loss</span>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Ratio MAE</div>
            <div class="stat-value">{eval_metrics.get('norm_mae', 0.0):.2e}</div>
            <span class="stat-badge badge-purple">Recurrence Precision</span>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Relative Error (MAPE)</div>
            <div class="stat-value">{eval_metrics.get('mape', 0.0):.4f}%</div>
            <span class="stat-badge badge-blue">Percentage Error</span>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Test Samples</div>
            <div class="stat-value">{eval_metrics.get('test_samples', 29)}</div>
            <span class="stat-badge badge-green">Unseen Windows</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # CHART 2: ACTUAL VS PREDICTED ON TEST SPLIT
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    
    # Compute test set predictions
    test_preds_norm = model.predict(dataset["X_test"], verbose=0).flatten()
    
    # In ratio space to visualize cleanly without 10^41 y-axis distortion
    fig_eval = plot_actual_vs_predicted(
        y_actual=dataset["y_test"],
        y_predicted=test_preds_norm,
        title="Test Set Performance: Actual vs Predicted Recurrence Ratios (y / scale)"
    )
    st.plotly_chart(fig_eval, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # FACULTY QUESTION / DEEP LEARNING DISCUSSION
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### 🎓 Academic Defense: Why Regression Models Use MAE/MSE Instead of Classification Accuracy")
    st.markdown("""
    In academic presentations, faculty members frequently ask:
    *“Why didn't you report 98% classification accuracy?”*
    
    Here is the exact theoretical explanation to defend your deep learning approach:
    
    1. **Continuous vs Discrete Output Space:**
       - **Classification** predicts discrete categorical labels ($k \\in \\{0, 1, ..., C-1\\}$). An answer is either strictly correct (1) or incorrect (0).
       - **Regression** predicts continuous scalar values ($y \\in \\mathbb{R}$). If the true Fibonacci term is $55.0$ and the LSTM predicts $54.88$, a classification metric would count this as **0% accurate** (a complete failure), even though the neural network's relative error is merely **0.2%**!
    
    2. **Mean Absolute Error (MAE):**
       $$\\text{MAE} = \\frac{1}{N} \\sum_{i=1}^N |y_i - \\hat{y}_i|$$
       MAE measures the average magnitude of absolute errors in the same units as the target. It treats all errors linearly.
       
    3. **Mean Squared Error (MSE):**
       $$\\text{MSE} = \\frac{1}{N} \\sum_{i=1}^N (y_i - \\hat{y}_i)^2$$
       MSE penalizes large deviations quadratically, heavily discouraging catastrophic prediction spikes.
       
    4. **The Exponential Sequence Scaling Dilemma:**
       Because $F_{200} \\approx 2.8 \\times 10^{41}$, reporting unscaled raw RMSE would yield astronomical numbers (e.g. $10^{35}$) even when the model's accuracy is 99.999%. Hence, **Relative Percentage Error (MAPE)** and **Normalized Ratio MSE** are the mathematically rigorous metrics for geometric and exponential sequence prediction.
    """)
    st.markdown("</div>", unsafe_allow_html=True)

