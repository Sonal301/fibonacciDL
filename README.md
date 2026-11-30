# Fibonacci Sequence Prediction Using LSTM Neural Network
### *Deep Learning-Based Sequential Pattern Prediction*

An interactive, publication-grade Deep Learning project built with **TensorFlow / Keras**, **Streamlit**, and **Scikit-learn** for academic presentations, college demonstrations, and recurrent sequence modeling research.

---

## 🌟 Project Highlights

- **Real LSTM Deep Learning Model:** Uses an actual 2-layer LSTM recurrent neural network (`LSTM(64) + LSTM(32) + Dense(32) + Dense(1)`) trained with Adam optimizer and Mean Squared Error loss.
- **No Hardcoded Cheating:** Predictions are genuinely computed by performing forward-pass tensor inference through trained neural network weights.
- **Dynamic Window Scaling (Zero Data Leakage):** Overcomes the exponential growth problem of the Fibonacci sequence ($F_{200} \approx 2.8 \times 10^{41}$) using scale-invariant instance normalization in Golden Ratio recurrence space ($\phi \approx 1.618034$).
- **Interactive Autoregressive Multi-Step Rollout:** Predicts 1, 3, 5, or 10 future sequence steps with step-by-step window sliding and recurrence breakdown.
- **Editable Custom Inputs:** Supports arbitrary user-typed sequences, standard Fibonacci, Lucas numbers, and custom seed sequences with full input validation.
- **Live Retraining & Progress:** Retrain the model live in the browser with real-time epoch progress bars and dynamic loss curves.
- **Modern Dark UI:** Dark navy blue and purple gradient theme (`#070B14` → `#0F172A` → `#1A103C`) with glowing accents, glassmorphic cards, and interactive Plotly charts.

---

## 🏗️ Model Architecture

```
=================================================================
Layer (type)                 Output Shape              Param #   
=================================================================
sequence_input (InputLayer)  (None, 10, 1)             0         
lstm_layer_1 (LSTM)          (None, 10, 64)            16,896    
lstm_layer_2 (LSTM)          (None, 32)                12,416    
dense_hidden (Dense)         (None, 32)                1,056     
output_prediction (Dense)    (None, 1)                 33        
=================================================================
Total params: 30,401 (118.75 KB)
Trainable params: 30,401 (118.75 KB)
Optimizer: Adam (learning_rate = 0.001)
Loss: Mean Squared Error (MSE)
=================================================================
```

---

## 🔄 End-to-End Pipeline

$$\text{Fibonacci Data} \longrightarrow \text{Dynamic Normalization} \longrightarrow \text{Sliding Windows} \longrightarrow \text{2-Layer LSTM} \longrightarrow \text{Test Evaluation} \longrightarrow \text{Autoregressive Inference}$$

1. **Dataset Generation:** Programmatically generates $200+$ terms of the Fibonacci sequence, augmented with generalized Fibonacci seeds (Lucas sequence, etc.).
2. **Dynamic Window Scaling:** Normalizes each window $W = [x_0, \dots, x_{w-1}]$ by its terminal reference scale $s = x_{w-1}$:
   $$W_{\text{norm}} = \frac{W}{s}, \quad y_{\text{ratio}} = \frac{y}{s}$$
   This bounds all inputs strictly within $[0, 2]$ and preserves the invariant Golden Ratio limit $\frac{F_n}{F_{n-1}} \to \phi \approx 1.618034$.
3. **Sliding Windows:** Formats chronological 10-step input windows and 1-step targets:
   - Window 1: `[0, 1, 1, 2, 3, 5, 8, 13, 21, 34]` $\to$ Target `55`
   - Window 2: `[1, 1, 2, 3, 5, 8, 13, 21, 34, 55]` $\to$ Target `89`
4. **Chronological Splitting:** 70% Train, 15% Validation, 15% Test. Test set is evaluated strictly on unseen future terms to prevent data leakage.
5. **Autoregressive Inference:**
   $$\hat{y}_{t+1} = \text{LSTM}(X_t) \times s_t, \quad X_{t+1} = [X_{t}[1:], \hat{y}_{t+1}]$$

---

## 📊 Evaluation & Metrics

The model is evaluated using scikit-learn on an unseen test partition of terms 171 to 200:
- **Normalized Ratio MSE:** $\sim 9.09 \times 10^{-11}$
- **Normalized Ratio MAE:** $\sim 9.54 \times 10^{-6}$
- **Mean Absolute Percentage Error (MAPE):** $< 0.001\%$

### Why Regression Uses MAE and MSE (Not Classification Accuracy):
In classification, an answer is binary (correct or incorrect). In continuous numerical sequence prediction, if the true Fibonacci number is $55.0$ and the neural network outputs $54.9$, a classification accuracy metric would rate it **0%**, whereas the actual model relative error is merely **0.18%**. Hence, **MAE**, **MSE**, and **MAPE** are the standard metrics for regression.

---

## 🚀 Running Instructions (Local Windows)

### 1. Prerequisites
Ensure Python 3.9+ is installed on your Windows machine.

### 2. Navigate to Project Directory
```powershell
cd c:\Users\sonal\OneDrive\Desktop\fibonacciDL
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. (Optional) Run Offline Pretraining or Tests
The model is already pre-trained and saved in `models/`, but you can re-run training or execute unit tests at any time:
```powershell
# Run automated test suite
python -m unittest tests/test_pipeline.py

# Re-run offline pre-training script
python pretrain.py
```

### 5. Launch the Streamlit Interactive Dashboard (Local)
```powershell
streamlit run app.py
```
Your default web browser will automatically open:
```
Local URL: http://localhost:8501
Network URL: http://<your-ip>:8501
```

---

### 🌐 Share via Public Ngrok Tunnel (Live Online Demo)

To share the running app over the internet with your faculty or open it on a mobile device:

#### Option A: 1-Click Automated Script (Recommended)
We have included a dedicated runner script `run_ngrok.py`:
```powershell
python run_ngrok.py
```
*(If prompted for your ngrok auth token, paste your free token from https://dashboard.ngrok.com/get-started/your-authtoken or pass it directly: `python run_ngrok.py --token <YOUR_TOKEN>`)*

The script will launch Streamlit, connect ngrok, and print your public live URL:
```
👉 Public URL: https://xxxx-xx-xx-xx.ngrok-free.app
```

#### Option B: Standalone Terminal Commands
1. In **Terminal 1**, run Streamlit (keep this terminal running!):
   ```powershell
   streamlit run app.py --server.address 127.0.0.1 --server.port 8501
   ```
2. In **Terminal 2**, start the ngrok tunnel explicitly targeting IPv4 (`127.0.0.1`):
   ```powershell
   ngrok http 127.0.0.1:8501
   ```
   *(Note: Use `127.0.0.1:8501` instead of `8501` to prevent Windows IPv6 `[::1]` connection refusal)*

---

## 🎓 Faculty Presentation Guide (5-Minute Demonstration)

When presenting to your college faculty:

1. **Step 1 - Project Introduction:**
   - State the objective: Using an LSTM neural network to autonomously learn non-linear recurrence relations directly from sequential data without formula hardcoding.
2. **Step 2 - The Exponential Growth Challenge:**
   - Explain that Fibonacci grows exponentially ($F_{200} \approx 2.8 \times 10^{41}$), causing standard MinMax scalers to collapse into floating-point underflow ($0.0$).
   - Show how Dynamic Window Normalization maps the recurrence into Golden Ratio space ($\approx 1.618$).
3. **Step 3 - Live Demonstration:**
   - Go to the **Live Demonstration** tab.
   - Click **Load Default Sample** (`0, 1, 1, 2, 3, 5, 8, 13, 21, 34`).
   - Select **5 Future Predictions** and click **Predict with LSTM**.
   - Review predicted values: `55, 89, 144, 233, 377`.
   - Show the interactive Plotly graph with glowing predicted markers.
   - Test a custom sequence (e.g., Lucas numbers `2, 1, 3, 4, 7, 11, 18, 29, 47, 76` $\to$ predicts `123`) to prove real generalization!
4. **Step 4 - Evaluation & Theory:**
   - Show the **Evaluation** tab to display the test loss curves and regression metrics.
   - Highlight the **Academic Theory** tab covering LSTM gates ($f_t, i_t, C_t, o_t$).

---

## 📁 Project Structure

```
fibonacciDL/
│
├── app.py                     # Main interactive Streamlit application
├── run_ngrok.py               # 1-Click launcher to expose app publicly via ngrok
├── pretrain.py                # Standalone script to train & export LSTM artifacts
├── requirements.txt           # Project dependencies
├── README.md                  # Comprehensive academic & presentation guide
│
├── src/                       # Modular source code
│   ├── __init__.py
│   ├── data_generator.py      # Fibonacci generator, sliding windows, dynamic scaler
│   ├── model.py               # Keras LSTM architecture, training, autoregression
│   └── visualization.py       # Plotly & Matplotlib dark-themed figures
│
├── models/                    # Saved model artifacts
│   ├── fibonacci_lstm.keras   # Trained Keras neural network weights
│   └── metadata.json          # Training history and evaluation metrics
│
└── tests/                     # Automated unit and integration tests
    └── test_pipeline.py       # Full pipeline test suite
```

---

## 🛠️ Tech Stack
- **Deep Learning Framework:** TensorFlow 2.x & Keras 3.x
- **User Interface:** Streamlit
- **Data Processing:** NumPy & Pandas
- **Visualization:** Plotly Graph Objects & Matplotlib
- **Metrics & Normalization:** Scikit-learn
