"""
Visualization Module for Fibonacci Sequence Prediction.
Generates publication-quality, interactive Plotly charts and Matplotlib figures
styled in dark navy blue and purple gradient themes with glowing accents.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# Theme Color Palette
THEME = {
    "bg": "#0B0F19",
    "card_bg": "#111827",
    "plot_bg": "#0F172A",
    "grid": "#1E293B",
    "text": "#E2E8F0",
    "muted_text": "#94A3B8",
    "primary_purple": "#8B5CF6",
    "glow_purple": "#A855F7",
    "neon_blue": "#38BDF8",
    "cyan": "#06B6D4",
    "emerald": "#10B981",
    "rose": "#F43F5E",
    "amber": "#F59E0B"
}


def plot_sequence_prediction(
    input_seq: List[float],
    pred_seq: List[float],
    title: str = "Fibonacci Sequence: Input vs Autoregressive Prediction"
) -> go.Figure:
    """
    Chart 1: Interactive Plotly chart showing the input sequence,
    predicted future sequence with distinctive glowing markers,
    and a smooth connecting bridge.
    """
    n_input = len(input_seq)
    n_pred = len(pred_seq)
    
    x_input = list(range(1, n_input + 1))
    x_pred = list(range(n_input, n_input + n_pred + 1))
    # Bridge connects the last input point to the predicted sequence
    y_pred_connected = [input_seq[-1]] + list(pred_seq)
    
    fig = go.Figure()
    
    # 1. Historical Input Sequence
    fig.add_trace(go.Scatter(
        x=x_input,
        y=input_seq,
        mode="lines+markers",
        name="Input Sequence",
        line=dict(color=THEME["neon_blue"], width=3),
        marker=dict(size=9, color=THEME["neon_blue"], symbol="circle", line=dict(width=2, color="#FFFFFF")),
        hovertemplate="<b>Term %{x}</b><br>Value: %{y:,.2f}<extra>Input</extra>"
    ))
    
    # 2. Predicted Sequence (Dashed line with glowing rose/purple diamond markers)
    fig.add_trace(go.Scatter(
        x=x_pred,
        y=y_pred_connected,
        mode="lines+markers",
        name="LSTM Predicted",
        line=dict(color=THEME["glow_purple"], width=3, dash="dash"),
        marker=dict(
            size=11,
            color=THEME["glow_purple"],
            symbol="diamond",
            line=dict(width=2, color="#FFFFFF")
        ),
        hovertemplate="<b>Future Term %{x}</b><br>Predicted: %{y:,.2f}<extra>LSTM Prediction</extra>"
    ))
    
    # Visual Layout
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(color=THEME["text"], size=18), x=0.02),
        paper_bgcolor=THEME["card_bg"],
        plot_bgcolor=THEME["plot_bg"],
        font=dict(color=THEME["muted_text"], family="Inter, sans-serif"),
        xaxis=dict(
            title="Sequence Index (n)",
            gridcolor=THEME["grid"],
            zerolinecolor=THEME["grid"],
            tickfont=dict(color=THEME["muted_text"])
        ),
        yaxis=dict(
            title="Fibonacci Number Value",
            gridcolor=THEME["grid"],
            zerolinecolor=THEME["grid"],
            tickfont=dict(color=THEME["muted_text"])
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=THEME["text"], size=12)
        ),
        margin=dict(l=40, r=40, t=60, b=40),
        hovermode="x unified"
    )
    
    return fig


def plot_actual_vs_predicted(
    y_actual: np.ndarray,
    y_predicted: np.ndarray,
    title: str = "Test Set: Actual vs LSTM Predicted Values"
) -> go.Figure:
    """
    Chart 2: Dual subplot showing:
    1. Actual vs Predicted trajectory over test indices
    2. Residual / Absolute Error for each test step
    """
    indices = np.arange(1, len(y_actual) + 1)
    residuals = np.abs(y_actual - y_predicted)
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=("Actual vs Predicted Test Trajectory", "Absolute Error Residuals (|Actual - Predicted|)")
    )
    
    # Top subplot: Actual vs Predicted
    fig.add_trace(
        go.Scatter(
            x=indices,
            y=y_actual,
            mode="lines+markers",
            name="Ground Truth (Actual)",
            line=dict(color=THEME["emerald"], width=2.5),
            marker=dict(size=6, color=THEME["emerald"]),
            hovertemplate="Step %{x}<br>Actual: %{y:,.2f}<extra></extra>"
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=indices,
            y=y_predicted,
            mode="lines+markers",
            name="LSTM Prediction",
            line=dict(color=THEME["glow_purple"], width=2.5, dash="dot"),
            marker=dict(size=6, color=THEME["glow_purple"], symbol="square"),
            hovertemplate="Step %{x}<br>Predicted: %{y:,.2f}<extra></extra>"
        ),
        row=1, col=1
    )
    
    # Bottom subplot: Residuals Bar Chart
    fig.add_trace(
        go.Bar(
            x=indices,
            y=residuals,
            name="Residual Error",
            marker=dict(color=THEME["rose"], opacity=0.85),
            hovertemplate="Step %{x}<br>Abs Error: %{y:,.4f}<extra></extra>"
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(color=THEME["text"], size=18), x=0.02),
        paper_bgcolor=THEME["card_bg"],
        plot_bgcolor=THEME["plot_bg"],
        font=dict(color=THEME["muted_text"], family="Inter, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="right",
            x=1,
            font=dict(color=THEME["text"], size=12)
        ),
        margin=dict(l=40, r=40, t=80, b=40),
        height=500
    )
    
    fig.update_xaxes(gridcolor=THEME["grid"], row=1, col=1)
    fig.update_yaxes(title="Value", gridcolor=THEME["grid"], row=1, col=1)
    fig.update_xaxes(title="Test Sample Index", gridcolor=THEME["grid"], row=2, col=1)
    fig.update_yaxes(title="Absolute Error", gridcolor=THEME["grid"], row=2, col=1)
    
    return fig


def plot_training_loss(
    history: Dict[str, Any],
    title: str = "LSTM Training & Validation Loss (MSE)"
) -> go.Figure:
    """
    Chart 3: Training Loss and Validation Loss over epochs,
    illustrating the learning curve and model convergence.
    """
    train_loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    epochs = list(range(1, len(train_loss) + 1))
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=epochs,
        y=train_loss,
        mode="lines",
        name="Training Loss (MSE)",
        line=dict(color=THEME["cyan"], width=3),
        hovertemplate="Epoch %{x}<br>Train Loss: %{y:.6f}<extra></extra>"
    ))
    
    if val_loss:
        fig.add_trace(go.Scatter(
            x=epochs,
            y=val_loss,
            mode="lines",
            name="Validation Loss (MSE)",
            line=dict(color=THEME["glow_purple"], width=3, dash="dash"),
            hovertemplate="Epoch %{x}<br>Val Loss: %{y:.6f}<extra></extra>"
        ))
        
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(color=THEME["text"], size=18), x=0.02),
        paper_bgcolor=THEME["card_bg"],
        plot_bgcolor=THEME["plot_bg"],
        font=dict(color=THEME["muted_text"], family="Inter, sans-serif"),
        xaxis=dict(
            title="Epoch",
            gridcolor=THEME["grid"],
            zerolinecolor=THEME["grid"],
            tickfont=dict(color=THEME["muted_text"])
        ),
        yaxis=dict(
            title="Loss (Mean Squared Error)",
            gridcolor=THEME["grid"],
            zerolinecolor=THEME["grid"],
            tickfont=dict(color=THEME["muted_text"])
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=THEME["text"], size=12)
        ),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    
    return fig


def create_matplotlib_summary_figure(
    input_seq: List[float],
    pred_seq: List[float],
    history: Dict[str, Any]
) -> plt.Figure:
    """
    Matplotlib alternative figure suitable for exporting high-resolution
    presentation slides and academic report inclusion.
    """
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor='#0B0F19')
    for ax in (ax1, ax2):
        ax.set_facecolor('#111827')
        ax.grid(True, color='#1E293B', linestyle='--', alpha=0.6)
        ax.tick_params(colors='#94A3B8')
        for spine in ax.spines.values():
            spine.set_color('#1E293B')
            
    # Subplot 1: Sequence Prediction
    n_in = len(input_seq)
    n_pr = len(pred_seq)
    x_in = np.arange(1, n_in + 1)
    x_pr = np.arange(n_in, n_in + n_pr + 1)
    y_pr = [input_seq[-1]] + list(pred_seq)
    
    ax1.plot(x_in, input_seq, color='#38BDF8', marker='o', linewidth=2.5, label='Input Sequence')
    ax1.plot(x_pr, y_pr, color='#A855F7', marker='d', linestyle='--', linewidth=2.5, label='LSTM Prediction')
    ax1.set_title('Fibonacci Prediction', color='#E2E8F0', fontsize=13, fontweight='bold', pad=10)
    ax1.set_xlabel('Index', color='#94A3B8')
    ax1.set_ylabel('Value', color='#94A3B8')
    ax1.legend(facecolor='#1E293B', edgecolor='none', labelcolor='#E2E8F0')
    
    # Subplot 2: Loss Curve
    train_loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    epochs = np.arange(1, len(train_loss) + 1)
    
    ax2.plot(epochs, train_loss, color='#06B6D4', linewidth=2, label='Train MSE')
    if val_loss:
        ax2.plot(epochs, val_loss, color='#F43F5E', linestyle='--', linewidth=2, label='Val MSE')
    ax2.set_title('Learning Dynamics (MSE)', color='#E2E8F0', fontsize=13, fontweight='bold', pad=10)
    ax2.set_xlabel('Epoch', color='#94A3B8')
    ax2.set_ylabel('Loss (MSE)', color='#94A3B8')
    ax2.legend(facecolor='#1E293B', edgecolor='none', labelcolor='#E2E8F0')
    
    plt.tight_layout()
    return fig
