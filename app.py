"""
Streamlit Dashboard for Quantum Event Prediction
Interactive simulation and prediction interface
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import tensorflow as tf
from config import QUANTUM_DOMAINS, PATHS
from generate_data import QuantumDataGenerator
from train_model import QuantumModelTrainer


# Page configuration
st.set_page_config(
    page_title="Quantum Event Predictor",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #6366f1;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        text-align: center;
        color: #64748b;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        color: white;
    }
    .prediction-box {
        background: #f8fafc;
        padding: 2rem;
        border-radius: 0.5rem;
        border: 2px solid #e2e8f0;
    }
    </style>
""", unsafe_allow_html=True)


class QuantumPredictor:
    """Handle model loading and predictions"""

    def __init__(self):
        self.models = {}
        self.scaler = None
        self.feature_names = None
        self.metrics = {}
        self.load_artifacts()

    def load_artifacts(self):
        """Load trained models and preprocessing artifacts"""
        try:
            # Load Random Forest
            rf_path = os.path.join(PATHS['models_dir'], 'quantum_random_forest.pkl')
            if os.path.exists(rf_path):
                self.models['random_forest'] = joblib.load(rf_path)

            # Load Neural Network
            nn_path = os.path.join(PATHS['models_dir'], 'quantum_neural_network.h5')
            if os.path.exists(nn_path):
                self.models['neural_network'] = tf.keras.models.load_model(nn_path)

            # Load scaler
            scaler_path = os.path.join(PATHS['models_dir'], 'scaler.pkl')
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)

            # Load feature names
            features_path = os.path.join(PATHS['models_dir'], 'feature_names.json')
            if os.path.exists(features_path):
                with open(features_path, 'r') as f:
                    self.feature_names = json.load(f)

            # Load metrics
            metrics_path = os.path.join(PATHS['models_dir'], 'metrics.json')
            if os.path.exists(metrics_path):
                with open(metrics_path, 'r') as f:
                    self.metrics = json.load(f)

        except Exception as e:
            st.error(f"Error loading models: {e}")

    def predict(self, features, model_type='random_forest'):
        """Make prediction using specified model"""
        if model_type not in self.models:
            return None, None

        try:
            # Scale features
            if self.scaler:
                features_scaled = self.scaler.transform(features.reshape(1, -1))
            else:
                features_scaled = features.reshape(1, -1)

            # Predict
            model = self.models[model_type]
            if model_type == 'neural_network':
                prediction = model.predict(features_scaled, verbose=0)[0][0]
                confidence = abs(prediction - 0.5) * 2  # Convert to 0-1 confidence
            else:
                prediction = model.predict(features_scaled)[0]
                # Get confidence from estimators
                if hasattr(model, 'estimators_'):
                    predictions = np.array([tree.predict(features_scaled)[0] for tree in model.estimators_])
                    confidence = 1 - (np.std(predictions) / np.mean(predictions) if np.mean(predictions) > 0 else 0)
                else:
                    confidence = 0.85  # Default

            return float(prediction), float(min(max(confidence, 0), 1))

        except Exception as e:
            st.error(f"Prediction error: {e}")
            return None, None


def render_header():
    """Render dashboard header"""
    st.markdown('<div class="main-header">⚛️ Quantum Event Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Quantum Physics Simulation Across 10+ Domains</div>', unsafe_allow_html=True)


def render_sidebar():
    """Render sidebar with domain selection and info"""
    st.sidebar.title("🔬 Quantum Domain")

    # Domain selection
    domain_names = list(QUANTUM_DOMAINS.keys())
    selected_domain = st.sidebar.selectbox(
        "Select Quantum Domain",
        domain_names,
        help="Choose the quantum physics domain for simulation"
    )

    # Domain info
    domain_config = QUANTUM_DOMAINS[selected_domain]
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Domain Information")
    st.sidebar.info(domain_config['description'])

    # Model selection
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🤖 AI Model")
    model_type = st.sidebar.radio(
        "Select Model",
        ['random_forest', 'neural_network'],
        format_func=lambda x: 'Random Forest' if x == 'random_forest' else 'Neural Network'
    )

    # About
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.markdown("""
    This system uses advanced AI to predict quantum events across multiple domains:
    - **Semiconductors**: Tunneling predictions
    - **Medicine**: Drug binding analysis
    - **Cybersecurity**: Quantum encryption
    - **Finance**: Market modeling
    - **Energy**: Solar cell efficiency
    - And 5+ more domains!
    """)

    return selected_domain, domain_config, model_type


def render_parameter_inputs(domain_config):
    """Render input fields for quantum parameters"""
    st.markdown("### 🎛️ Quantum Parameters")

    features = domain_config['features']
    values = {}

    # Create columns for inputs
    cols = st.columns(3)

    for idx, feature in enumerate(features):
        col = cols[idx % 3]

        with col:
            # Determine appropriate range and default based on feature name
            if 'energy' in feature.lower():
                val = st.slider(f"{feature.replace('_', ' ').title()} (eV)",
                               0.1, 5.0, 2.5, 0.1, key=feature)
            elif 'temperature' in feature.lower():
                val = st.slider(f"{feature.replace('_', ' ').title()} (K)",
                               0.01, 300.0, 77.0, 0.01, key=feature)
            elif 'voltage' in feature.lower():
                val = st.slider(f"{feature.replace('_', ' ').title()} (V)",
                               0.1, 10.0, 5.0, 0.1, key=feature)
            elif 'spin' in feature.lower():
                val = st.selectbox(f"{feature.replace('_', ' ').title()}",
                                  [-0.5, 0.5], key=feature)
            elif any(x in feature.lower() for x in ['probability', 'fidelity', 'efficiency', 'coherence']):
                val = st.slider(f"{feature.replace('_', ' ').title()}",
                               0.0, 1.0, 0.5, 0.01, key=feature)
            elif 'time' in feature.lower() or 'rate' in feature.lower():
                val = st.slider(f"{feature.replace('_', ' ').title()} (ns)",
                               1.0, 500.0, 100.0, 1.0, key=feature)
            else:
                val = st.slider(f"{feature.replace('_', ' ').title()}",
                               0.0, 1.0, 0.5, 0.01, key=feature)

            values[feature] = val

    return values


def render_prediction_results(prediction, confidence, target_name):
    """Render prediction results with visualizations"""
    st.markdown("### 🎯 Prediction Results")

    # Metrics row
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Prediction Value", f"{prediction:.4f}")

    with col2:
        st.metric("Confidence Score", f"{confidence:.2%}")

    with col3:
        outcome = "SUCCESS ✅" if prediction > 0.5 else "FAILURE ❌"
        st.metric("Outcome", outcome)

    # Visualization
    col1, col2 = st.columns(2)

    with col1:
        # Gauge chart for prediction
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prediction,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': target_name.replace('_', ' ').title()},
            delta={'reference': 0.5},
            gauge={
                'axis': {'range': [None, 1]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 0.3], 'color': "lightcoral"},
                    {'range': [0.3, 0.7], 'color': "lightyellow"},
                    {'range': [0.7, 1], 'color': "lightgreen"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 0.5
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Confidence meter
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Confidence Level (%)"},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "purple"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 75], 'color': "lightblue"},
                    {'range': [75, 100], 'color': "lightgreen"}
                ]
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)


def render_quantum_visualization(parameter_values, prediction):
    """Render quantum-specific visualizations"""
    st.markdown("### 📊 Quantum Analysis")

    tab1, tab2, tab3 = st.tabs(["Parameter Distribution", "Probability Heatmap", "Quantum Noise"])

    with tab1:
        # Parameter values bar chart
        fig = go.Figure(data=[
            go.Bar(
                x=list(parameter_values.keys()),
                y=list(parameter_values.values()),
                marker_color='rgb(99, 110, 250)'
            )
        ])
        fig.update_layout(
            title="Quantum Parameter Values",
            xaxis_title="Parameters",
            yaxis_title="Value",
            height=400
        )
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        # Probability heatmap
        n_points = 20
        x = np.linspace(0, 1, n_points)
        y = np.linspace(0, 1, n_points)
        X, Y = np.meshgrid(x, y)

        # Simulate quantum probability distribution
        Z = prediction * np.exp(-((X - 0.5)**2 + (Y - 0.5)**2) / 0.2)

        fig = go.Figure(data=go.Heatmap(
            z=Z,
            x=x,
            y=y,
            colorscale='Viridis'
        ))
        fig.update_layout(
            title="Quantum Probability Density",
            xaxis_title="Position X",
            yaxis_title="Position Y",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        # Quantum noise simulation
        time = np.linspace(0, 10, 1000)
        signal = prediction * np.sin(2 * np.pi * time)
        noise = np.random.normal(0, 0.1, len(time))
        noisy_signal = signal + noise

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=time, y=signal, mode='lines', name='Ideal Signal'))
        fig.add_trace(go.Scatter(x=time, y=noisy_signal, mode='lines', name='With Quantum Noise', opacity=0.6))

        fig.update_layout(
            title="Quantum Decoherence Simulation",
            xaxis_title="Time (ns)",
            yaxis_title="Wave Amplitude",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)


def render_model_performance(predictor):
    """Render model performance metrics"""
    if not predictor.metrics:
        return

    st.markdown("### 📈 Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    metrics = predictor.metrics

    with col1:
        if 'test_r2' in metrics:
            st.metric("R² Score", f"{metrics['test_r2']:.4f}")

    with col2:
        if 'test_mae' in metrics:
            st.metric("Mean Absolute Error", f"{metrics['test_mae']:.4f}")

    with col3:
        if 'test_mse' in metrics:
            st.metric("Mean Squared Error", f"{metrics['test_mse']:.4f}")

    with col4:
        accuracy = (1 - metrics.get('test_mae', 0)) * 100
        st.metric("Accuracy", f"{accuracy:.2f}%")


def main():
    """Main Streamlit application"""

    # Initialize predictor
    if 'predictor' not in st.session_state:
        with st.spinner("Loading AI models..."):
            st.session_state.predictor = QuantumPredictor()

    predictor = st.session_state.predictor

    # Check if models are loaded
    if not predictor.models:
        st.warning("⚠️ No trained models found. Please run training first.")
        st.markdown("### 🚀 Quick Start")
        st.code("python generate_data.py\npython train_model.py", language="bash")
        return

    # Render UI
    render_header()

    # Sidebar
    selected_domain, domain_config, model_type = render_sidebar()

    # Main content
    col1, col2 = st.columns([2, 1])

    with col1:
        # Parameter inputs
        parameter_values = render_parameter_inputs(domain_config)

        # Predict button
        if st.button("🔮 Predict Quantum Event", type="primary", use_container_width=True):
            # Prepare features
            features = np.array(list(parameter_values.values()))

            # Make prediction
            with st.spinner("Analyzing quantum parameters..."):
                prediction, confidence = predictor.predict(features, model_type)

            if prediction is not None:
                # Store in session state
                st.session_state.prediction = prediction
                st.session_state.confidence = confidence
                st.session_state.parameter_values = parameter_values

    with col2:
        # Model performance
        render_model_performance(predictor)

    # Show results if available
    if 'prediction' in st.session_state:
        st.markdown("---")
        render_prediction_results(
            st.session_state.prediction,
            st.session_state.confidence,
            domain_config['target']
        )

        st.markdown("---")
        render_quantum_visualization(
            st.session_state.parameter_values,
            st.session_state.prediction
        )

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #64748b;'>
        <p>Built with Streamlit, TensorFlow, and scikit-learn | Quantum Event Prediction System v1.0</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
