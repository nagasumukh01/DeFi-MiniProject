"""
app_xai.py
==========
Explainable AI Streamlit Dashboard for Fraud Detection.

Core Features:
- Feature-based input form with validation
- Real-time fraud prediction with explanations
- Interactive graph visualization
- XAI visualizations (attention, feature importance)
- Human-readable explanations
"""

import streamlit as st
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
from pathlib import Path
import yaml
import torch
from typing import Dict, List, Any

# Add project root to path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.model import ETGT_FRD
from src.xai_engine import XAIEngine
from visualization.graph_visualizer import FraudGraphVisualizer


# Page Config
st.set_page_config(
    page_title="XAI Fraud Detection Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main { background-color: #0E1117; }
    h1, h2, h3 { color: #E8ECEF; }
    
    .fraud-alert {
        background: linear-gradient(135deg, #3d0000 0%, #5c0000 100%);
        border-left: 4px solid #E84855;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 12px 0;
        color: #FFD0D0;
        font-size: 0.95rem;
    }
    
    .safe-box {
        background: linear-gradient(135deg, #003d1e 0%, #005c2e 100%);
        border-left: 4px solid #2DCC70;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 12px 0;
        color: #C0FFD8;
        font-size: 0.95rem;
    }
    
    .explanation-box {
        background: linear-gradient(135deg, #1a2332 0%, #2a3442 100%);
        border-left: 4px solid #3498db;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 12px 0;
        color: #E8ECEF;
        font-size: 0.95rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #1E2330 0%, #2A3040 100%);
        border: 1px solid #3A4050;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.4);
    }
    
    section[data-testid="stSidebar"] { background: #161B26; }
    .stButton > button {
        background: linear-gradient(135deg, #3498db, #2980b9);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.5rem;
        transition: transform 0.2s;
    }
    .stButton > button:hover { transform: scale(1.03); }
</style>
""", unsafe_allow_html=True)


# Load configuration and models
@st.cache_resource
def load_config():
    """Load configuration."""
    config_path = ROOT / "config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    else:
        return {
            "model": {
                "hidden_dim": 256,
                "num_heads": 8,
                "num_layers": 5
            }
        }


@st.cache_resource
def load_model_and_xai(_config):
    """Load model and XAI engine."""
    try:
        device = torch.device("cpu")
        model = ETGT_FRD.from_config(_config)
        
        # Try to load checkpoint
        ckpt_path = ROOT / "outputs" / "checkpoints" / "best_model.pt"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"])
            st.sidebar.success(" Model loaded successfully!")
        else:
            st.sidebar.warning(" No checkpoint found - using random weights")
        
        model.eval()
        xai_engine = XAIEngine(model, device)
        visualizer = FraudGraphVisualizer(style='plotly')
        
        return model, xai_engine, visualizer
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None, None, None


def render_input_form():
    """Render feature-based input form."""
    st.markdown("### Transaction Feature Input")
    
    # Create columns for better layout
    col1, col2, col3 = st.columns(3)
    
    with col1:
        transaction_amount = st.number_input(
            "Transaction Amount ($)",
            min_value=0.0,
            max_value=10000000.0,
            value=1000.0,
            step=100.0,
            help="Amount of cryptocurrency transaction"
        )
        
        time_difference = st.number_input(
            "Time Difference (hours)",
            min_value=0.0,
            max_value=8760.0,  # 1 year
            value=1.0,
            step=0.1,
            help="Time since last transaction"
        )
    
    with col2:
        num_neighbors = st.number_input(
            "Number of Neighbors",
            min_value=0,
            max_value=1000,
            value=5,
            step=1,
            help="Number of connected wallets"
        )
        
        avg_transaction_value = st.number_input(
            "Average Transaction Value ($)",
            min_value=0.0,
            max_value=1000000.0,
            value=500.0,
            step=50.0,
            help="Average value of connected transactions"
        )
    
    with col3:
        degree_centrality = st.slider(
            "Degree Centrality",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.01,
            help="Network centrality measure (0-1)"
        )
        
        betweenness_centrality = st.slider(
            "Betweenness Centrality",
            min_value=0.0,
            max_value=1.0,
            value=0.05,
            step=0.01,
            help="Betweenness centrality measure (0-1)"
        )
    
    # Additional features
    with st.expander("Advanced Features"):
        col1, col2 = st.columns(2)
        
        with col1:
            clustering_coefficient = st.slider(
                "Clustering Coefficient",
                min_value=0.0,
                max_value=1.0,
                value=0.3,
                step=0.01,
                help="Local clustering measure"
            )
            
            pagerank_score = st.slider(
                "PageRank Score",
                min_value=0.0,
                max_value=1.0,
                value=0.1,
                step=0.01,
                help="PageRank importance score"
            )
        
        with col2:
            transaction_frequency = st.number_input(
                "Transaction Frequency",
                min_value=0,
                max_value=1000,
                value=10,
                step=1,
                help="Number of transactions per day"
            )
            
            time_variance = st.number_input(
                "Time Variance",
                min_value=0.0,
                max_value=100.0,
                value=5.0,
                step=0.1,
                help="Variance in transaction timing"
            )
    
    # Create feature dictionary
    features = {
        'transaction_amount': transaction_amount,
        'time_difference': time_difference,
        'num_neighbors': num_neighbors,
        'avg_transaction_value': avg_transaction_value,
        'degree_centrality': degree_centrality,
        'betweenness_centrality': betweenness_centrality,
        'clustering_coefficient': clustering_coefficient,
        'pagerank_score': pagerank_score,
        'transaction_frequency': transaction_frequency,
        'time_variance': time_variance
    }
    
    return features


def create_sample_graph(features: Dict[str, Any]) -> nx.Graph:
    """Create a sample graph based on input features."""
    G = nx.Graph()
    
    # Add center node
    center_id = 0
    G.add_node(center_id, **features)
    
    # Add neighbors based on num_neighbors
    num_neighbors = int(features['num_neighbors'])
    for i in range(1, num_neighbors + 1):
        # Random features for neighbors
        neighbor_features = {
            'transaction_amount': np.random.uniform(100, 5000),
            'degree_centrality': np.random.uniform(0.01, 0.5),
            'fraud_prob': np.random.uniform(0.1, 0.9)
        }
        G.add_node(i, **neighbor_features)
        G.add_edge(center_id, i, weight=np.random.uniform(0.1, 1.0))
    
    return G


def render_prediction_result(prediction_result: Dict[str, Any], features: Dict[str, Any]):
    """Render prediction results with XAI."""
    fraud_prob = prediction_result.get('probability', 0.5)
    prediction = prediction_result.get('prediction', 'unknown')
    explanation = prediction_result.get('explanation', 'No explanation available')
    
    # Main prediction display
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Prediction Result")
        
        if prediction == 'fraud':
            st.markdown(f"""
            <div class="fraud-alert">
                <strong> FRAUD DETECTED</strong><br>
                Probability: {fraud_prob:.1%}<br>
                This transaction shows suspicious patterns requiring immediate investigation.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="safe-box">
                <strong> LEGITIMATE TRANSACTION</strong><br>
                Fraud Probability: {fraud_prob:.1%}<br>
                This transaction appears normal based on current patterns.
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        # Probability gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=fraud_prob * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Fraud Risk Score"},
            delta={'reference': 50},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "#E84855" if fraud_prob > 0.5 else "#2DCC70"},
                'steps': [
                    {'range': [0, 30], 'color': "#1A3020"},
                    {'range': [30, 70], 'color': "#2A2A20"},
                    {'range': [70, 100], 'color': "#3A1020"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 50
                }
            }
        ))
        
        fig.update_layout(height=250, font={'color': "#E8ECEF"})
        st.plotly_chart(fig, use_container_width=True)
    
    # Explanation section
    st.markdown("### Explanation")
    st.markdown(f"""
    <div class="explanation-box">
        {explanation}
    </div>
    """, unsafe_allow_html=True)
    
    # Feature importance
    if 'feature_importance' in prediction_result:
        st.markdown("### Feature Importance")
        
        feature_imp = prediction_result['feature_importance']
        feature_names = list(feature_imp.keys())
        importance_values = list(feature_imp.values())
        
        fig = px.bar(
            x=importance_values,
            y=feature_names,
            orientation='h',
            title="Feature Importance Ranking",
            color=importance_values,
            color_continuous_scale='RdYlBu_r'
        )
        fig.update_layout(
            height=400,
            xaxis_title="Importance Score",
            yaxis_title="Features",
            font_color="#E8ECEF"
        )
        st.plotly_chart(fig, use_container_width=True)


def render_graph_visualization(G: nx.Graph, prediction_result: Dict[str, Any]):
    """Render interactive graph visualization."""
    st.markdown("### Transaction Network Visualization")
    
    # Create layout
    pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
    
    # Node colors based on prediction
    node_colors = []
    node_sizes = []
    
    for node in G.nodes():
        if node == 0:  # Center node
            fraud_prob = prediction_result.get('probability', 0.5)
            if fraud_prob > 0.7:
                node_colors.append('#E84855')  # Red for fraud
            elif fraud_prob > 0.3:
                node_colors.append('#FFA500')  # Orange for suspicious
            else:
                node_colors.append('#2DCC70')  # Green for legitimate
            node_sizes.append(800)
        else:
            # Neighbor nodes - color based on their features
            if 'fraud_prob' in G.nodes[node]:
                neighbor_prob = G.nodes[node]['fraud_prob']
                if neighbor_prob > 0.7:
                    node_colors.append('#E84855')
                elif neighbor_prob > 0.3:
                    node_colors.append('#FFA500')
                else:
                    node_colors.append('#2DCC70')
            else:
                node_colors.append('#8A9BB5')  # Gray for unknown
            node_sizes.append(400)
    
    # Create edge traces
    edge_x = []
    edge_y = []
    
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=1, color='#888'),
        hoverinfo='none',
        mode='lines'
    )
    
    # Create node traces
    node_x = [pos[node][0] for node in G.nodes()]
    node_y = [pos[node][1] for node in G.nodes()]
    
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers',
        hoverinfo='text',
        marker=dict(
            showscale=True,
            colorscale='RdYlGn',
            color=node_colors,
            size=node_sizes,
            colorbar=dict(
                thickness=15,
                len=0.5,
                x=1.02,
                title="Risk Level"
            ),
            line=dict(width=2, color='#333')
        )
    )
    
    # Node hover text
    node_text = []
    for node in G.nodes():
        if node == 0:
            node_text.append(f"Target Transaction<br>Fraud Risk: {prediction_result.get('probability', 0.5):.1%}")
        else:
            features = G.nodes[node]
            node_text.append(f"Node {node}<br>Amount: ${features.get('transaction_amount', 0):.2f}")
    
    node_trace.text = node_text
    
    # Create figure
    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title='Transaction Network Analysis',
            titlefont_size=16,
            showlegend=False,
            hovermode='closest',
            margin=dict(b=20, l=5, r=5, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='#1E2330',
            paper_bgcolor='#1E2330',
            font_color='#E8ECEF'
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Add legend
    st.markdown("""
    **Legend:**
    - Red: High fraud risk (>70%)
    - Orange: Medium risk (30-70%)
    - Green: Low risk (<30%)
    - Gray: Unknown risk
    """)


def make_prediction(features: Dict[str, Any], model, xai_engine) -> Dict[str, Any]:
    """Make prediction with XAI explanation."""
    try:
        # Create dummy graph data (in practice, this would use real graph)
        import torch_geometric.data as gd
        
        num_nodes = int(features['num_neighbors']) + 1
        x = torch.randn(num_nodes, 165)
        
        # Set center node features based on input
        for i, key in enumerate(['transaction_amount', 'degree_centrality', 'betweenness_centrality']):
            if i < x.shape[1]:
                x[0, i] = features[key] / 1000.0  # Normalize
        
        # Create edges
        edges = []
        for i in range(1, num_nodes):
            edges.append([0, i])
            edges.append([i, 0])
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.randn(len(edges), 2)
        y = torch.tensor([0] * num_nodes, dtype=torch.long)
        
        data = gd.Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
        
        # Make prediction
        with torch.no_grad():
            logits, probs = model(data.x, data.edge_index, data.edge_attr)
            fraud_prob = probs[0, 1].item()
            prediction = 'fraud' if fraud_prob > 0.5 else 'legitimate'
        
        # Generate explanation
        explanation_result = xai_engine.explain_node(data, 0, method='attention')
        
        # Create feature importance (simulated)
        feature_importance = {
            'Transaction Amount': 0.25,
            'Time Difference': 0.15,
            'Number of Neighbors': 0.12,
            'Degree Centrality': 0.18,
            'Betweenness Centrality': 0.10,
            'Clustering Coefficient': 0.08,
            'PageRank Score': 0.12
        }
        
        return {
            'prediction': prediction,
            'probability': fraud_prob,
            'explanation': explanation_result.get('explanation', 'No explanation available'),
            'feature_importance': feature_importance,
            'important_nodes': explanation_result.get('important_nodes', [0])
        }
        
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return {
            'prediction': 'error',
            'probability': 0.0,
            'explanation': f"Error: {str(e)}",
            'feature_importance': {},
            'important_nodes': []
        }


def main():
    """Main application."""
    # Header
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1A1A2E,#16213E,#0F3460);
                border-radius:16px;padding:32px 40px;margin-bottom:24px;
                border:1px solid #3A4060;">
        <h1 style="color:#E8ECEF;margin:0;font-size:2.2rem;">
            Explainable AI Fraud Detection Dashboard
        </h1>
        <p style="color:#8A9BB5;margin:8px 0 0;font-size:1rem;">
            Temporal Graph Transformer with Human-Readable Explanations
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load models
    config = load_config()
    model, xai_engine, visualizer = load_model_and_xai(config)
    
    if model is None:
        st.error("Failed to load models. Please check your setup.")
        return
    
    # Input form
    features = render_input_form()
    
    # Prediction button
    if st.button(" Analyze Transaction", type="primary", use_container_width=True):
        with st.spinner("Analyzing transaction..."):
            # Make prediction
            prediction_result = make_prediction(features, model, xai_engine)
            
            # Display results
            render_prediction_result(prediction_result, features)
            
            # Graph visualization
            G = create_sample_graph(features)
            render_graph_visualization(G, prediction_result)
    
    # Information section
    with st.expander("About XAI Methodology"):
        st.markdown("""
        **Explainable AI Approach:**
        
        1. **Node-Level Explanations**: Identify which connected transactions influence the prediction
        2. **Edge-Level Explanations**: Highlight suspicious transaction patterns
        3. **Feature Importance**: Rank which features contribute most to fraud detection
        4. **Attention Mechanisms**: Use transformer attention for interpretable insights
        5. **Path Analysis**: Detect money laundering chains and fraud propagation paths
        
        **Model Architecture:**
        - Temporal Graph Transformer with edge-aware attention
        - Wavelet encoding for multi-scale temporal patterns
        - Attention-based feature fusion
        - Built-in explainability through attention weights
        """)


if __name__ == "__main__":
    main()
