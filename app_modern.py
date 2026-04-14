"""
app_modern.py
==============
Modern Streamlit UI for DeFi Fraud Detection with Explainable AI.

Features:
- Feature-based input panel with validation
- Clear prediction display with probability
- Comprehensive XAI visualizations
- Interactive graph visualization
- Professional fintech design
"""

import streamlit as st
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
import requests
import json
from pathlib import Path
import time
from typing import Dict, Any, Optional

# Add project root to path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# Configure page
st.set_page_config(
    page_title="DeFi Fraud Detection | XAI-Powered",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern fintech design
st.markdown("""
<style>
    /* Main theme */
    .main {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        color: #F1F5F9;
    }
    
    /* Header styling */
    .header-container {
        background: linear-gradient(135deg, #1E40AF 0%, #3B82F6 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px rgba(0,0,0,0.3);
        text-align: center;
    }
    
    /* Input panel styling */
    .input-panel {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }
    
    /* Output panel styling */
    .output-panel {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
    }
    
    /* Prediction styling */
    .fraud-alert {
        background: linear-gradient(135deg, #991B1B 0%, #DC2626 100%);
        border-left: 4px solid #EF4444;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        color: #FEE2E2;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.3);
    }
    
    .safe-alert {
        background: linear-gradient(135deg, #064E3B 0%, #059669 100%);
        border-left: 4px solid #10B981;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        color: #D1FAE5;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3);
    }
    
    /* Explanation box */
    .explanation-box {
        background: linear-gradient(135deg, #1E3A8A 0%, #1D4ED8 100%);
        border-left: 4px solid #3B82F6;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        color: #DBEAFE;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
    }
    
    /* Feature importance styling */
    .feature-panel {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
    }
    
    /* Graph visualization styling */
    .graph-panel {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
        min-height: 500px;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.75rem 2rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4);
    }
    
    /* Input field styling */
    .stNumber > div > div > input,
    .stSelectbox > div > div > select {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid #334155;
        border-radius: 8px;
        color: #F1F5F9;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.2rem;
        font-weight: 700;
        color: #60A5FA;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Loading spinner */
    .loading-spinner {
        display: flex;
        justify-content: center;
        align-items: center;
        padding: 2rem;
    }
    
    /* Error styling */
    .error-message {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid #EF4444;
        border-radius: 8px;
        padding: 1rem;
        color: #FCA5A5;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# API Configuration
API_BASE_URL = "http://localhost:8000"

def create_header():
    """Create modern header section."""
    st.markdown("""
    <div class="header-container">
        <h1 style="color: white; margin: 0; font-size: 2.5rem;">
            🔍 DeFi Fraud Detection System
        </h1>
        <p style="color: #DBEAFE; margin: 0.5rem 0 0 0; font-size: 1.1rem;">
            Explainable AI-Powered Transaction Analysis
        </p>
        <p style="color: #93C5FD; margin: 0; font-size: 0.9rem;">
            Advanced Temporal Graph Transformer with Human-Readable Explanations
        </p>
    </div>
    """, unsafe_allow_html=True)


def create_input_panel():
    """Create feature-based input panel."""
    with st.container():
        st.markdown('<div class="input-panel">', unsafe_allow_html=True)
        
        st.markdown('<div class="section-header">📊 Transaction Features</div>', unsafe_allow_html=True)
        
        # Create columns for better layout
        col1, col2 = st.columns(2)
        
        with col1:
            # Transaction Amount
            transaction_amount = st.number_input(
                "💰 Transaction Amount ($)",
                min_value=0.0,
                max_value=10000000.0,
                value=1000.0,
                step=100.0,
                help="Amount of cryptocurrency transaction in USD",
                key="transaction_amount"
            )
            
            # Time Difference
            time_difference = st.number_input(
                "⏱️ Time Difference (hours)",
                min_value=0.0,
                max_value=8760.0,
                value=1.0,
                step=0.1,
                help="Time since last transaction",
                key="time_difference"
            )
            
            # Number of Neighbors
            num_neighbors = st.number_input(
                "🔗 Number of Neighbors",
                min_value=0,
                max_value=1000,
                value=5,
                step=1,
                help="Number of connected wallet addresses",
                key="num_neighbors"
            )
        
        with col2:
            # Average Transaction Value
            avg_transaction_value = st.number_input(
                "📈 Average Transaction Value ($)",
                min_value=0.0,
                max_value=1000000.0,
                value=500.0,
                step=50.0,
                help="Average value of connected transactions",
                key="avg_transaction_value"
            )
            
            # Degree Centrality
            degree_centrality = st.slider(
                "🎯 Degree Centrality",
                min_value=0.0,
                max_value=1.0,
                value=0.1,
                step=0.01,
                help="Network centrality measure (0-1)",
                key="degree_centrality"
            )
            
            # Betweenness Centrality
            betweenness_centrality = st.slider(
                "🌐 Betweenness Centrality",
                min_value=0.0,
                max_value=1.0,
                value=0.05,
                step=0.01,
                help="Betweenness centrality measure (0-1)",
                key="betweenness_centrality"
            )
        
        # Advanced features in expander
        with st.expander("🔧 Advanced Features"):
            col1, col2 = st.columns(2)
            
            with col1:
                clustering_coefficient = st.slider(
                    "🔺 Clustering Coefficient",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.3,
                    step=0.01,
                    help="Local clustering measure",
                    key="clustering_coefficient"
                )
                
                pagerank_score = st.slider(
                    "📊 PageRank Score",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.1,
                    step=0.01,
                    help="PageRank importance score",
                    key="pagerank_score"
                )
            
            with col2:
                transaction_frequency = st.number_input(
                    "⚡ Transaction Frequency",
                    min_value=0,
                    max_value=1000,
                    value=10,
                    step=1,
                    help="Number of transactions per day",
                    key="transaction_frequency"
                )
                
                time_variance = st.number_input(
                    "📉 Time Variance",
                    min_value=0.0,
                    max_value=100.0,
                    value=5.0,
                    step=0.1,
                    help="Variance in transaction timing",
                    key="time_variance"
                )
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Action buttons
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            predict_button = st.button(
                "🔍 Analyze Transaction",
                type="primary",
                use_container_width=True,
                help="Run fraud detection with explainable AI"
            )
        
        with col2:
            load_sample_button = st.button(
                "📋 Load Sample Data",
                use_container_width=True,
                help="Load sample transaction data for testing"
            )
        
        with col3:
            clear_button = st.button(
                "🗑️ Clear All",
                use_container_width=True,
                help="Clear all input fields"
            )
        
        # Handle button actions
        if load_sample_button:
            load_sample_data()
        
        if clear_button:
            clear_all_fields()
        
        # Handle flags for sample data and clear fields
        if st.session_state.get('load_sample_flag', False):
            # Set default values for sample data
            st.session_state.transaction_amount = 5000.0
            st.session_state.time_difference = 0.5
            st.session_state.num_neighbors = 8
            st.session_state.avg_transaction_value = 1200.0
            st.session_state.degree_centrality = 0.25
            st.session_state.betweenness_centrality = 0.15
            st.session_state.clustering_coefficient = 0.4
            st.session_state.pagerank_score = 0.2
            st.session_state.transaction_frequency = 25
            st.session_state.time_variance = 2.0
            st.session_state.load_sample_flag = False  # Reset flag
        
        if st.session_state.get('clear_fields_flag', False):
            # Set default values for cleared fields
            st.session_state.transaction_amount = 1000.0
            st.session_state.time_difference = 1.0
            st.session_state.num_neighbors = 5
            st.session_state.avg_transaction_value = 500.0
            st.session_state.degree_centrality = 0.1
            st.session_state.betweenness_centrality = 0.05
            st.session_state.clustering_coefficient = 0.3
            st.session_state.pagerank_score = 0.1
            st.session_state.transaction_frequency = 10
            st.session_state.time_variance = 5.0
            st.session_state.clear_fields_flag = False  # Reset flag
        
        # Return features dictionary using widget values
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
        
        return features, predict_button


def create_output_panel(prediction_result: Optional[Dict[str, Any]]):
    """Create output display panel."""
    with st.container():
        st.markdown('<div class="output-panel">', unsafe_allow_html=True)
        
        st.markdown('<div class="section-header">🎯 Prediction Result</div>', unsafe_allow_html=True)
        
        if prediction_result is None:
            # Default state
            st.markdown("""
            <div style="text-align: center; padding: 2rem; color: #64748B;">
                <h3>Ready for Analysis</h3>
                <p>Enter transaction features and click "Analyze Transaction" to begin.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Display prediction result
            prediction = prediction_result.get('prediction', 'unknown')
            fraud_prob = prediction_result.get('fraud_probability', 0.0)
            legitimate_prob = prediction_result.get('legitimate_probability', 0.0)
            confidence = prediction_result.get('confidence', 0.0)
            
            # Prediction alert
            if prediction == 'fraud':
                st.markdown(f"""
                <div class="fraud-alert">
                    <h3 style="margin: 0 0 0.5rem 0;">🚨 FRAUD DETECTED</h3>
                    <p style="margin: 0;">This transaction shows suspicious patterns requiring immediate investigation.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="safe-alert">
                    <h3 style="margin: 0 0 0.5rem 0;">✅ LEGITIMATE TRANSACTION</h3>
                    <p style="margin: 0;">This transaction appears normal based on current patterns.</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Probability display
            col1, col2 = st.columns(2)
            
            with col1:
                # Fraud probability gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=fraud_prob * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Fraud Risk Score"},
                    delta={'reference': 50},
                    gauge={
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "#EF4444" if fraud_prob > 0.5 else "#10B981"},
                        'steps': [
                            {'range': [0, 30], 'color': "#064E3B"},
                            {'range': [30, 70], 'color': "#F59E0B"},
                            {'range': [70, 100], 'color': "#991B1B"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                
                fig.update_layout(
                    height=300,
                    font={'color': "#F1F5F9"},
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Statistics display
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.8); border-radius: 8px; padding: 1rem; margin-top: 1rem;">
                    <h4 style="color: #60A5FA; margin: 0 0 1rem 0;">📊 Prediction Statistics</h4>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
                        <div>
                            <p style="color: #EF4444; font-weight: 600; margin: 0;">
                                Fraud Probability
                            </p>
                            <p style="font-size: 1.5rem; font-weight: 700; margin: 0;">
                                {fraud_prob:.1%}
                            </p>
                        </div>
                        <div>
                            <p style="color: #10B981; font-weight: 600; margin: 0;">
                                Legitimate Probability
                            </p>
                            <p style="font-size: 1.5rem; font-weight: 700; margin: 0;">
                                {legitimate_prob:.1%}
                            </p>
                        </div>
                        <div>
                            <p style="color: #3B82F6; font-weight: 600; margin: 0;">
                                Model Confidence
                            </p>
                            <p style="font-size: 1.5rem; font-weight: 700; margin: 0;">
                                {confidence:.1%}
                            </p>
                        </div>
                        <div>
                            <p style="color: #8B5CF6; font-weight: 600; margin: 0;">
                                Model Type
                            </p>
                            <p style="font-size: 1rem; font-weight: 600; margin: 0;">
                                {prediction_result.get('model_type', 'XAI-FRD')}
                            </p>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)


def create_explanation_panel(xai_analysis: Optional[Dict[str, Any]]):
    """Create explanation display panel."""
    with st.container():
        st.markdown('<div class="explanation-box">', unsafe_allow_html=True)
        
        st.markdown('<div class="section-header">🧠 Explainable AI Analysis</div>', unsafe_allow_html=True)
        
        if xai_analysis is None:
            st.markdown("""
            <div style="text-align: center; padding: 2rem; color: #93C5FD;">
                <h4>Explainable AI Analysis</h4>
                <p>Run analysis to see detailed explanations and reasoning.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            explanation = xai_analysis.get('explanation', {})
            
            # Summary explanation
            if 'summary' in explanation:
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.8); border-radius: 8px; padding: 1rem; margin-bottom: 1rem;">
                    <h4 style="color: #60A5FA; margin: 0 0 0.5rem 0;">📝 Executive Summary</h4>
                    <p style="color: #DBEAFE; line-height: 1.6;">
                        {explanation['summary']}
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            # Risk analysis
            if 'risk_analysis' in explanation:
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.8); border-radius: 8px; padding: 1rem; margin-bottom: 1rem;">
                    <h4 style="color: #F59E0B; margin: 0 0 0.5rem 0;">⚠️ Risk Analysis</h4>
                    <p style="color: #FED7AA; line-height: 1.6; white-space: pre-line;">
                        {explanation['risk_analysis']}
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            # Recommendations
            if 'recommendations' in explanation:
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.8); border-radius: 8px; padding: 1rem;">
                    <h4 style="color: #10B981; margin: 0 0 0.5rem 0;">💡 Recommendations</h4>
                    <p style="color: #D1FAE5; line-height: 1.6; white-space: pre-line;">
                        {explanation['recommendations']}
                    </p>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)


def create_feature_importance_panel(xai_analysis: Optional[Dict[str, Any]]):
    """Create feature importance visualization panel."""
    with st.container():
        st.markdown('<div class="feature-panel">', unsafe_allow_html=True)
        
        st.markdown('<div class="section-header">📊 Feature Importance Analysis</div>', unsafe_allow_html=True)
        
        if xai_analysis is None:
            st.markdown("""
            <div style="text-align: center; padding: 2rem; color: #64748B;">
                <h4>Feature Importance</h4>
                <p>Run analysis to see which features contributed most to the prediction.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            explanation_data = xai_analysis.get('explanation_data', {})
            feature_importance = explanation_data.get('feature_importance', {})
            
            if feature_importance:
                # Sort features by importance
                sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
                features = [item[0] for item in sorted_features]
                importance = [item[1] for item in sorted_features]
                
                # Create color mapping
                colors = ['#EF4444' if imp > 0.2 else '#F59E0B' if imp > 0.1 else '#10B981' for imp in importance]
                
                # Create horizontal bar chart
                fig = go.Figure(
                    data=[
                        go.Bar(
                            x=importance,
                            y=features,
                            orientation='h',
                            marker=dict(
                                color=colors,
                                line=dict(color='white', width=1)
                            ),
                            hovertemplate='<b>%{y}</b><br>Importance: %{x:.3f}<extra></extra>'
                        )
                    ]
                )
                
                fig.update_layout(
                    title="Top Contributing Features",
                    xaxis_title="Importance Score",
                    yaxis_title="Features",
                    height=max(400, len(features) * 40),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='#F1F5F9',
                    xaxis=dict(gridcolor='#334155'),
                    yaxis=dict(gridcolor='#334155')
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Feature insights
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.8); border-radius: 8px; padding: 1rem; margin-top: 1rem;">
                    <h4 style="color: #60A5FA; margin: 0 0 0.5rem 0;">🔍 Key Insights</h4>
                    <p style="color: #DBEAFE; line-height: 1.6;">
                        <strong>Most Important Feature:</strong> {features[0]} ({importance[0]:.1%})<br>
                        <strong>Total Features Analyzed:</strong> {len(features)}<br>
                        <strong>Top 3 Features Contribute:</strong> {sum(importance[:3]):.1%} of decision
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="text-align: center; padding: 2rem; color: #64748B;">
                    <p>No feature importance data available.</p>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)


def create_graph_visualization_panel(prediction_result: Optional[Dict[str, Any]]):
    """Create interactive graph visualization panel."""
    with st.container():
        st.markdown('<div class="graph-panel">', unsafe_allow_html=True)
        
        st.markdown('<div class="section-header">🌐 Transaction Network Visualization</div>', unsafe_allow_html=True)
        
        if prediction_result is None:
            st.markdown("""
            <div style="text-align: center; padding: 3rem; color: #64748B;">
                <h4>Interactive Network Graph</h4>
                <p>Run analysis to see the transaction network with fraud patterns highlighted.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Create sample graph for visualization
            G = create_sample_transaction_graph(prediction_result)
            
            # Create interactive visualization
            fig = create_interactive_graph(G, prediction_result)
            
            st.plotly_chart(fig, use_container_width=True, height=500)
            
            # Graph insights
            st.markdown(f"""
            <div style="background: rgba(30, 41, 59, 0.8); border-radius: 8px; padding: 1rem; margin-top: 1rem;">
                <h4 style="color: #60A5FA; margin: 0 0 0.5rem 0;">📈 Network Insights</h4>
                <p style="color: #DBEAFE; line-height: 1.6;">
                    <strong>Total Nodes:</strong> {G.number_of_nodes()}<br>
                    <strong>Total Edges:</strong> {G.number_of_edges()}<br>
                    <strong>Network Density:</strong> {nx.density(G):.3f}<br>
                    <strong>Average Clustering:</strong> {nx.average_clustering(G):.3f}
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)


def create_sample_transaction_graph(prediction_result: Dict[str, Any]) -> nx.Graph:
    """Create a sample transaction graph based on prediction."""
    G = nx.Graph()
    
    # Add center node (target transaction)
    center_id = 0
    fraud_prob = prediction_result.get('fraud_probability', 0.0)
    
    G.add_node(center_id, 
               fraud_prob=fraud_prob,
               amount=prediction_result.get('transaction_amount', 1000),
               is_center=True)
    
    # Add neighbor nodes
    num_neighbors = prediction_result.get('num_neighbors', 5)
    for i in range(1, num_neighbors + 1):
        # Random features for neighbors
        neighbor_fraud_prob = np.random.uniform(0.1, 0.9)
        neighbor_amount = np.random.uniform(100, 5000)
        
        G.add_node(i, 
                   fraud_prob=neighbor_fraud_prob,
                   amount=neighbor_amount,
                   is_center=False)
        
        # Add edge with weight
        edge_weight = np.random.uniform(0.1, 1.0)
        G.add_edge(center_id, i, weight=edge_weight)
    
    return G


def create_interactive_graph(G: nx.Graph, prediction_result: Dict[str, Any]) -> go.Figure:
    """Create interactive graph visualization."""
    # Create layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Node colors and sizes
    node_colors = []
    node_sizes = []
    node_text = []
    hover_text = []
    
    for node in G.nodes():
        node_data = G.nodes[node]
        fraud_prob = node_data.get('fraud_prob', 0.5)
        
        # Color based on fraud probability
        if fraud_prob > 0.7:
            node_colors.append('#EF4444')  # Red for fraud
        elif fraud_prob > 0.3:
            node_colors.append('#F59E0B')  # Orange for suspicious
        else:
            node_colors.append('#10B981')  # Green for legitimate
        
        # Size based on importance
        if node_data.get('is_center', False):
            node_sizes.append(800)
        else:
            node_sizes.append(400)
        
        # Node labels
        node_text.append(str(node) if node_data.get('is_center', False) else '')
        
        # Hover text
        hover_text.append(
            f"Node: {node}<br>"
            f"Fraud Risk: {fraud_prob:.1%}<br>"
            f"Amount: ${node_data.get('amount', 0):.2f}"
        )
    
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
        line=dict(width=2, color='#4B5563'),
        hoverinfo='none',
        mode='lines'
    )
    
    # Create node trace
    node_x = [pos[node][0] for node in G.nodes()]
    node_y = [pos[node][1] for node in G.nodes()]
    
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        hoverinfo='text',
        hovertext=hover_text,
        text=node_text,
        textposition="middle center",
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
            line=dict(width=2, color='white')
        )
    )
    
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
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#F1F5F9',
            annotations=[
                dict(
                    text="🔴 Fraud | 🟠 Suspicious | 🟢 Legitimate",
                    showarrow=False,
                    xref="paper", yref="paper",
                    x=0.005, y=-0.002,
                    font=dict(color="#93C5FD", size=12)
                )
            ]
        )
    )
    
    return fig


def call_api_prediction(features: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Call API for prediction."""
    try:
        # Prepare request data
        request_data = {
            "transaction_amount": features.get('transaction_amount', 0.0),
            "time_difference": features.get('time_difference', 0.0),
            "num_neighbors": int(features.get('num_neighbors', 0)),
            "avg_transaction_value": features.get('avg_transaction_value', 0.0),
            "degree_centrality": features.get('degree_centrality', 0.0),
            "betweenness_centrality": features.get('betweenness_centrality', 0.0),
            "clustering_coefficient": features.get('clustering_coefficient', 0.0),
            "pagerank_score": features.get('pagerank_score', 0.0),
            "transaction_frequency": features.get('transaction_frequency', 0),
            "time_variance": features.get('time_variance', 0.0),
            "explanation_method": "attention",
            "include_visualization": True,
            "include_compliance_report": False
        }
        
        # Make API call
        response = requests.post(
            f"{API_BASE_URL}/xai/predict",
            json=request_data,
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.warning(f"API not available ({response.status_code}). Using demo mode with simulated predictions.")
            return create_demo_prediction(features)
            
    except requests.exceptions.RequestException as e:
        st.warning(f"Connection Error: {str(e)}. Using demo mode with simulated predictions.")
        return create_demo_prediction(features)
    except Exception as e:
        st.warning(f"Prediction Error: {str(e)}. Using demo mode with simulated predictions.")
        return create_demo_prediction(features)


def create_demo_prediction(features: Dict[str, Any]) -> Dict[str, Any]:
    """Create a demo prediction when API is not available."""
    # Simulate prediction based on features
    amount = features.get('transaction_amount', 1000.0)
    time_diff = features.get('time_difference', 1.0)
    neighbors = features.get('num_neighbors', 5)
    degree_cent = features.get('degree_centrality', 0.1)
    
    # Simple risk scoring
    risk_score = 0.0
    if amount > 5000:
        risk_score += 0.3
    if time_diff < 1.0:
        risk_score += 0.2
    if neighbors > 10:
        risk_score += 0.2
    if degree_cent > 0.2:
        risk_score += 0.3
    
    # Add some randomness
    risk_score += np.random.uniform(-0.1, 0.1)
    risk_score = max(0.0, min(1.0, risk_score))
    
    is_fraud = risk_score > 0.6
    
    # Create feature importance
    feature_importance = {
        'Transaction Amount': min(0.4, amount / 10000),
        'Time Difference': min(0.3, (2.0 - time_diff) / 2.0),
        'Number of Neighbors': min(0.3, neighbors / 20),
        'Degree Centrality': degree_cent * 2,
        'Betweenness Centrality': features.get('betweenness_centrality', 0.05) * 2,
        'Clustering Coefficient': features.get('clustering_coefficient', 0.3) * 0.5
    }
    
    # Normalize importance
    total_imp = sum(feature_importance.values())
    if total_imp > 0:
        feature_importance = {k: v/total_imp for k, v in feature_importance.items()}
    
    # Create explanation
    if is_fraud:
        summary = f"HIGH RISK: Transaction shows suspicious patterns with {risk_score:.1%} fraud probability."
        risk_analysis = "Key risk factors: unusual transaction amount, rapid transaction timing, and high network connectivity."
        recommendations = "Immediate investigation recommended. Consider enhanced due diligence and potential transaction freeze."
    else:
        summary = f"LOW RISK: Transaction appears normal with {risk_score:.1%} fraud probability."
        risk_analysis = "Normal transaction patterns with standard timing and network characteristics."
        recommendations = "No action required. Continue standard monitoring."
    
    return {
        'transaction_id': f"DEMO_{int(time.time())}",
        'prediction': 'fraud' if is_fraud else 'legitimate',
        'fraud_probability': risk_score,
        'legitimate_probability': 1.0 - risk_score,
        'confidence': 0.85 + np.random.uniform(-0.1, 0.1),
        'model_type': 'XAI-FRD (Demo Mode)',
        'xai_analysis': {
            'explanation': {
                'summary': summary,
                'risk_analysis': risk_analysis,
                'recommendations': recommendations
            },
            'explanation_data': {
                'feature_importance': feature_importance,
                'method': 'attention',
                'important_nodes': list(range(1, min(neighbors + 1, 10)))
            }
        }
    }


def load_sample_data():
    """Load sample transaction data."""
    # Use a flag to indicate sample data should be loaded
    st.session_state.load_sample_flag = True
    st.success("Sample data loaded! This represents a suspicious transaction pattern.")


def clear_all_fields():
    """Clear all input fields."""
    # Use a flag to indicate fields should be cleared
    st.session_state.clear_fields_flag = True
    st.success("All fields cleared!")


def validate_inputs(features: Dict[str, Any]) -> bool:
    """Validate input features."""
    errors = []
    
    if features.get('transaction_amount', 0) <= 0:
        errors.append("Transaction amount must be greater than 0")
    
    if features.get('time_difference', 0) < 0:
        errors.append("Time difference cannot be negative")
    
    if features.get('num_neighbors', 0) < 0:
        errors.append("Number of neighbors cannot be negative")
    
    if errors:
        for error in errors:
            st.error(f"❌ {error}")
        return False
    
    return True


def main():
    """Main application function."""
    # Create header
    create_header()
    
    # Create input panel
    features, predict_button = create_input_panel()
    
    # Initialize session state for results
    if 'prediction_result' not in st.session_state:
        st.session_state.prediction_result = None
    if 'xai_analysis' not in st.session_state:
        st.session_state.xai_analysis = None
    
    # Handle prediction
    if predict_button:
        if validate_inputs(features):
            with st.spinner('🔄 Analyzing transaction with Explainable AI...'):
                prediction_result = call_api_prediction(features)
                
                if prediction_result:
                    st.session_state.prediction_result = prediction_result
                    st.session_state.xai_analysis = prediction_result.get('xai_analysis', {})
                    st.success("✅ Analysis completed successfully!")
                else:
                    st.session_state.prediction_result = None
                    st.session_state.xai_analysis = None
        else:
            st.stop()
    
    # Create output layout
    prediction_result = st.session_state.get('prediction_result')
    xai_analysis = st.session_state.get('xai_analysis')
    
    # Create columns for layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Output panel
        create_output_panel(prediction_result)
        
        # Explanation panel
        create_explanation_panel(xai_analysis)
    
    with col2:
        # Feature importance panel
        create_feature_importance_panel(xai_analysis)
    
    # Graph visualization (full width)
    create_graph_visualization_panel(prediction_result)
    
    # Footer
    st.markdown("""
    <div style="text-align: center; padding: 2rem; color: #64748B; margin-top: 2rem;">
        <p>🔍 DeFi Fraud Detection System | Powered by Explainable AI</p>
        <p style="font-size: 0.8rem;">ETGT-FRD: Explainable Temporal Graph Transformer for Fraud Ring Detection</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
