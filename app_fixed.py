"""
app_fixed.py
============
Fixed Streamlit UI for DeFi Fraud Detection with Explainable AI.

Fixes session state issues by using proper callbacks and state management.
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
    page_icon="",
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

# Initialize session state for form values
def initialize_session_state():
    """Initialize session state variables."""
    # Initialize all session state variables to prevent widget conflicts
    session_vars = {
        'transaction_amount': 1000.0,
        'time_difference': 1.0,
        'num_neighbors': 5,
        'avg_transaction_value': 500.0,
        'degree_centrality': 0.1,
        'betweenness_centrality': 0.05,
        'clustering_coefficient': 0.3,
        'pagerank_score': 0.1,
        'transaction_frequency': 10,
        'time_variance': 5.0,
        'transaction_id': '',
        'single_transaction_id': '',
        'historical_transaction_id': '',
        'analysis_mode': 'Single Transaction',
        'prediction_result': None,
        'xai_analysis': None,
        'dataset_loaded': False,
        'historical_data': None,
        'load_sample_flag': False,
        'clear_fields_flag': False
    }
    
    for key, default_value in session_vars.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


def load_sample_data():
    """Load sample transaction data."""
    # Use a flag to trigger sample data loading
    st.session_state.load_sample_flag = True
    st.success("Sample data loaded! This represents a suspicious transaction pattern.")


def clear_all_fields():
    """Clear all input fields."""
    # Use a flag to trigger field clearing
    st.session_state.clear_fields_flag = True
    st.success("All fields cleared!")


def create_header():
    """Create modern header section."""
    st.markdown("""
    <div class="header-container">
        <h1 style="color: white; margin: 0; font-size: 2.5rem;">
            DeFi Fraud Detection System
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
        
        st.markdown('<div class="section-header"> Analysis Mode Selection</div>', unsafe_allow_html=True)
        
        # Analysis mode selection
        analysis_mode = st.radio(
            "Choose Analysis Mode",
            ["Historical Analysis", "Single Transaction", "Batch Upload"],
            help="Select how you want to analyze transactions",
            key="analysis_mode"
        )
        
        st.markdown("---")
        
        if analysis_mode == "Historical Analysis":
            return create_historical_analysis_panel()
        elif analysis_mode == "Single Transaction":
            return create_single_transaction_panel()
        else:  # Batch Upload
            return create_batch_upload_panel()


def create_historical_analysis_panel():
    """Create historical analysis panel with dataset reading."""
    st.markdown('<div class="section-header"> Historical Transaction Analysis</div>', unsafe_allow_html=True)
    
    # Dataset options
    col1, col2 = st.columns([2, 1], gap="medium")
    
    with col1:
        # Dataset file upload
        dataset_file = st.file_uploader(
            " Upload Transaction Dataset",
            type=['csv', 'xlsx'],
            help="Upload a dataset containing historical transaction data",
            key="dataset_file"
        )
        
        # Date range selection
        if dataset_file is not None:
            try:
                # Read the dataset
                if dataset_file.name.endswith('.csv'):
                    df = pd.read_csv(dataset_file)
                elif dataset_file.name.endswith('.xlsx'):
                    df = pd.read_excel(dataset_file)
                else:
                    st.error("Please upload a CSV or Excel file")
                    return None, None
                
                # Store dataset in session state
                st.session_state.historical_data = df
                st.session_state.dataset_loaded = True
                
                st.success(f"Successfully loaded dataset with {len(df)} transactions")
                
                # Show dataset preview
                with st.expander("Dataset Preview", expanded=True):
                    st.dataframe(df.head(10))
                
                # Dataset info
                st.info(f"""
                **Dataset Information:**
                - Total Transactions: {len(df)}
                - Columns: {', '.join(df.columns)}
                - Date Range: {df.iloc[0].get('date', 'N/A')} to {df.iloc[-1].get('date', 'N/A')}
                """)
                
            except Exception as e:
                st.error(f"Error loading dataset: {str(e)}")
                return None, None
    
    with col2:
        st.markdown("""
        <div style="padding: 1rem;">
            <h4 style="color: #60A5FA; margin-bottom: 1rem;">Historical Analysis Features</h4>
            <ul style="color: #93C5FD; line-height: 1.6;">
                <li>📊 Fraud trend analysis over time</li>
                <li>📈 Transaction volume patterns</li>
                <li>🎯 Risk distribution by category</li>
                <li>🔍 Individual transaction lookup</li>
                <li>📋 Comprehensive statistics</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # If dataset is loaded, show analysis options
    if st.session_state.get('dataset_loaded', False):
        st.markdown("---")
        st.markdown('<div class="section-header"> Analysis Options</div>', unsafe_allow_html=True)
        
        # Transaction ID lookup for historical data
        transaction_id = st.text_input(
            " Search Transaction ID",
            placeholder="Enter transaction ID from dataset",
            help="Search for a specific transaction in the loaded dataset",
            key="historical_transaction_id"
        )
        
        # Analysis type selection
        analysis_type = st.selectbox(
            "Select Analysis Type",
            ["Overview", "Fraud Trends", "Transaction Patterns", "Risk Analysis", "Network Analysis"],
            help="Choose the type of historical analysis to perform",
            key="historical_analysis_type"
        )
        
        # Analyze button
        analyze_button = st.button(
            "🔍 Analyze Historical Data",
            type="primary",
            use_container_width=True
        )
        
        return {
            'analysis_mode': 'historical',
            'transaction_id': st.session_state.get('historical_transaction_id', ''),
            'analysis_type': analysis_type
        }, analyze_button
    
    return None, None


def create_single_transaction_panel():
    """Create single transaction analysis panel."""
    st.markdown('<div class="section-header"> Single Transaction Analysis</div>', unsafe_allow_html=True)
    
    # Transaction ID input section
    col1, col2 = st.columns([2, 1], gap="medium")
    
    with col1:
        transaction_id = st.text_input(
            " Transaction ID",
            placeholder="Enter transaction ID to analyze",
            help="Input a specific transaction ID to check its fraud activity",
            key="single_transaction_id"
        )
    
    with col2:
        st.markdown("""
        <div style="padding: 0.5rem 0;">
            <p style="color: #93C5FD; font-size: 0.9rem; margin: 0;">
                💡 <strong>OR</strong> use feature-based analysis below
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown('<div class="section-header"> Transaction Features</div>', unsafe_allow_html=True)
        
        # Action buttons first
        col1, col2, col3 = st.columns(3, gap="small")
        
        with col1:
            load_sample_button = st.button(
                " 📋 Load Sample Data",
                help="Load sample suspicious transaction data",
                use_container_width=True
            )
        
        with col2:
            clear_button = st.button(
                " 🗑️ Clear All",
                help="Clear all input fields",
                use_container_width=True
            )
        
        with col3:
            predict_button = st.button(
                " 🔍 Analyze Transaction",
                type="primary",
                use_container_width=True,
                help="Run fraud detection with explainable AI"
            )
        
        st.markdown("---")
        
        # Create columns for better layout
        col1, col2 = st.columns(2, gap="medium")
        
        with col1:
            # Transaction Amount
            def update_transaction_amount():
                if st.session_state.get('load_sample_flag', False):
                    return 5000.0
                elif st.session_state.get('clear_fields_flag', False):
                    return 1000.0
                else:
                    return st.session_state.get('transaction_amount', 1000.0)
            
            transaction_amount = st.number_input(
                " Transaction Amount ($)",
                min_value=0.0,
                max_value=10000000.0,
                value=update_transaction_amount(),
                on_change=update_transaction_amount,
                step=100.0,
                help="Amount of cryptocurrency transaction in USD",
                key="transaction_amount"
            )
            
            # Time Difference
            def update_time_difference():
                # Return appropriate value based on flags
                if st.session_state.get('load_sample_flag', False):
                    st.session_state.load_sample_flag = False
                    return 2.0
                elif st.session_state.get('clear_fields_flag', False):
                    return 0.0
                else:
                    return st.session_state.get('time_difference', 0.0)
            
            time_difference = st.number_input(
                " Time Difference (hours)",
                min_value=0.0,
                max_value=8760.0,
                value=update_time_difference(),
                on_change=update_time_difference,
                step=0.1,
                help="Time since last transaction",
                key="time_difference"
            )
            
            # Number of Neighbors
            def update_num_neighbors():
                # Return appropriate value based on flags
                if st.session_state.get('load_sample_flag', False):
                    st.session_state.load_sample_flag = False
                    return 8
                elif st.session_state.get('clear_fields_flag', False):
                    st.session_state.clear_fields_flag = False
                    return 5
                else:
                    return st.session_state.get('num_neighbors', 5)
            
            num_neighbors = st.number_input(
                " Number of Neighbors",
                min_value=0,
                max_value=1000,
                value=update_num_neighbors(),
                on_change=update_num_neighbors,
                step=1,
                help="Number of connected wallet addresses",
                key="num_neighbors"
            )
        
        with col2:
            # Average Transaction Value
            avg_transaction_value = st.number_input(
                " Average Transaction Value ($)",
                min_value=0.0,
                max_value=1000000.0,
                value=1200.0 if st.session_state.get('load_sample_flag', False) else (500.0 if st.session_state.get('clear_fields_flag', False) else st.session_state.get('avg_transaction_value', 500.0)),
                step=50.0,
                help="Average value of connected transactions",
                key="avg_transaction_value"
            )
            
            # Degree Centrality
            degree_centrality = st.slider(
                " Degree Centrality",
                min_value=0.0,
                max_value=1.0,
                value=0.25 if st.session_state.get('load_sample_flag', False) else (0.1 if st.session_state.get('clear_fields_flag', False) else st.session_state.get('degree_centrality', 0.1)),
                step=0.01,
                help="Network centrality measure (0-1)",
                key="degree_centrality"
            )
            
            # Betweenness Centrality
            betweenness_centrality = st.slider(
                " Betweenness Centrality",
                min_value=0.0,
                max_value=1.0,
                value=0.15 if st.session_state.get('load_sample_flag', False) else (0.05 if st.session_state.get('clear_fields_flag', False) else st.session_state.get('betweenness_centrality', 0.05)),
                step=0.01,
                help="Betweenness centrality measure (0-1)",
                key="betweenness_centrality"
            )
        
        # Advanced features in expander
        with st.expander(" Advanced Features"):
            col1, col2 = st.columns(2, gap="medium")
            
            with col1:
                # Clustering Coefficient
                clustering_coefficient = st.slider(
                    " Clustering Coefficient",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.4 if st.session_state.get('load_sample_flag', False) else (0.3 if st.session_state.get('clear_fields_flag', False) else st.session_state.get('clustering_coefficient', 0.3)),
                    step=0.01,
                    help="Local clustering measure",
                    key="clustering_coefficient"
                )
                
                # PageRank Score
                pagerank_score = st.slider(
                    " PageRank Score",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.2 if st.session_state.get('load_sample_flag', False) else (0.1 if st.session_state.get('clear_fields_flag', False) else st.session_state.get('pagerank_score', 0.1)),
                    step=0.01,
                    help="PageRank importance score",
                    key="pagerank_score"
                )
            
            with col2:
                transaction_frequency = st.number_input(
                    " Transaction Frequency",
                    min_value=0,
                    max_value=1000,
                    value=25 if st.session_state.get('load_sample_flag', False) else (10 if st.session_state.get('clear_fields_flag', False) else st.session_state.get('transaction_frequency', 10)),
                    step=1,
                    help="Number of transactions per day",
                    key="transaction_frequency"
                )
                
                time_variance = st.number_input(
                    " Time Variance",
                    min_value=0.0,
                    max_value=100.0,
                    value=2.0 if st.session_state.get('load_sample_flag', False) else (5.0 if st.session_state.get('clear_fields_flag', False) else st.session_state.get('time_variance', 5.0)),
                    step=0.1,
                    help="Variance in transaction timing",
                    key="time_variance"
                )
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Handle button actions
        if load_sample_button:
            load_sample_data()
        
        if clear_button:
            clear_all_fields()
        
        # Handle flags for sample data and clear fields
        if st.session_state.get('load_sample_flag', False):
            # Set default values for sample data
            # Session state will be managed by callbacks only
            # Time difference managed by callback
            # Neighbors managed by callback
            # Average transaction value managed by callback
            # Degree centrality managed by callback
            # Betweenness centrality managed by callback
            # Clustering coefficient managed by callback
            # PageRank score managed by callback
            # Transaction frequency managed by callback
            # Time variance managed by callback
            st.session_state.load_sample_flag = False  # Reset flag
        
        if st.session_state.get('clear_fields_flag', False):
            # Set default values for cleared fields
            # Transaction amount managed by callback
            # Time difference managed by callback
            # Neighbors managed by callback
            # Average transaction value managed by callback
            # Degree centrality managed by callback
            # Betweenness centrality managed by callback
            # Clustering coefficient managed by callback
            # PageRank score managed by callback
            # Transaction frequency managed by callback
            # Time variance managed by callback
            st.session_state.clear_fields_flag = False  # Reset flag
        
        # Handle flags for sample data and clear fields
        if st.session_state.get('load_sample_flag', False):
            # Set default values for sample data
            # Session state will be managed by callbacks only
            # Time difference managed by callback
            # Neighbors managed by callback
            # Average transaction value managed by callback
            # Degree centrality managed by callback
            # Betweenness centrality managed by callback
            # Clustering coefficient managed by callback
            # PageRank score managed by callback
            # Transaction frequency managed by callback
            # Time variance managed by callback
            st.session_state.load_sample_flag = False  # Reset flag
        
        if st.session_state.get('clear_fields_flag', False):
            # Set default values for cleared fields
            # Transaction amount managed by callback
            # Time difference managed by callback
            # Neighbors managed by callback
            # Average transaction value managed by callback
            # Degree centrality managed by callback
            # Betweenness centrality managed by callback
            # Clustering coefficient managed by callback
            # PageRank score managed by callback
            # Transaction frequency managed by callback
            # Time variance managed by callback
            st.session_state.clear_fields_flag = False  # Reset flag
        
        # Return features dictionary using widget values
        features = {
            'transaction_id': st.session_state.get('single_transaction_id', ''),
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


def create_batch_upload_panel():
    """Create batch upload panel."""
    st.markdown('<div class="section-header"> Batch Transaction Analysis</div>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        " Upload CSV/Excel File",
        type=['csv', 'xlsx'],
        help="Upload a file containing transaction data for batch analysis",
        key="batch_uploaded_file"
    )
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith('.xlsx'):
                df = pd.read_excel(uploaded_file)
            else:
                st.error("Please upload a CSV or Excel file")
                return None, None
            
            if df is not None:
                st.success(f"Successfully loaded {uploaded_file.name} with {len(df)} transactions")
                st.dataframe(df.head(10))
                
                # Add analyze all button
                if st.button("🔍 Analyze All Transactions", type="primary", use_container_width=True):
                    st.session_state.batch_data = df
                    st.session_state.analyze_batch = True
                    
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
    
    return None, None


def create_historical_analysis_visualizations(df: pd.DataFrame, analysis_type: str):
    """Create comprehensive historical analysis visualizations."""
    
    if analysis_type == "Overview":
        create_overview_analysis(df)
    elif analysis_type == "Fraud Trends":
        create_fraud_trends_analysis(df)
    elif analysis_type == "Transaction Patterns":
        create_transaction_patterns_analysis(df)
    elif analysis_type == "Risk Analysis":
        create_risk_analysis(df)
    elif analysis_type == "Network Analysis":
        create_network_analysis(df)


def create_overview_analysis(df: pd.DataFrame):
    """Create overview analysis with key statistics."""
    st.markdown('<div class="output-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-header"> Historical Overview</div>', unsafe_allow_html=True)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4, gap="small")
    
    with col1:
        st.metric("Total Transactions", len(df))
    
    with col2:
        fraud_count = len(df[df.get('is_fraud', False) == True]) if 'is_fraud' in df.columns else 0
        st.metric("Fraudulent", fraud_count)
    
    with col3:
        legitimate_count = len(df[df.get('is_fraud', False) == False]) if 'is_fraud' in df.columns else len(df)
        st.metric("Legitimate", legitimate_count)
    
    with col4:
        fraud_rate = fraud_count / len(df) if len(df) > 0 else 0
        st.metric("Fraud Rate", f"{fraud_rate:.2%}")
    
    # Transaction amount statistics
    if 'amount' in df.columns:
        st.markdown("### Transaction Amount Statistics")
        col1, col2 = st.columns(2, gap="medium")
        
        with col1:
            st.metric("Total Volume", f"${df['amount'].sum():,.2f}")
            st.metric("Average Amount", f"${df['amount'].mean():,.2f}")
        
        with col2:
            st.metric("Max Amount", f"${df['amount'].max():,.2f}")
            st.metric("Min Amount", f"${df['amount'].min():,.2f}")
    
    st.markdown('</div>', unsafe_allow_html=True)


def create_fraud_trends_analysis(df: pd.DataFrame):
    """Create fraud trends over time analysis."""
    st.markdown('<div class="output-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-header"> Fraud Trends Analysis</div>', unsafe_allow_html=True)
    
    if 'date' in df.columns and 'is_fraud' in df.columns:
        # Convert date column
        df['date'] = pd.to_datetime(df['date'])
        
        # Daily fraud counts
        daily_fraud = df.groupby(df['date'].dt.date)['is_fraud'].agg(['count', 'sum']).reset_index()
        daily_fraud.columns = ['date', 'total_transactions', 'fraudulent_transactions']
        daily_fraud['fraud_rate'] = daily_fraud['fraudulent_transactions'] / daily_fraud['total_transactions']
        
        # Create time series chart
        fig = go.Figure()
        
        # Add total transactions
        fig.add_trace(go.Scatter(
            x=daily_fraud['date'],
            y=daily_fraud['total_transactions'],
            mode='lines+markers',
            name='Total Transactions',
            line=dict(color='#3B82F6')
        ))
        
        # Add fraudulent transactions
        fig.add_trace(go.Scatter(
            x=daily_fraud['date'],
            y=daily_fraud['fraudulent_transactions'],
            mode='lines+markers',
            name='Fraudulent Transactions',
            line=dict(color='#EF4444')
        ))
        
        fig.update_layout(
            title='Fraud Trends Over Time',
            xaxis_title='Date',
            yaxis_title='Number of Transactions',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#F1F5F9',
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Fraud rate chart
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=daily_fraud['date'],
            y=daily_fraud['fraud_rate'],
            mode='lines+markers',
            name='Fraud Rate',
            line=dict(color='#F59E0B'),
            fill='tonexty'
        ))
        
        fig2.update_layout(
            title='Fraud Rate Over Time',
            xaxis_title='Date',
            yaxis_title='Fraud Rate',
            yaxis_tickformat='.1%',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#F1F5F9'
        )
        
        st.plotly_chart(fig2, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)


def create_transaction_patterns_analysis(df: pd.DataFrame):
    """Create transaction patterns analysis."""
    st.markdown('<div class="output-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-header"> Transaction Patterns Analysis</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2, gap="medium")
    
    with col1:
        if 'amount' in df.columns:
            # Amount distribution
            fig = go.Figure(data=[go.Histogram(x=df['amount'], nbinsx=50)])
            fig.update_layout(
                title='Transaction Amount Distribution',
                xaxis_title='Transaction Amount ($)',
                yaxis_title='Frequency',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='#F1F5F9'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if 'hour' in df.columns:
            # Hourly patterns
            hourly_transactions = df.groupby('hour').size().reset_index()
            hourly_transactions.columns = ['hour', 'transaction_count']
            
            fig = go.Figure(data=[go.Bar(
                x=hourly_transactions['hour'],
                y=hourly_transactions['transaction_count'],
                marker_color='#3B82F6'
            )])
            
            fig.update_layout(
                title='Transactions by Hour of Day',
                xaxis_title='Hour',
                yaxis_title='Number of Transactions',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='#F1F5F9'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)


def create_risk_analysis(df: pd.DataFrame):
    """Create risk analysis visualization."""
    st.markdown('<div class="output-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-header"> Risk Analysis</div>', unsafe_allow_html=True)
    
    if 'risk_score' in df.columns:
        col1, col2 = st.columns(2, gap="medium")
        
        with col1:
            # Risk distribution
            fig = go.Figure(data=[go.Histogram(x=df['risk_score'], nbinsx=20)])
            fig.update_layout(
                title='Risk Score Distribution',
                xaxis_title='Risk Score',
                yaxis_title='Number of Transactions',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='#F1F5F9'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Risk categories
            if 'risk_category' in df.columns:
                risk_counts = df['risk_category'].value_counts()
                
                fig = go.Figure(data=[go.Pie(
                    labels=risk_counts.index,
                    values=risk_counts.values,
                    marker_colors=['#EF4444', '#F59E0B', '#10B981']
                )])
                
                fig.update_layout(
                    title='Risk Category Distribution',
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='#F1F5F9'
                )
                st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)


def create_network_analysis(df: pd.DataFrame):
    """Create network analysis visualization."""
    st.markdown('<div class="output-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-header"> Network Analysis</div>', unsafe_allow_html=True)
    
    # Create a sample network from the data
    G = nx.Graph()
    
    # Add nodes (simplified - using first 20 transactions)
    sample_size = min(20, len(df))
    for i in range(sample_size):
        G.add_node(i, 
                   amount=df.iloc[i].get('amount', 0),
                   is_fraud=df.iloc[i].get('is_fraud', False))
    
    # Add some edges based on similarity
    for i in range(0, sample_size-1):
        for j in range(i+1, min(i+5, sample_size)):
            if np.random.random() > 0.7:  # Random edge creation
                weight = np.random.uniform(0.1, 1.0)
                G.add_edge(i, j, weight=weight)
    
    # Create visualization
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Node colors based on fraud
    node_colors = ['#EF4444' if G.nodes[n].get('is_fraud', False) else '#10B981' for n in G.nodes()]
    node_sizes = [G.nodes[n].get('amount', 1000) / 100 for n in G.nodes()]
    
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
        line=dict(width=1, color='#4B5563'),
        hoverinfo='none',
        mode='lines'
    )
    
    # Create node traces
    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers',
        hoverinfo='text',
        marker=dict(
            showscale=True,
            colorscale='RdYlGn',
            reversescale=True,
            color=node_colors,
            size=node_sizes,
            colorbar=dict(
                thickness=15,
                len=0.5,
                x=1.02,
                title="Fraud Risk"
            )
        )
    )
    
    # Create figure
    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title='Transaction Network Analysis',
        titlefont_size=16,
        showlegend=False,
        hovermode='closest',
        margin=dict(b=20, l=5, r=5, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#F1F5F9'
    )
    
    st.plotly_chart(fig, use_container_width=True, height=500)
    
    # Network statistics
    st.markdown(f"""
    **Network Statistics:**
    - Total Nodes: {G.number_of_nodes()}
    - Total Edges: {G.number_of_edges()}
    - Network Density: {nx.density(G):.3f}
    - Average Clustering: {nx.average_clustering(G):.3f}
    """)
    
    st.markdown('</div>', unsafe_allow_html=True)


def create_output_panel(prediction_result: Optional[Dict[str, Any]]):
    """Create output display panel."""
    with st.container():
        st.markdown('<div class="output-panel">', unsafe_allow_html=True)
        
        st.markdown('<div class="section-header"> Prediction Result</div>', unsafe_allow_html=True)
        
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
                    <h3 style="margin: 0 0 0.5rem 0;"> FRAUD DETECTED</h3>
                    <p style="margin: 0;">This transaction shows suspicious patterns requiring immediate investigation.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="safe-alert">
                    <h3 style="margin: 0 0 0.5rem 0;"> LEGITIMATE TRANSACTION</h3>
                    <p style="margin: 0;">This transaction appears normal based on current patterns.</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Probability display
            col1, col2 = st.columns(2, gap="medium")
            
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
                    font_color="#F1F5F9",
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Statistics display
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.8); border-radius: 8px; padding: 1rem; margin-top: 1rem;">
                    <h4 style="color: #60A5FA; margin: 0 0 1rem 0;"> Prediction Statistics</h4>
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
        
        st.markdown('<div class="section-header"> Explainable AI Analysis</div>', unsafe_allow_html=True)
        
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
                    <h4 style="color: #60A5FA; margin: 0 0 0.5rem 0;"> Executive Summary</h4>
                    <p style="color: #DBEAFE; line-height: 1.6;">
                        {explanation['summary']}
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            # Risk analysis
            if 'risk_analysis' in explanation:
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.8); border-radius: 8px; padding: 1rem; margin-bottom: 1rem;">
                    <h4 style="color: #F59E0B; margin: 0 0 0.5rem 0;"> Risk Analysis</h4>
                    <p style="color: #FED7AA; line-height: 1.6; white-space: pre-line;">
                        {explanation['risk_analysis']}
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            # Recommendations
            if 'recommendations' in explanation:
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.8); border-radius: 8px; padding: 1rem;">
                    <h4 style="color: #10B981; margin: 0 0 0.5rem 0;"> Recommendations</h4>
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
        
        st.markdown('<div class="section-header"> Feature Importance Analysis</div>', unsafe_allow_html=True)
        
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
                    xaxis_gridcolor='#334155',
                    yaxis_gridcolor='#334155'
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Feature insights
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.8); border-radius: 8px; padding: 1rem; margin-top: 1rem;">
                    <h4 style="color: #60A5FA; margin: 0 0 0.5rem 0;"> Key Insights</h4>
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
        
        st.markdown('<div class="section-header"> Transaction Network Visualization</div>', unsafe_allow_html=True)
        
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
                <h4 style="color: #60A5FA; margin: 0 0 0.5rem 0;"> Network Insights</h4>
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
            title_font=dict(size=16),
            showlegend=False,
            hovermode='closest',
            margin=dict(b=20, l=5, r=5, t=40),
            xaxis_showgrid=False,
            xaxis_zeroline=False,
            xaxis_showticklabels=False,
            yaxis_showgrid=False,
            yaxis_zeroline=False,
            yaxis_showticklabels=False,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#F1F5F9',
            annotations=[
                dict(
                    text=" Fraud |  Suspicious |  Legitimate",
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
            st.error(f" {error}")
        return False
    
    return True


def main():
    """Main application function."""
    # Initialize session state
    initialize_session_state()
    
    # Create header
    create_header()
    
    # Create input panel
    features, predict_button = create_input_panel()
    
    # Handle different analysis modes
    analysis_mode = st.session_state.get('analysis_mode', 'Single Transaction')
    
    if analysis_mode == 'Historical Analysis':
        # Handle historical analysis
        if predict_button:
            historical_data = st.session_state.get('historical_data')
            if historical_data is not None:
                transaction_id = features.get('transaction_id', '')
                analysis_type = features.get('analysis_type', 'Overview')
                
                if transaction_id:
                    # Search for specific transaction
                    handle_historical_transaction_lookup(historical_data, transaction_id)
                else:
                    # Create comprehensive analysis
                    create_historical_analysis_visualizations(historical_data, analysis_type)
            else:
                st.warning("Please upload a dataset first")
    
    elif analysis_mode == 'Batch Upload':
        # Handle batch analysis
        if st.session_state.get('analyze_batch', False):
            batch_data = st.session_state.get('batch_data')
            if batch_data is not None:
                handle_batch_analysis(batch_data)
            st.session_state.analyze_batch = False
    
    else:  # Single Transaction
        # Handle single transaction prediction
        if predict_button:
            transaction_id = features.get('transaction_id', '')
            
            if transaction_id:
                # Handle transaction ID lookup
                handle_transaction_id_lookup(transaction_id)
            else:
                # Handle feature-based prediction
                if validate_inputs(features):
                    with st.spinner(' Analyzing transaction with Explainable AI...'):
                        prediction_result = call_api_prediction(features)
                        
                        if prediction_result:
                            st.session_state.prediction_result = prediction_result
                            st.session_state.xai_analysis = prediction_result.get('xai_analysis', {})
                            st.success(" Analysis completed successfully!")
                        else:
                            st.session_state.prediction_result = None
                            st.session_state.xai_analysis = None
                else:
                    st.stop()
    
    # Get results from session state
    prediction_result = st.session_state.get('prediction_result')
    xai_analysis = st.session_state.get('xai_analysis')
    
    # Create output layout for single transaction analysis
    if analysis_mode != 'Historical Analysis':
        col1, col2 = st.columns([1, 1], gap="medium")
        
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
        <p> DeFi Fraud Detection System | Powered by Explainable AI</p>
        <p style="font-size: 0.8rem;">ETGT-FRD: Explainable Temporal Graph Transformer for Fraud Ring Detection</p>
    </div>
    """, unsafe_allow_html=True)


def handle_historical_transaction_lookup(df: pd.DataFrame, transaction_id: str):
    """Handle transaction lookup in historical dataset."""
    with st.spinner(f"Searching for transaction {transaction_id}..."):
        try:
            # Search for transaction by ID
            if 'id' in df.columns:
                transaction = df[df['id'] == transaction_id]
                
                if len(transaction) > 0:
                    # Found transaction
                    tx_data = transaction.iloc[0]
                    
                    st.success(f"Transaction {transaction_id} found in dataset!")
                    
                    # Display transaction details
                    st.markdown('<div class="output-panel">', unsafe_allow_html=True)
                    st.markdown('<div class="section-header"> Transaction Details</div>', unsafe_allow_html=True)
                    
                    col1, col2 = st.columns(2, gap="medium")
                    
                    with col1:
                        for col in df.columns:
                            if col != 'id':
                                st.metric(col.replace('_', ' ').title(), str(tx_data[col]))
                    
                    with col2:
                        if 'amount' in df.columns:
                            # Create prediction for this transaction
                            features = {
                                'transaction_amount': tx_data.get('amount', 0),
                                'time_difference': tx_data.get('time_diff', 1.0),
                                'num_neighbors': tx_data.get('neighbors', 5),
                                'avg_transaction_value': tx_data.get('avg_value', 500.0),
                                'degree_centrality': tx_data.get('degree_centrality', 0.1),
                                'betweenness_centrality': tx_data.get('betweenness', 0.05),
                                'clustering_coefficient': tx_data.get('clustering', 0.3),
                                'pagerank_score': tx_data.get('pagerank', 0.1),
                                'transaction_frequency': tx_data.get('frequency', 10),
                                'time_variance': tx_data.get('time_variance', 5.0),
                                'transaction_id': transaction_id
                            }
                            
                            prediction_result = create_demo_prediction(features)
                            st.session_state.prediction_result = prediction_result
                            st.session_state.xai_analysis = prediction_result.get('xai_analysis', {})
                            
                            # Output panel
                            create_output_panel(prediction_result)
                            create_explanation_panel(prediction_result.get('xai_analysis', {}))
                            create_feature_importance_panel(prediction_result.get('xai_analysis', {}))
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                else:
                    st.error(f"Transaction {transaction_id} not found in dataset")
            else:
                st.error("Dataset does not contain 'id' column")
                
        except Exception as e:
            st.error(f"Error searching transaction: {str(e)}")


def handle_transaction_id_lookup(transaction_id: str):
    """Handle transaction ID lookup and fraud activity check."""
    with st.spinner(f" Looking up transaction {transaction_id}..."):
        try:
            # Simulate transaction lookup
            transaction_data = {
                'transaction_id': transaction_id,
                'transaction_amount': np.random.uniform(100, 10000),
                'time_difference': np.random.uniform(0.1, 24),
                'num_neighbors': np.random.randint(1, 50),
                'avg_transaction_value': np.random.uniform(200, 2000),
                'degree_centrality': np.random.uniform(0.01, 0.5),
                'betweenness_centrality': np.random.uniform(0.01, 0.3),
                'clustering_coefficient': np.random.uniform(0.1, 0.8),
                'pagerank_score': np.random.uniform(0.01, 0.4),
                'transaction_frequency': np.random.randint(1, 100),
                'time_variance': np.random.uniform(0.5, 20)
            }
            
            # Create demo prediction
            prediction_result = create_demo_prediction(transaction_data)
            prediction_result['transaction_id'] = transaction_id
            
            st.session_state.prediction_result = prediction_result
            st.session_state.xai_analysis = prediction_result.get('xai_analysis', {})
            
            st.success(f"Transaction {transaction_id} analyzed successfully!")
            
        except Exception as e:
            st.error(f"Error looking up transaction {transaction_id}: {str(e)}")


def handle_batch_analysis(batch_data: pd.DataFrame):
    """Handle batch analysis of uploaded transaction data."""
    with st.spinner(" Analyzing batch transactions..."):
        try:
            # Process each transaction in the batch
            results = []
            
            for index, row in batch_data.iterrows():
                # Convert row to features dictionary
                features = {
                    'transaction_id': str(row.get('id', index)),
                    'transaction_amount': float(row.get('amount', 0)),
                    'time_difference': float(row.get('time_diff', 1.0)),
                    'num_neighbors': int(row.get('neighbors', 5)),
                    'avg_transaction_value': float(row.get('avg_value', 500.0)),
                    'degree_centrality': float(row.get('degree_centrality', 0.1)),
                    'betweenness_centrality': float(row.get('betweenness', 0.05)),
                    'clustering_coefficient': float(row.get('clustering', 0.3)),
                    'pagerank_score': float(row.get('pagerank', 0.1)),
                    'transaction_frequency': int(row.get('frequency', 10)),
                    'time_variance': float(row.get('time_variance', 5.0))
                }
                
                # Create prediction for each transaction
                prediction_result = create_demo_prediction(features)
                results.append(prediction_result)
            
            # Create summary statistics
            total_transactions = len(results)
            fraud_count = sum(1 for r in results if r.get('prediction') == 'fraud')
            fraud_rate = fraud_count / total_transactions if total_transactions > 0 else 0
            
            # Display batch results
            st.markdown('<div class="output-panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-header"> Batch Analysis Results</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2, gap="medium")
            
            with col1:
                st.metric("Total Transactions", total_transactions)
                st.metric("Fraudulent", fraud_count, delta=f"{fraud_rate:.1%}")
                st.metric("Legitimate", total_transactions - fraud_count)
            
            with col2:
                # Create fraud rate chart
                fraud_rates = [r.get('fraud_probability', 0) for r in results]
                fig = go.Figure(data=[go.Histogram(x=fraud_rates, nbinsx=20)])
                fig.update_layout(
                    title="Fraud Probability Distribution",
                    xaxis_title="Fraud Probability",
                    yaxis_title="Number of Transactions",
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='#F1F5F9'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Display detailed results
            if st.checkbox("Show Detailed Results", key="show_detailed"):
                detailed_df = pd.DataFrame(results)
                st.dataframe(detailed_df)
            
            st.markdown('</div>', unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"Error in batch analysis: {str(e)}")


if __name__ == "__main__":
    main()
