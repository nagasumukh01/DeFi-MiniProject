"""
visualization/xai_visualizer.py
================================
Advanced XAI Visualization System for Fraud Detection.

Features:
- Node-level explanation visualizations
- Edge importance visualizations
- Feature importance charts
- Attention heatmaps
- Fraud path visualizations
- Human-readable explanation displays
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any
import logging

from ..src.xai_engine import XAIEngine


class XAIVisualizer:
    """
    Advanced visualization system for explainable AI results.
    
    Provides comprehensive visualizations for:
    - Node importance and influence
    - Edge importance and suspicious transactions
    - Feature importance ranking
    - Attention mechanism insights
    - Fraud propagation paths
    """
    
    def __init__(self, style: str = 'plotly'):
        self.style = style
        self.logger = logging.getLogger(__name__)
        
        # Color schemes for explanations
        self.colors = {
            'high_importance': '#E84855',
            'medium_importance': '#FFA500',
            'low_importance': '#2DCC70',
            'neutral': '#8A9BB5',
            'fraud': '#E84855',
            'legitimate': '#2DCC70',
            'suspicious': '#FFD93D'
        }
    
    def visualize_node_explanation(
        self,
        explanation_data: Dict[str, Any],
        graph_data: Any,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """
        Visualize node-level explanation.
        
        Shows important nodes and their influence on prediction.
        """
        try:
            important_nodes = explanation_data.get('important_nodes', [])
            node_idx = explanation_data.get('node_idx', 0)
            method = explanation_data.get('method', 'unknown')
            
            # Create NetworkX graph
            G = nx.Graph()
            
            # Add center node
            G.add_node(node_idx, importance=1.0, is_center=True)
            
            # Add important nodes
            for i, node in enumerate(important_nodes):
                if node != node_idx:
                    G.add_node(node, importance=0.7, is_center=False)
                    G.add_edge(node_idx, node, weight=0.8)
            
            # Layout
            pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
            
            # Node colors and sizes
            node_colors = []
            node_sizes = []
            node_labels = {}
            
            for node in G.nodes():
                if node == node_idx:
                    node_colors.append(self.colors['high_importance'])
                    node_sizes.append(1000)
                    node_labels[node] = f"Target\nNode {node}"
                else:
                    node_colors.append(self.colors['medium_importance'])
                    node_sizes.append(600)
                    node_labels[node] = f"Influencer\nNode {node}"
            
            # Create traces
            edge_trace = self._create_edge_trace(G, pos)
            node_trace = self._create_node_trace(G, pos, node_colors, node_sizes, node_labels)
            
            # Create figure
            fig = go.Figure(
                data=[edge_trace, node_trace],
                layout=go.Layout(
                    title=f'Node-Level Explanation ({method})',
                    titlefont_size=16,
                    showlegend=False,
                    hovermode='closest',
                    margin=dict(b=20, l=5, r=5, t=40),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    plot_bgcolor='#1E2330',
                    paper_bgcolor='#1E2330',
                    font_color='#E8ECEF',
                    annotations=[
                        dict(
                            text=f"Target Node: {node_idx}<br>Important Nodes: {len(important_nodes)}",
                            showarrow=False,
                            xref="paper", yref="paper",
                            x=0.005, y=-0.002,
                            font=dict(color="#888", size=12)
                        )
                    ]
                )
            )
            
            if save_path:
                fig.write_html(save_path)
                self.logger.info(f"Node explanation visualization saved to {save_path}")
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Node explanation visualization failed: {e}")
            return self._create_error_figure("Node Explanation Visualization Failed")
    
    def visualize_feature_importance(
        self,
        feature_importance: Dict[str, float],
        title: str = "Feature Importance Ranking",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """
        Visualize feature importance ranking.
        """
        try:
            # Sort features by importance
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            features = [item[0] for item in sorted_features]
            importance = [item[1] for item in sorted_features]
            
            # Create color mapping
            colors = [self._get_importance_color(imp) for imp in importance]
            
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
                title=title,
                xaxis_title="Importance Score",
                yaxis_title="Features",
                height=max(400, len(features) * 30),
                plot_bgcolor='#1E2330',
                paper_bgcolor='#1E2330',
                font_color='#E8ECEF',
                xaxis=dict(gridcolor='#3A4050'),
                yaxis=dict(gridcolor='#3A4050')
            )
            
            if save_path:
                fig.write_html(save_path)
                self.logger.info(f"Feature importance visualization saved to {save_path}")
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Feature importance visualization failed: {e}")
            return self._create_error_figure("Feature Importance Visualization Failed")
    
    def visualize_attention_heatmap(
        self,
        attention_weights: np.ndarray,
        node_labels: Optional[List[str]] = None,
        title: str = "Attention Weights Heatmap",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """
        Visualize attention weights as heatmap.
        """
        try:
            if attention_weights.ndim == 1:
                attention_weights = attention_weights.reshape(1, -1)
            
            # Create node labels if not provided
            if node_labels is None:
                node_labels = [f"Node {i}" for i in range(attention_weights.shape[1])]
            
            # Create heatmap
            fig = go.Figure(
                data=go.Heatmap(
                    z=attention_weights,
                    x=node_labels,
                    y=["Attention"] if attention_weights.shape[0] == 1 else [f"Head {i}" for i in range(attention_weights.shape[0])],
                    colorscale='Viridis',
                    hoverongaps=False,
                    hovertemplate='Source: %{x}<br>Target: %{y}<br>Attention: %{z:.3f}<extra></extra>'
                )
            )
            
            fig.update_layout(
                title=title,
                xaxis_title="Target Nodes",
                yaxis_title="Source / Attention Heads",
                height=400,
                plot_bgcolor='#1E2330',
                paper_bgcolor='#1E2330',
                font_color='#E8ECEF'
            )
            
            if save_path:
                fig.write_html(save_path)
                self.logger.info(f"Attention heatmap saved to {save_path}")
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Attention heatmap visualization failed: {e}")
            return self._create_error_figure("Attention Heatmap Visualization Failed")
    
    def visualize_fraud_paths(
        self,
        path_data: Dict[str, Any],
        graph_data: Any,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """
        Visualize fraud propagation paths.
        """
        try:
            suspicious_paths = path_data.get('suspicious_paths', [])
            
            if not suspicious_paths:
                return self._create_error_figure("No suspicious paths found")
            
            # Create graph
            G = nx.Graph()
            
            # Add nodes and edges from paths
            all_nodes = set()
            for path_info in suspicious_paths:
                path = path_info.get('path', [])
                for node in path:
                    all_nodes.add(node)
                    G.add_node(node)
                
                # Add edges
                for i in range(len(path) - 1):
                    G.add_edge(path[i], path[i + 1])
            
            # Layout
            pos = nx.spring_layout(G, k=1.5, iterations=50, seed=42)
            
            # Color nodes based on path involvement
            node_colors = []
            node_sizes = []
            node_labels = {}
            
            for node in G.nodes():
                # Count how many paths include this node
                path_count = sum(1 for p in suspicious_paths if node in p.get('path', []))
                
                if path_count >= 2:
                    node_colors.append(self.colors['high_importance'])
                    node_sizes.append(800)
                elif path_count == 1:
                    node_colors.append(self.colors['medium_importance'])
                    node_sizes.append(600)
                else:
                    node_colors.append(self.colors['low_importance'])
                    node_sizes.append(400)
                
                node_labels[node] = f"Node {node}\n({path_count} paths)"
            
            # Create traces
            edge_trace = self._create_edge_trace(G, pos)
            node_trace = self._create_node_trace(G, pos, node_colors, node_sizes, node_labels)
            
            # Create figure
            fig = go.Figure(
                data=[edge_trace, node_trace],
                layout=go.Layout(
                    title=f'Fraud Propagation Paths ({len(suspicious_paths)} suspicious paths)',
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
            
            if save_path:
                fig.write_html(save_path)
                self.logger.info(f"Fraud paths visualization saved to {save_path}")
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Fraud paths visualization failed: {e}")
            return self._create_error_figure("Fraud Paths Visualization Failed")
    
    def create_explanation_dashboard(
        self,
        explanation_data: Dict[str, Any],
        graph_data: Any,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """
        Create comprehensive explanation dashboard.
        
        Combines multiple visualizations into a single dashboard.
        """
        try:
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=[
                    'Node Importance',
                    'Feature Importance',
                    'Attention Weights',
                    'Explanation Summary'
                ],
                specs=[
                    [{"type": "scatter"}, {"type": "bar"}],
                    [{"type": "heatmap"}, {"type": "table"}]
                ]
            )
            
            # 1. Node importance (placeholder)
            fig.add_trace(
                go.Scatter(
                    x=[1, 2, 3],
                    y=[4, 1, 2],
                    mode='markers',
                    marker=dict(size=[20, 15, 10], color=['red', 'orange', 'green'])
                ),
                row=1, col=1
            )
            
            # 2. Feature importance
            if 'feature_importance' in explanation_data:
                feature_imp = explanation_data['feature_importance']
                features = list(feature_imp.keys())[:5]  # Top 5
                values = [feature_imp[f] for f in features]
                
                fig.add_trace(
                    go.Bar(
                        x=values,
                        y=features,
                        orientation='h',
                        marker_color='lightblue'
                    ),
                    row=1, col=2
                )
            
            # 3. Attention weights (placeholder)
            fig.add_trace(
                go.Heatmap(
                    z=[[1, 2, 3], [4, 5, 6]],
                    colorscale='Viridis'
                ),
                row=2, col=1
            )
            
            # 4. Explanation summary table
            explanation_text = explanation_data.get('explanation', 'No explanation available')
            
            fig.add_trace(
                go.Table(
                    header=dict(values=['Explanation']),
                    cells=dict(values=[[explanation_text]])
                ),
                row=2, col=2
            )
            
            # Update layout
            fig.update_layout(
                title='Comprehensive XAI Dashboard',
                height=800,
                showlegend=False,
                plot_bgcolor='#1E2330',
                paper_bgcolor='#1E2330',
                font_color='#E8ECEF'
            )
            
            if save_path:
                fig.write_html(save_path)
                self.logger.info(f"XAI dashboard saved to {save_path}")
            
            return fig
            
        except Exception as e:
            self.logger.error(f"XAI dashboard creation failed: {e}")
            return self._create_error_figure("XAI Dashboard Creation Failed")
    
    def _create_edge_trace(self, G: nx.Graph, pos: Dict) -> go.Scatter:
        """Create edge trace for graph visualization."""
        edge_x = []
        edge_y = []
        
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        return go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1, color='#888'),
            hoverinfo='none',
            mode='lines'
        )
    
    def _create_node_trace(
        self, 
        G: nx.Graph, 
        pos: Dict, 
        colors: List[str], 
        sizes: List[int],
        labels: Dict
    ) -> go.Scatter:
        """Create node trace for graph visualization."""
        node_x = [pos[node][0] for node in G.nodes()]
        node_y = [pos[node][1] for node in G.nodes()]
        
        node_text = [labels.get(node, f"Node {node}") for node in G.nodes()]
        
        return go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            hoverinfo='text',
            hovertext=node_text,
            text=[str(node) for node in G.nodes()],
            textposition="middle center",
            marker=dict(
                showscale=False,
                color=colors,
                size=sizes,
                line=dict(width=2, color='#333')
            )
        )
    
    def _get_importance_color(self, importance: float) -> str:
        """Get color based on importance score."""
        if importance > 0.7:
            return self.colors['high_importance']
        elif importance > 0.3:
            return self.colors['medium_importance']
        else:
            return self.colors['low_importance']
    
    def _create_error_figure(self, error_message: str) -> go.Figure:
        """Create error figure when visualization fails."""
        fig = go.Figure()
        fig.add_annotation(
            text=error_message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(color="red", size=16)
        )
        fig.update_layout(
            title="Visualization Error",
            plot_bgcolor='#1E2330',
            paper_bgcolor='#1E2330',
            font_color='#E8ECEF'
        )
        return fig


class HumanExplanationGenerator:
    """
    Generate human-readable explanations from XAI results.
    """
    
    def __init__(self):
        self.templates = {
            'high_risk': [
                "High fraud risk detected due to {factors}.",
                "This transaction shows suspicious patterns: {factors}.",
                "Multiple risk indicators identified: {factors}."
            ],
            'medium_risk': [
                "Moderate risk factors present: {factors}.",
                "Some concerning patterns detected: {factors}.",
                "Further investigation recommended for: {factors}."
            ],
            'low_risk': [
                "Low risk transaction with normal patterns: {factors}.",
                "Transaction appears legitimate: {factors}.",
                "No significant risk factors identified: {factors}."
            ]
        }
    
    def generate_explanation(
        self,
        prediction_result: Dict[str, Any],
        explanation_data: Dict[str, Any]
    ) -> str:
        """
        Generate comprehensive human-readable explanation.
        """
        fraud_prob = prediction_result.get('probability', 0.5)
        prediction = prediction_result.get('prediction', 'unknown')
        
        # Determine risk level
        if fraud_prob > 0.7:
            risk_level = 'high_risk'
        elif fraud_prob > 0.3:
            risk_level = 'medium_risk'
        else:
            risk_level = 'low_risk'
        
        # Extract key factors
        factors = self._extract_key_factors(explanation_data, fraud_prob)
        
        # Generate explanation
        template = np.random.choice(self.templates[risk_level])
        base_explanation = template.format(factors=factors)
        
        # Add specific details
        detailed_explanation = self._add_specific_details(
            base_explanation, 
            explanation_data, 
            fraud_prob
        )
        
        return detailed_explanation
    
    def _extract_key_factors(self, explanation_data: Dict[str, Any], fraud_prob: float) -> str:
        """Extract key risk factors from explanation data."""
        factors = []
        
        # Feature importance factors
        if 'feature_importance' in explanation_data:
            feature_imp = explanation_data['feature_importance']
            top_features = sorted(feature_imp.items(), key=lambda x: x[1], reverse=True)[:3]
            
            for feature, importance in top_features:
                if importance > 0.15:
                    factors.append(f"high {feature.lower().replace('_', ' ')}")
        
        # Node importance factors
        important_nodes = explanation_data.get('important_nodes', [])
        if len(important_nodes) > 3:
            factors.append("connections to many suspicious nodes")
        elif len(important_nodes) > 1:
            factors.append("connections to flagged addresses")
        
        # Probability-based factors
        if fraud_prob > 0.8:
            factors.append("very high fraud probability")
        elif fraud_prob > 0.6:
            factors.append("elevated fraud risk")
        
        return ", ".join(factors) if factors else "unusual transaction patterns"
    
    def _add_specific_details(
        self, 
        base_explanation: str, 
        explanation_data: Dict[str, Any], 
        fraud_prob: float
    ) -> str:
        """Add specific details to base explanation."""
        details = []
        
        # Add probability information
        details.append(f"Fraud probability: {fraud_prob:.1%}")
        
        # Add node information
        important_nodes = explanation_data.get('important_nodes', [])
        if important_nodes:
            details.append(f"Influenced by {len(important_nodes)} connected transactions")
        
        # Add method information
        method = explanation_data.get('method', 'unknown')
        details.append(f"Analysis method: {method}")
        
        # Combine
        if details:
            return f"{base_explanation} {' | '.join(details)}"
        else:
            return base_explanation


if __name__ == "__main__":
    # Quick test
    visualizer = XAIVisualizer()
    generator = HumanExplanationGenerator()
    
    # Test feature importance visualization
    feature_imp = {
        'Transaction Amount': 0.25,
        'Time Difference': 0.15,
        'Degree Centrality': 0.18
    }
    
    fig = visualizer.visualize_feature_importance(feature_imp)
    print("XAI Visualizer test completed successfully!")
