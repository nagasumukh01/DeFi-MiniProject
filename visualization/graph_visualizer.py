"""
visualization/graph_visualizer.py
=================================
Advanced graph visualization for fraud detection analysis.

Features
--------
- Interactive fraud graph visualization
- Temporal evolution animations
- Attention heatmap visualization
- Fraud ring detection visualization
- Export capabilities for research papers
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
from typing import Dict, List, Tuple, Optional, Union, Any
from pathlib import Path
import json
from datetime import datetime

import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx, k_hop_subgraph


class FraudGraphVisualizer:
    """
    Advanced visualization for fraud detection graphs.
    """
    
    def __init__(self, style: str = 'plotly', figsize: Tuple[int, int] = (12, 8)):
        self.style = style
        self.figsize = figsize
        self.logger = logging.getLogger(__name__)
        
        # Color schemes
        self.colors = {
            'fraud': '#E84855',
            'legitimate': '#2DCC70',
            'unknown': '#8A9BB5',
            'high_risk': '#FF6B6B',
            'medium_risk': '#FFD93D',
            'low_risk': '#6BCF7F'
        }
    
    def visualize_fraud_graph(
        self,
        data: Data,
        fraud_probs: Optional[torch.Tensor] = None,
        node_labels: Optional[torch.Tensor] = None,
        center_node: Optional[int] = None,
        num_hops: int = 2,
        layout: str = 'spring',
        show_labels: bool = True,
        save_path: Optional[Path] = None
    ) -> Union[go.Figure, plt.Figure]:
        """
        Visualize fraud detection graph.
        
        Parameters
        ----------
        data : Data
            Graph data
        fraud_probs : torch.Tensor, optional
            Fraud probabilities for each node
        node_labels : torch.Tensor, optional
            True labels for nodes
        center_node : int, optional
            Center node for ego graph
        num_hops : int
            Number of hops for ego graph
        layout : str
            Graph layout algorithm
        show_labels : bool
            Whether to show node labels
        save_path : Path, optional
            Path to save visualization
            
        Returns
        -------
        Union[go.Figure, plt.Figure]
            Visualization figure
        """
        # Extract subgraph if center_node specified
        if center_node is not None:
            subset, edge_index, mapping, edge_mask = k_hop_subgraph(
                center_node, num_hops, data.edge_index, relabel_nodes=True
            )
            
            subgraph_data = Data(
                x=data.x[subset],
                edge_index=edge_index,
                edge_attr=data.edge_attr[edge_mask] if data.edge_attr is not None else None,
                y=data.y[subset] if data.y is not None else None,
                time_step=data.time_step[subset] if data.time_step is not None else None
            )
            
            if fraud_probs is not None:
                fraud_probs = fraud_probs[subset]
            if node_labels is not None:
                node_labels = node_labels[subset]
        else:
            subgraph_data = data
        
        # Convert to NetworkX
        G = to_networkx(subgraph_data, to_undirected=True)
        
        # Get node positions
        if layout == 'spring':
            pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
        elif layout == 'circular':
            pos = nx.circular_layout(G)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(G)
        else:
            pos = nx.spring_layout(G)
        
        # Get node colors
        node_colors = self._get_node_colors(G, fraud_probs, node_labels)
        
        # Get node sizes
        node_sizes = self._get_node_sizes(G, fraud_probs)
        
        if self.style == 'plotly':
            return self._create_plotly_graph(
                G, pos, node_colors, node_sizes, show_labels, save_path
            )
        else:
            return self._create_matplotlib_graph(
                G, pos, node_colors, node_sizes, show_labels, save_path
            )
    
    def _get_node_colors(
        self,
        G: nx.Graph,
        fraud_probs: Optional[torch.Tensor] = None,
        node_labels: Optional[torch.Tensor] = None
    ) -> List[str]:
        """Get node colors based on fraud probability or labels."""
        n_nodes = len(G.nodes())
        colors = []
        
        if fraud_probs is not None:
            for i in range(n_nodes):
                prob = fraud_probs[i].item()
                if prob > 0.7:
                    colors.append(self.colors['fraud'])
                elif prob > 0.3:
                    colors.append(self.colors['medium_risk'])
                else:
                    colors.append(self.colors['low_risk'])
        elif node_labels is not None:
            for i in range(n_nodes):
                label = node_labels[i].item()
                if label == 1:
                    colors.append(self.colors['fraud'])
                elif label == 0:
                    colors.append(self.colors['legitimate'])
                else:
                    colors.append(self.colors['unknown'])
        else:
            colors = [self.colors['unknown']] * n_nodes
        
        return colors
    
    def _get_node_sizes(self, G: nx.Graph, fraud_probs: Optional[torch.Tensor] = None) -> List[int]:
        """Get node sizes based on degree or fraud probability."""
        if fraud_probs is not None:
            # Size based on fraud probability
            sizes = [300 + 500 * prob.item() for prob in fraud_probs]
        else:
            # Size based on degree
            degrees = dict(G.degree())
            sizes = [200 + 50 * deg for deg in degrees.values()]
        
        return sizes
    
    def _create_plotly_graph(
        self,
        G: nx.Graph,
        pos: Dict,
        node_colors: List[str],
        node_sizes: List[int],
        show_labels: bool,
        save_path: Optional[Path]
    ) -> go.Figure:
        """Create interactive Plotly graph visualization."""
        # Edge traces
        edge_x = []
        edge_y = []
        
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=0.5, color='#888'),
            hoverinfo='none',
            mode='lines'
        )
        
        # Node traces
        node_x = [pos[node][0] for node in G.nodes()]
        node_y = [pos[node][1] for node in G.nodes()]
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers',
            hoverinfo='text',
            marker=dict(
                showscale=True,
                colorscale='RdYlGn_r',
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
        if show_labels:
            node_text = [f"Node {node}<br>Degree: {G.degree(node)}" 
                        for node in G.nodes()]
            node_trace.text = node_text
        
        # Create figure
        fig = go.Figure(
            data=[edge_trace, node_trace],
            layout=go.Layout(
                title='Fraud Detection Graph Visualization',
                titlefont_size=16,
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20, l=5, r=5, t=40),
                annotations=[
                    dict(
                        text="Node size indicates risk level",
                        showarrow=False,
                        xref="paper", yref="paper",
                        x=0.005, y=-0.002,
                        xanchor='left', yanchor='bottom',
                        font=dict(color="#888", size=12)
                    )
                ],
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                plot_bgcolor='white'
            )
        )
        
        if save_path:
            fig.write_html(str(save_path))
            self.logger.info(f"Plotly graph saved to {save_path}")
        
        return fig
    
    def _create_matplotlib_graph(
        self,
        G: nx.Graph,
        pos: Dict,
        node_colors: List[str],
        node_sizes: List[int],
        show_labels: bool,
        save_path: Optional[Path]
    ) -> plt.Figure:
        """Create matplotlib graph visualization."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Draw edges
        nx.draw_networkx_edges(
            G, pos, ax=ax, edge_color='gray', width=0.5, alpha=0.6
        )
        
        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            node_color=node_colors,
            node_size=node_sizes,
            alpha=0.8,
            edgecolors='black',
            linewidths=0.5
        )
        
        # Draw labels
        if show_labels and len(G.nodes()) <= 50:  # Only show labels for small graphs
            labels = {node: str(node) for node in G.nodes()}
            nx.draw_networkx_labels(G, pos, labels, ax=ax, font_size=8)
        
        # Styling
        ax.set_title('Fraud Detection Graph Visualization', fontsize=16, fontweight='bold')
        ax.axis('off')
        
        # Add legend
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=self.colors['fraud'],
                      markersize=10, label='Fraud'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=self.colors['legitimate'],
                      markersize=10, label='Legitimate'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=self.colors['unknown'],
                      markersize=10, label='Unknown')
        ]
        ax.legend(handles=legend_elements, loc='upper right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Matplotlib graph saved to {save_path}")
        
        return fig
    
    def visualize_temporal_evolution(
        self,
        data: Data,
        fraud_probs: torch.Tensor,
        time_steps: Optional[List[int]] = None,
        save_path: Optional[Path] = None
    ) -> go.Figure:
        """
        Visualize temporal evolution of fraud patterns.
        
        Parameters
        ----------
        data : Data
            Graph data with temporal information
        fraud_probs : torch.Tensor
            Fraud probabilities
        time_steps : List[int], optional
            Specific time steps to visualize
        save_path : Path, optional
            Path to save visualization
            
        Returns
        -------
        go.Figure
            Temporal evolution visualization
        """
        if time_steps is None:
            time_steps = sorted(data.time_step.unique().tolist())[:10]  # First 10 time steps
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[f'Time Step {t}' for t in time_steps[:4]],
            specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
                   [{'type': 'scatter'}, {'type': 'scatter'}]]
        )
        
        for i, t in enumerate(time_steps[:4]):
            row = i // 2 + 1
            col = i % 2 + 1
            
            # Get nodes for this time step
            mask = data.time_step == t
            step_nodes = torch.where(mask)[0]
            
            if len(step_nodes) == 0:
                continue
            
            # Get fraud probabilities for this time step
            step_probs = fraud_probs[mask]
            
            # Create histogram
            fig.add_trace(
                go.Histogram(
                    x=step_probs.numpy(),
                    nbinsx=20,
                    name=f'Time {t}',
                    opacity=0.7,
                    marker_color=self.colors['fraud']
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title='Temporal Evolution of Fraud Probabilities',
            height=600,
            showlegend=False
        )
        
        if save_path:
            fig.write_html(str(save_path))
            self.logger.info(f"Temporal evolution saved to {save_path}")
        
        return fig
    
    def visualize_attention_heatmap(
        self,
        attention_maps: List[Dict],
        edge_index: torch.Tensor,
        save_path: Optional[Path] = None
    ) -> go.Figure:
        """
        Visualize attention weights as heatmap.
        
        Parameters
        ----------
        attention_maps : List[Dict]
            Attention maps from model
        edge_index : torch.Tensor
            Graph edge indices
        save_path : Path, optional
            Path to save visualization
            
        Returns
        -------
        go.Figure
            Attention heatmap
        """
        if not attention_maps:
            self.logger.warning("No attention maps provided")
            return go.Figure()
        
        # Create subplots for each layer
        n_layers = min(len(attention_maps), 4)  # Limit to 4 layers
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[f'Layer {i} Attention' for i in range(n_layers)]
        )
        
        for i, layer_data in enumerate(attention_maps[:n_layers]):
            if i >= 4:
                break
                
            row = i // 2 + 1
            col = i % 2 + 1
            
            weights = layer_data['weights'].cpu().numpy()  # (E, num_heads)
            
            # Take mean across heads for visualization
            mean_weights = weights.mean(axis=1)
            
            # Create heatmap (simplified - showing first 100 edges)
            n_edges = min(100, len(mean_weights))
            
            fig.add_trace(
                go.Heatmap(
                    z=weights[:n_edges].T,
                    colorscale='Viridis',
                    name=f'Layer {i}',
                    showscale=(i == 0)  # Only show colorbar for first subplot
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title='Attention Weights Heatmap',
            height=600
        )
        
        if save_path:
            fig.write_html(str(save_path))
            self.logger.info(f"Attention heatmap saved to {save_path}")
        
        return fig
    
    def visualize_fraud_ring(
        self,
        fraud_ring_data: Dict,
        center_node: int,
        save_path: Optional[Path] = None
    ) -> go.Figure:
        """
        Visualize detected fraud ring.
        
        Parameters
        ----------
        fraud_ring_data : Dict
            Fraud ring detection results
        center_node : int
            Center node of fraud ring
        save_path : Path, optional
            Path to save visualization
            
        Returns
        -------
        go.Figure
            Fraud ring visualization
        """
        # Extract fraud ring information
        ring_nodes = fraud_ring_data.get('ring_nodes', [])
        ring_edges = fraud_ring_data.get('ring_edges', [])
        node_importance = fraud_ring_data.get('node_importance', {})
        
        # Create NetworkX graph
        G = nx.Graph()
        
        # Add nodes with importance scores
        for node in ring_nodes:
            importance = node_importance.get(node, 0.5)
            G.add_node(node, importance=importance)
        
        # Add edges
        G.add_edges_from(ring_edges)
        
        # Layout
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        
        # Node colors based on importance
        node_colors = []
        node_sizes = []
        
        for node in G.nodes():
            importance = G.nodes[node]['importance']
            if importance > 0.7:
                node_colors.append(self.colors['fraud'])
            elif importance > 0.3:
                node_colors.append(self.colors['medium_risk'])
            else:
                node_colors.append(self.colors['low_risk'])
            
            node_sizes.append(300 + 500 * importance)
        
        # Create visualization
        fig = self._create_plotly_graph(
            G, pos, node_colors, node_sizes, show_labels=True, save_path=None
        )
        
        fig.update_layout(
            title=f'Fraud Ring Detection (Center: Node {center_node})',
            annotations=[
                dict(
                    text=f"Ring Size: {len(ring_nodes)} nodes",
                    showarrow=False,
                    xref="paper", yref="paper",
                    x=0.005, y=-0.002,
                    font=dict(color="#888", size=12)
                )
            ]
        )
        
        if save_path:
            fig.write_html(str(save_path))
            self.logger.info(f"Fraud ring visualization saved to {save_path}")
        
        return fig
    
    def create_research_paper_figure(
        self,
        data: Data,
        fraud_probs: torch.Tensor,
        save_path: Path,
        figure_type: str = 'combined'
    ) -> plt.Figure:
        """
        Create publication-ready figure for research paper.
        
        Parameters
        ----------
        data : Data
            Graph data
        fraud_probs : torch.Tensor
            Fraud probabilities
        save_path : Path
            Path to save figure
        figure_type : str
            Type of figure ('combined', 'graph_only', 'metrics_only')
            
        Returns
        -------
        plt.Figure
            Publication-ready figure
        """
        plt.style.use('seaborn-v0_8-paper')
        
        if figure_type == 'combined':
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # 1. Graph visualization
            ax1 = axes[0, 0]
            self._draw_matplotlib_subgraph(ax1, data, fraud_probs, title='(a) Fraud Graph')
            
            # 2. Probability distribution
            ax2 = axes[0, 1]
            self._draw_probability_distribution(ax2, fraud_probs, title='(b) Fraud Probability Distribution')
            
            # 3. Temporal analysis
            ax3 = axes[1, 0]
            self._draw_temporal_analysis(ax3, data, fraud_probs, title='(c) Temporal Patterns')
            
            # 4. Performance metrics
            ax4 = axes[1, 1]
            self._draw_performance_metrics(ax4, fraud_probs, data.y, title='(d) Model Performance')
            
        elif figure_type == 'graph_only':
            fig, ax = plt.subplots(1, 1, figsize=(8, 6))
            self._draw_matplotlib_subgraph(ax, data, fraud_probs, title='')
            
        elif figure_type == 'metrics_only':
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Probability distribution
            self._draw_probability_distribution(axes[0], fraud_probs, title='(a) Probability Distribution')
            
            # Temporal analysis
            self._draw_temporal_analysis(axes[1], data, fraud_probs, title='(b) Temporal Patterns')
            
            # Performance metrics
            self._draw_performance_metrics(axes[2], fraud_probs, data.y, title='(c) Model Performance')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"Research paper figure saved to {save_path}")
        
        return fig
    
    def _draw_matplotlib_subgraph(self, ax, data: Data, fraud_probs: torch.Tensor, title: str):
        """Draw matplotlib subgraph."""
        # Take a small subgraph for visualization
        center_node = 0
        subset, edge_index, mapping, edge_mask = k_hop_subgraph(
            center_node, 2, data.edge_index, relabel_nodes=True
        )
        
        subgraph_data = Data(
            x=data.x[subset],
            edge_index=edge_index,
            y=data.y[subset]
        )
        
        G = to_networkx(subgraph_data, to_undirected=True)
        pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
        
        # Node colors
        subset_probs = fraud_probs[subset]
        node_colors = [self.colors['fraud'] if p > 0.5 else self.colors['legitimate'] 
                      for p in subset_probs]
        
        # Draw
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color='gray', width=0.5, alpha=0.6)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, 
                              node_size=300, alpha=0.8)
        
        ax.set_title(title, fontweight='bold')
        ax.axis('off')
    
    def _draw_probability_distribution(self, ax, fraud_probs: torch.Tensor, title: str):
        """Draw probability distribution."""
        ax.hist(fraud_probs.numpy(), bins=30, alpha=0.7, color=self.colors['fraud'], edgecolor='black')
        ax.axvline(x=0.5, color='red', linestyle='--', label='Threshold')
        ax.set_xlabel('Fraud Probability')
        ax.set_ylabel('Count')
        ax.set_title(title, fontweight='bold')
        ax.legend()
    
    def _draw_temporal_analysis(self, ax, data: Data, fraud_probs: torch.Tensor, title: str):
        """Draw temporal analysis."""
        time_steps = data.time_step.unique().sorted()
        mean_probs = []
        
        for t in time_steps:
            mask = data.time_step == t
            if mask.sum() > 0:
                step_probs = fraud_probs[mask]
                mean_probs.append(step_probs.mean().item())
            else:
                mean_probs.append(0.0)
        
        ax.plot(time_steps.numpy(), mean_probs, marker='o', color=self.colors['fraud'])
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Mean Fraud Probability')
        ax.set_title(title, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    def _draw_performance_metrics(self, ax, fraud_probs: torch.Tensor, labels: torch.Tensor, title: str):
        """Draw performance metrics."""
        from sklearn.metrics import roc_curve, auc
        
        # Filter known labels
        known_mask = labels >= 0
        if known_mask.sum() == 0:
            ax.text(0.5, 0.5, 'No labeled data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, fontweight='bold')
            return
        
        y_true = labels[known_mask].numpy()
        y_score = fraud_probs[known_mask].numpy()
        
        # ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        
        ax.plot(fpr, tpr, color=self.colors['fraud'], lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='gray', linestyle='--')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(title, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)


if __name__ == "__main__":
    # Quick test
    import torch_geometric.data as gd
    
    # Create dummy data
    num_nodes = 50
    x = torch.randn(num_nodes, 165)
    edge_index = torch.randint(0, num_nodes, (2, 100))
    y = torch.randint(0, 2, (num_nodes,))
    time_step = torch.randint(0, 10, (num_nodes,))
    
    data = gd.Data(x=x, edge_index=edge_index, y=y, time_step=time_step)
    fraud_probs = torch.rand(num_nodes)
    
    # Create visualizer
    visualizer = FraudGraphVisualizer()
    
    # Test graph visualization
    fig = visualizer.visualize_fraud_graph(data, fraud_probs, center_node=0)
    print("Graph visualization test completed")
    
    # Test research paper figure
    fig = visualizer.create_research_paper_figure(
        data, fraud_probs, Path("test_figure.png"), figure_type='combined'
    )
    print("Research paper figure test completed")
    
    print("Graph visualizer test completed successfully!")
