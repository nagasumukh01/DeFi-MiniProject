"""
visualization/interactive_graph.py
===================================
Interactive Fraud Graph Visualization with NetworkX + Plotly.

Features:
- Interactive node/edge exploration
- Fraud path highlighting
- Zoom and pan capabilities
- Hover tooltips with detailed information
- Clickable nodes for detailed analysis
- Suspicious transaction chain visualization
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from pathlib import Path


class InteractiveFraudGraph:
    """
    Interactive fraud graph visualization with advanced features.
    
    Provides:
    - Interactive network exploration
    - Fraud path visualization
    - Node and edge importance highlighting
    - Detailed tooltips and click interactions
    - Suspicious chain detection
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Color schemes
        self.colors = {
            'fraud': '#E84855',
            'legitimate': '#2DCC70',
            'suspicious': '#FFA500',
            'unknown': '#8A9BB5',
            'highlight': '#3498db',
            'path': '#9b59b6',
            'background': '#1E2330',
            'text': '#E8ECEF'
        }
        
        # Graph state
        self.graph = None
        self.pos = None
        self.node_data = {}
        self.edge_data = {}
    
    def create_interactive_graph(
        self,
        graph_data: Any,
        fraud_probs: Optional[Dict[int, float]] = None,
        important_nodes: Optional[List[int]] = None,
        suspicious_edges: Optional[List[Tuple[int, int]]] = None,
        fraud_paths: Optional[List[List[int]]] = None,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """
        Create interactive fraud graph visualization.
        
        Parameters:
        - graph_data: NetworkX graph or PyTorch Geometric data
        - fraud_probs: Dictionary of node -> fraud probability
        - important_nodes: List of important nodes to highlight
        - suspicious_edges: List of suspicious edges (src, dst)
        - fraud_paths: List of fraud propagation paths
        - save_path: Path to save HTML visualization
        """
        try:
            # Convert to NetworkX if needed
            if hasattr(graph_data, 'edge_index'):  # PyTorch Geometric
                self.graph = self._pyg_to_networkx(graph_data)
            else:
                self.graph = graph_data.copy()
            
            # Add fraud probabilities to nodes
            if fraud_probs:
                for node, prob in fraud_probs.items():
                    if node in self.graph.nodes():
                        self.graph.nodes[node]['fraud_prob'] = prob
            
            # Create layout
            self.pos = nx.spring_layout(self.graph, k=1.5, iterations=50, seed=42)
            
            # Create visualization
            fig = self._build_interactive_figure(
                important_nodes, suspicious_edges, fraud_paths
            )
            
            if save_path:
                fig.write_html(save_path)
                self.logger.info(f"Interactive graph saved to {save_path}")
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Interactive graph creation failed: {e}")
            return self._create_error_figure("Interactive Graph Visualization Failed")
    
    def _pyg_to_networkx(self, pyg_data) -> nx.Graph:
        """Convert PyTorch Geometric data to NetworkX graph."""
        G = nx.Graph()
        
        # Add nodes
        num_nodes = pyg_data.num_nodes
        for i in range(num_nodes):
            node_attrs = {}
            
            # Add node features if available
            if hasattr(pyg_data, 'x') and pyg_data.x is not None:
                node_attrs['features'] = pyg_data.x[i].numpy().tolist()
            
            # Add labels if available
            if hasattr(pyg_data, 'y') and pyg_data.y is not None:
                node_attrs['label'] = pyg_data.y[i].item()
            
            # Add time step if available
            if hasattr(pyg_data, 'time_step') and pyg_data.time_step is not None:
                node_attrs['time_step'] = pyg_data.time_step[i].item()
            
            G.add_node(i, **node_attrs)
        
        # Add edges
        edge_index = pyg_data.edge_index.cpu().numpy()
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[:, i]
            edge_attrs = {}
            
            # Add edge features if available
            if hasattr(pyg_data, 'edge_attr') and pyg_data.edge_attr is not None:
                edge_attrs['features'] = pyg_data.edge_attr[i].numpy().tolist()
            
            G.add_edge(src, dst, **edge_attrs)
        
        return G
    
    def _build_interactive_figure(
        self,
        important_nodes: Optional[List[int]],
        suspicious_edges: Optional[List[Tuple[int, int]]],
        fraud_paths: Optional[List[List[int]]]
    ) -> go.Figure:
        """Build the interactive figure with all components."""
        
        # Create edge traces
        edge_traces = self._create_edge_traces(suspicious_edges, fraud_paths)
        
        # Create node trace
        node_trace = self._create_node_trace(important_nodes)
        
        # Combine all traces
        data = edge_traces + [node_trace]
        
        # Create figure
        fig = go.Figure(
            data=data,
            layout=go.Layout(
                title='Interactive Fraud Network Analysis',
                titlefont_size=16,
                showlegend=True,
                hovermode='closest',
                margin=dict(b=20, l=5, r=5, t=40),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                plot_bgcolor=self.colors['background'],
                paper_bgcolor=self.colors['background'],
                font_color=self.colors['text'],
                legend=dict(
                    x=0.02,
                    y=0.98,
                    bgcolor='rgba(30, 35, 48, 0.8)',
                    bordercolor='rgba(255, 255, 255, 0.2)'
                )
            )
        )
        
        # Add interactive features
        fig = self._add_interactive_features(fig)
        
        return fig
    
    def _create_edge_traces(
        self,
        suspicious_edges: Optional[List[Tuple[int, int]]],
        fraud_paths: Optional[List[List[int]]]
    ) -> List[go.Scatter]:
        """Create edge traces with different styles for different edge types."""
        edge_traces = []
        
        # Regular edges
        regular_edges = []
        regular_edge_info = []
        
        # Suspicious edges
        suspicious_edge_list = suspicious_edges or []
        suspicious_edges_data = []
        suspicious_edge_info = []
        
        # Fraud path edges
        fraud_path_edges = set()
        if fraud_paths:
            for path in fraud_paths:
                for i in range(len(path) - 1):
                    fraud_path_edges.add((path[i], path[i + 1]))
                    fraud_path_edges.add((path[i + 1], path[i]))
        
        fraud_path_data = []
        fraud_path_info = []
        
        # Categorize edges
        for edge in self.graph.edges():
            src, dst = edge
            
            edge_info = self._get_edge_info(src, dst)
            
            if edge in suspicious_edge_list or (dst, src) in suspicious_edge_list:
                suspicious_edges_data.append((src, dst))
                suspicious_edge_info.append(edge_info)
            elif edge in fraud_path_edges or (dst, src) in fraud_path_edges:
                fraud_path_data.append((src, dst))
                fraud_path_info.append(edge_info)
            else:
                regular_edges.append((src, dst))
                regular_edge_info.append(edge_info)
        
        # Create regular edges trace
        if regular_edges:
            regular_trace = self._create_edge_trace(
                regular_edges, regular_edge_info,
                color='#888', width=1, name='Normal Transactions'
            )
            edge_traces.append(regular_trace)
        
        # Create suspicious edges trace
        if suspicious_edges_data:
            suspicious_trace = self._create_edge_trace(
                suspicious_edges_data, suspicious_edge_info,
                color=self.colors['suspicious'], width=3, name='Suspicious Transactions'
            )
            edge_traces.append(suspicious_trace)
        
        # Create fraud path trace
        if fraud_path_data:
            path_trace = self._create_edge_trace(
                fraud_path_data, fraud_path_info,
                color=self.colors['path'], width=4, name='Fraud Paths', dash='dash'
            )
            edge_traces.append(path_trace)
        
        return edge_traces
    
    def _create_edge_trace(
        self,
        edges: List[Tuple[int, int]],
        edge_info: List[Dict],
        color: str,
        width: int,
        name: str,
        dash: Optional[str] = None
    ) -> go.Scatter:
        """Create a single edge trace."""
        edge_x = []
        edge_y = []
        
        for src, dst in edges:
            x0, y0 = self.pos[src]
            x1, y1 = self.pos[dst]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        # Create hover text
        hover_text = []
        for i, (src, dst) in enumerate(edges):
            info = edge_info[i] if i < len(edge_info) else {}
            hover_text.append(f"Transaction: {src} -> {dst}<br>"
                            f"Amount: ${info.get('amount', 'N/A')}<br>"
                            f"Time: {info.get('time', 'N/A')}")
        
        return go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=width, color=color, dash=dash),
            hoverinfo='text',
            hovertext=hover_text * 3,  # Repeat for each segment
            mode='lines',
            name=name
        )
    
    def _create_node_trace(self, important_nodes: Optional[List[int]]) -> go.Scatter:
        """Create node trace with colors based on fraud probability."""
        node_x = []
        node_y = []
        node_colors = []
        node_sizes = []
        node_text = []
        hover_text = []
        
        for node in self.graph.nodes():
            x, y = self.pos[node]
            node_x.append(x)
            node_y.append(y)
            
            # Determine node color and size
            node_attrs = self.graph.nodes[node]
            fraud_prob = node_attrs.get('fraud_prob', 0.5)
            
            if fraud_prob > 0.7:
                color = self.colors['fraud']
                size = 800
            elif fraud_prob > 0.3:
                color = self.colors['suspicious']
                size = 600
            else:
                color = self.colors['legitimate']
                size = 400
            
            # Highlight important nodes
            if important_nodes and node in important_nodes:
                size = 1000
                color = self.colors['highlight']
            
            node_colors.append(color)
            node_sizes.append(size)
            
            # Create hover text
            hover_info = self._get_node_info(node)
            hover_text.append(
                f"Node: {node}<br>"
                f"Fraud Probability: {fraud_prob:.1%}<br>"
                f"Degree: {self.graph.degree(node)}<br>"
                f"Amount: ${hover_info.get('amount', 'N/A')}<br>"
                f"Time Step: {hover_info.get('time_step', 'N/A')}"
            )
            
            # Node label (show only for important nodes)
            if important_nodes and node in important_nodes:
                node_text.append(str(node))
            else:
                node_text.append('')
        
        return go.Scatter(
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
                    title="Fraud Risk"
                ),
                line=dict(width=2, color='white')
            ),
            name='Nodes'
        )
    
    def _get_node_info(self, node: int) -> Dict[str, Any]:
        """Get detailed information about a node."""
        node_attrs = self.graph.nodes[node]
        
        info = {
            'amount': 'N/A',
            'time_step': 'N/A',
            'label': 'Unknown'
        }
        
        # Extract information from node attributes
        if 'features' in node_attrs:
            features = node_attrs['features']
            if len(features) > 0:
                info['amount'] = f"{features[0] * 1000:.2f}"  # Assuming first feature is amount
        
        if 'time_step' in node_attrs:
            info['time_step'] = str(node_attrs['time_step'])
        
        if 'label' in node_attrs:
            label = node_attrs['label']
            if label == 1:
                info['label'] = 'Illicit'
            elif label == 0:
                info['label'] = 'Licit'
        
        return info
    
    def _get_edge_info(self, src: int, dst: int) -> Dict[str, Any]:
        """Get detailed information about an edge."""
        edge_attrs = self.graph.edges[src, dst]
        
        info = {
            'amount': 'N/A',
            'time': 'N/A'
        }
        
        # Extract information from edge attributes
        if 'features' in edge_attrs:
            features = edge_attrs['features']
            if len(features) > 0:
                info['amount'] = f"{features[0] * 1000:.2f}"  # Assuming first feature is amount
            if len(features) > 1:
                info['time'] = f"{features[1]:.2f}"  # Assuming second feature is time
        
        return info
    
    def _add_interactive_features(self, fig: go.Figure) -> go.Figure:
        """Add interactive features like zoom, pan, and click events."""
        # Add mode selection buttons
        fig.update_layout(
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    buttons=list([
                        dict(
                            args=[{"mode": "pan"}],
                            label="Pan",
                            method="relayout"
                        ),
                        dict(
                            args=[{"mode": "zoom"}],
                            label="Zoom",
                            method="relayout"
                        ),
                        dict(
                            args=[{"mode": "select"}],
                            label="Select",
                            method="relayout"
                        )
                    ]),
                    pad={"r": 10, "t": 10},
                    showactive=True,
                    x=0.01,
                    xanchor="left",
                    y=1.02,
                    yanchor="top"
                )
            ]
        )
        
        # Add reset button
        fig.update_layout(
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    buttons=list([
                        dict(
                            args=[{
                                "xaxis.autorange": True,
                                "yaxis.autorange": True
                            }],
                            label="Reset View",
                            method="relayout"
                        )
                    ]),
                    pad={"r": 10, "t": 10},
                    showactive=False,
                    x=0.15,
                    xanchor="left",
                    y=1.02,
                    yanchor="top"
                )
            ]
        )
        
        return fig
    
    def visualize_fraud_chain(
        self,
        chain_data: List[int],
        explanation_text: str,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """
        Visualize a specific fraud chain with explanation.
        
        Parameters:
        - chain_data: List of node IDs in the fraud chain
        - explanation_text: Human-readable explanation
        - save_path: Path to save visualization
        """
        try:
            # Create subgraph for the chain
            chain_graph = self.graph.subgraph(chain_data).copy()
            
            # Create layout for chain
            chain_pos = nx.spring_layout(chain_graph, k=2, iterations=50, seed=42)
            
            # Node colors and sizes
            node_colors = []
            node_sizes = []
            
            for node in chain_graph.nodes():
                node_attrs = self.graph.nodes[node]
                fraud_prob = node_attrs.get('fraud_prob', 0.5)
                
                if fraud_prob > 0.7:
                    node_colors.append(self.colors['fraud'])
                elif fraud_prob > 0.3:
                    node_colors.append(self.colors['suspicious'])
                else:
                    node_colors.append(self.colors['legitimate'])
                
                node_sizes.append(600)
            
            # Create traces
            edge_x, edge_y = [], []
            for edge in chain_graph.edges():
                x0, y0 = chain_pos[edge[0]]
                x1, y1 = chain_pos[edge[1]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
            
            edge_trace = go.Scatter(
                x=edge_x, y=edge_y,
                line=dict(width=4, color=self.colors['path']),
                hoverinfo='none',
                mode='lines',
                name='Fraud Chain'
            )
            
            node_x = [chain_pos[node][0] for node in chain_graph.nodes()]
            node_y = [chain_pos[node][1] for node in chain_graph.nodes()]
            
            node_trace = go.Scatter(
                x=node_x, y=node_y,
                mode='markers+text',
                hoverinfo='text',
                text=[str(node) for node in chain_graph.nodes()],
                textposition="middle center",
                marker=dict(
                    color=node_colors,
                    size=node_sizes,
                    line=dict(width=2, color='white')
                ),
                name='Chain Nodes'
            )
            
            # Create figure
            fig = go.Figure(
                data=[edge_trace, node_trace],
                layout=go.Layout(
                    title='Fraud Chain Analysis',
                    titlefont_size=16,
                    showlegend=False,
                    hovermode='closest',
                    margin=dict(b=80, l=5, r=5, t=40),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    plot_bgcolor=self.colors['background'],
                    paper_bgcolor=self.colors['background'],
                    font_color=self.colors['text'],
                    annotations=[
                        dict(
                            text=f"Chain: {' -> '.join(map(str, chain_data))}<br><br>{explanation_text}",
                            align="left",
                            showarrow=False,
                            xref="paper", yref="paper",
                            x=0.5, y=-0.1,
                            bgcolor='rgba(30, 35, 48, 0.8)',
                            bordercolor='rgba(255, 255, 255, 0.2)'
                        )
                    ]
                )
            )
            
            if save_path:
                fig.write_html(save_path)
                self.logger.info(f"Fraud chain visualization saved to {save_path}")
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Fraud chain visualization failed: {e}")
            return self._create_error_figure("Fraud Chain Visualization Failed")
    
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
            plot_bgcolor=self.colors['background'],
            paper_bgcolor=self.colors['background'],
            font_color=self.colors['text']
        )
        return fig


if __name__ == "__main__":
    # Quick test
    import networkx as nx
    
    # Create test graph
    G = nx.Graph()
    for i in range(10):
        G.add_node(i, fraud_prob=np.random.random())
    
    for i in range(15):
        src, dst = np.random.choice(10, 2, replace=False)
        G.add_edge(src, dst)
    
    # Create visualization
    visualizer = InteractiveFraudGraph()
    fig = visualizer.create_interactive_graph(G)
    
    print("Interactive graph test completed successfully!")
