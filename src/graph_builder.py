"""
src/graph_builder.py
====================
Graph construction utilities for blockchain transaction data.

Features
--------
- Temporal graph construction from transaction data
- Edge feature engineering (time deltas, amount ratios)
- Graph connectivity analysis
- Subgraph extraction for explainability
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, HeteroData
from torch_geometric.utils import k_hop_subgraph, to_undirected
from torch_geometric.nn import knn_graph
from typing import Dict, List, Tuple, Optional, Union
import networkx as nx
from pathlib import Path
import logging


class TemporalGraphBuilder:
    """
    Build temporal graphs from blockchain transaction data.
    
    Constructs directed, temporal graphs where:
    - Nodes represent transactions/addresses
    - Edges represent fund flows with temporal ordering
    - Edge features encode time gaps and transaction properties
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def build_temporal_graph(
        self,
        transactions_df: pd.DataFrame,
        features_df: pd.DataFrame,
        classes_df: pd.DataFrame
    ) -> Data:
        """
        Build temporal graph from Elliptic dataset format.
        
        Parameters
        ----------
        transactions_df : pd.DataFrame
            Transaction edges with timestamps
        features_df : pd.DataFrame
            Node features (165 features per transaction)
        classes_df : pd.DataFrame
            Node labels (licit/illicit/unknown)
            
        Returns
        -------
        Data
            PyTorch Geometric temporal graph
        """
        # Merge data
        merged_df = features_df.merge(classes_df, on='txId', how='left')
        
        # Create node mappings
        tx_ids = merged_df['txId'].values
        id_to_idx = {tx_id: idx for idx, tx_id in enumerate(tx_ids)}
        
        # Build edge index
        edge_index, edge_attr = self._build_edges(transactions_df, id_to_idx)
        
        # Build node features
        x = self._build_node_features(merged_df)
        
        # Build labels
        y = self._build_labels(merged_df)
        
        # Build temporal features
        time_step = self._build_temporal_features(merged_df)
        
        # Create graph data
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            time_step=time_step,
            tx_ids=tx_ids
        )
        
        self.logger.info(f"Built temporal graph: {data.num_nodes} nodes, {data.num_edges} edges")
        return data
    
    def _build_edges(self, transactions_df: pd.DataFrame, id_to_idx: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build edge index and edge features."""
        edges = []
        edge_features = []
        
        for _, row in transactions_df.iterrows():
            src_id = row['txId']
            dst_id = row['output_txId']
            
            if src_id in id_to_idx and dst_id in id_to_idx:
                src_idx = id_to_idx[src_id]
                dst_idx = id_to_idx[dst_id]
                
                edges.append([src_idx, dst_idx])
                
                # Edge features: time delta and transaction properties
                time_delta = row.get('time_delta', 1.0)
                amount_ratio = row.get('amount_ratio', 1.0)
                
                edge_features.append([time_delta, amount_ratio])
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
        
        return edge_index, edge_attr
    
    def _build_node_features(self, merged_df: pd.DataFrame) -> torch.Tensor:
        """Build node feature matrix."""
        feature_cols = [col for col in merged_df.columns if col.startswith('feature')]
        x = torch.tensor(merged_df[feature_cols].values, dtype=torch.float)
        return x
    
    def _build_labels(self, merged_df: pd.DataFrame) -> torch.Tensor:
        """Build node labels."""
        label_map = {'licit': 0, 'illicit': 1, 'unknown': -1}
        y = torch.tensor([label_map.get(label, -1) for label in merged_df['class']], 
                        dtype=torch.long)
        return y
    
    def _build_temporal_features(self, merged_df: pd.DataFrame) -> torch.Tensor:
        """Build temporal step features."""
        time_step = torch.tensor(merged_df['time_step'].values, dtype=torch.long)
        return time_step
    
    def extract_ego_subgraph(
        self,
        data: Data,
        center_node: int,
        num_hops: int = 2,
        include_center: bool = True
    ) -> Tuple[Data, Dict]:
        """
        Extract ego subgraph around a center node.
        
        Parameters
        ----------
        data : Data
            Full graph
        center_node : int
            Center node index
        num_hops : int
            Number of hops to include
        include_center : bool
            Whether to include center node
            
        Returns
        -------
        Tuple[Data, Dict]
            Subgraph and mapping information
        """
        subset, edge_index, mapping, edge_mask = k_hop_subgraph(
            node_idx=center_node,
            num_hops=num_hops,
            edge_index=data.edge_index,
            relabel_nodes=True,
            num_nodes=data.num_nodes
        )
        
        # Extract subgraph data
        subgraph_data = Data(
            x=data.x[subset],
            edge_index=edge_index,
            edge_attr=data.edge_attr[edge_mask] if data.edge_attr is not None else None,
            y=data.y[subset],
            time_step=data.time_step[subset],
            tx_ids=data.tx_ids[subset] if hasattr(data, 'tx_ids') else None
        )
        
        # Mapping information
        mapping_info = {
            'original_to_subgraph': {subset[i].item(): i for i in range(len(subset))},
            'subgraph_to_original': {i: subset[i].item() for i in range(len(subset))},
            'center_node_subgraph_idx': mapping.item(),
            'original_center_node': center_node
        }
        
        return subgraph_data, mapping_info
    
    def extract_temporal_subgraph(
        self,
        data: Data,
        center_node: int,
        time_window: int = 5
    ) -> Data:
        """
        Extract temporal subgraph within a time window.
        
        Parameters
        ----------
        data : Data
            Full graph
        center_node : int
            Center node
        time_window : int
            Time window size in steps
            
        Returns
        -------
        Data
            Temporal subgraph
        """
        center_time = data.time_step[center_node].item()
        time_min = max(0, center_time - time_window)
        time_max = min(data.time_step.max().item(), center_time + time_window)
        
        # Find nodes within time window
        time_mask = (data.time_step >= time_min) & (data.time_step <= time_max)
        time_nodes = torch.where(time_mask)[0]
        
        # Find edges between time nodes
        edge_mask = torch.zeros(data.edge_index.shape[1], dtype=torch.bool)
        for i in range(data.edge_index.shape[1]):
            src, dst = data.edge_index[:, i]
            if time_mask[src] and time_mask[dst]:
                edge_mask[i] = True
        
        # Create node mapping for subgraph
        node_mapping = {node.item(): idx for idx, node in enumerate(time_nodes)}
        
        # Remap edges
        sub_edges = []
        for i in range(data.edge_index.shape[1]):
            if edge_mask[i]:
                src, dst = data.edge_index[:, i]
                sub_edges.append([node_mapping[src.item()], node_mapping[dst.item()]])
        
        sub_edge_index = torch.tensor(sub_edges, dtype=torch.long).t().contiguous()
        
        # Create subgraph
        subgraph_data = Data(
            x=data.x[time_nodes],
            edge_index=sub_edge_index,
            edge_attr=data.edge_attr[edge_mask] if data.edge_attr is not None else None,
            y=data.y[time_nodes],
            time_step=data.time_step[time_nodes],
            tx_ids=data.tx_ids[time_nodes] if hasattr(data, 'tx_ids') else None
        )
        
        return subgraph_data
    
    def build_fraud_propagation_graph(
        self,
        data: Data,
        fraud_threshold: float = 0.7,
        max_distance: int = 3
    ) -> Data:
        """
        Build fraud propagation graph showing potential fraud pathways.
        
        Parameters
        ----------
        data : Data
            Full graph with fraud probabilities
        fraud_threshold : float
            Threshold for considering nodes as fraud
        max_distance : int
            Maximum distance for propagation edges
            
        Returns
        -------
        Data
            Fraud propagation graph
        """
        # Find high-risk nodes
        if hasattr(data, 'fraud_probs'):
            high_risk_nodes = torch.where(data.fraud_probs > fraud_threshold)[0]
        else:
            # Use labels if no probabilities available
            high_risk_nodes = torch.where(data.y == 1)[0]
        
        # Build propagation edges
        prop_edges = []
        prop_edge_weights = []
        
        for fraud_node in high_risk_nodes:
            # Find nodes within max_distance
            subset, _, _, _ = k_hop_subgraph(
                node_idx=fraud_node.item(),
                num_hops=max_distance,
                edge_index=data.edge_index,
                num_nodes=data.num_nodes
            )
            
            # Add edges from fraud node to neighbors
            for neighbor in subset:
                if neighbor != fraud_node:
                    prop_edges.append([fraud_node.item(), neighbor.item()])
                    # Weight based on distance (simplified)
                    weight = 1.0 / (max_distance + 1)
                    prop_edge_weights.append(weight)
        
        if prop_edges:
            prop_edge_index = torch.tensor(prop_edges, dtype=torch.long).t().contiguous()
            prop_edge_attr = torch.tensor(prop_edge_weights, dtype=torch.float).unsqueeze(1)
        else:
            prop_edge_index = torch.empty((2, 0), dtype=torch.long)
            prop_edge_attr = torch.empty((0, 1), dtype=torch.float)
        
        # Create propagation graph
        prop_data = Data(
            x=data.x,
            edge_index=prop_edge_index,
            edge_attr=prop_edge_attr,
            y=data.y,
            time_step=data.time_step,
            tx_ids=getattr(data, 'tx_ids', None)
        )
        
        return prop_data
    
    def analyze_graph_connectivity(self, data: Data) -> Dict:
        """
        Analyze graph connectivity and structure.
        
        Returns
        -------
        Dict
            Connectivity metrics
        """
        # Convert to NetworkX for analysis
        G = nx.DiGraph()
        edge_index = data.edge_index.cpu().numpy()
        
        for i in range(edge_index.shape[1]):
            G.add_edge(edge_index[0, i], edge_index[1, i])
        
        # Basic connectivity metrics
        metrics = {
            'num_nodes': G.number_of_nodes(),
            'num_edges': G.number_of_edges(),
            'is_connected': nx.is_weakly_connected(G),
            'num_weakly_connected_components': nx.number_weakly_connected(G),
            'density': nx.density(G),
            'average_clustering': nx.average_clustering(G.to_undirected()),
        }
        
        # Degree statistics
        degrees = dict(G.degree())
        degree_values = list(degrees.values())
        
        if degree_values:
            metrics.update({
                'avg_degree': np.mean(degree_values),
                'max_degree': np.max(degree_values),
                'degree_std': np.std(degree_values)
            })
        
        # Path analysis (for largest component)
        if nx.is_weakly_connected(G):
            try:
                avg_path_length = nx.average_shortest_path_length(G.to_undirected())
                diameter = nx.diameter(G.to_undirected())
                metrics.update({
                    'avg_path_length': avg_path_length,
                    'diameter': diameter
                })
            except:
                pass
        
        return metrics
    
    def save_graph(self, data: Data, path: Path):
        """Save graph data to disk."""
        torch.save(data, path)
        self.logger.info(f"Saved graph to {path}")
    
    def load_graph(self, path: Path) -> Data:
        """Load graph data from disk."""
        data = torch.load(path)
        self.logger.info(f"Loaded graph from {path}")
        return data


if __name__ == "__main__":
    # Quick test
    import yaml
    
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    
    # Create dummy transaction data
    transactions_df = pd.DataFrame({
        'txId': ['tx1', 'tx2', 'tx3'],
        'output_txId': ['tx2', 'tx3', 'tx4'],
        'time_delta': [1.0, 2.0, 1.5],
        'amount_ratio': [1.2, 0.8, 1.1]
    })
    
    # Create dummy features
    features_df = pd.DataFrame({
        'txId': ['tx1', 'tx2', 'tx3', 'tx4'],
        'time_step': [1, 2, 3, 4],
        **{f'feature{i}': np.random.randn(4) for i in range(165)}
    })
    
    # Create dummy labels
    classes_df = pd.DataFrame({
        'txId': ['tx1', 'tx2', 'tx3', 'tx4'],
        'class': ['licit', 'illicit', 'licit', 'unknown']
    })
    
    # Build graph
    builder = TemporalGraphBuilder(config)
    data = builder.build_temporal_graph(transactions_df, features_df, classes_df)
    
    print(f"Built graph: {data.num_nodes} nodes, {data.num_edges} edges")
    print(f"Node features shape: {data.x.shape}")
    print(f"Labels: {data.y}")
    
    # Test ego subgraph extraction
    subgraph, mapping = builder.extract_ego_subgraph(data, center_node=0, num_hops=2)
    print(f"Ego subgraph: {subgraph.num_nodes} nodes, {subgraph.num_edges} edges")
    
    # Test connectivity analysis
    metrics = builder.analyze_graph_connectivity(data)
    print(f"Connectivity metrics: {metrics}")
