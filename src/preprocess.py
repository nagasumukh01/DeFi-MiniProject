"""
src/preprocess.py
=================
Data preprocessing and feature engineering for fraud detection.

Features
--------
- Temporal feature engineering (time gaps, frequency, patterns)
- Graph feature extraction (degree, centrality, clustering)
- Transaction pattern analysis
- Feature scaling and normalization
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree
from sklearn.preprocessing import StandardScaler, RobustScaler
from typing import Dict, List, Tuple, Optional
import networkx as nx
from pathlib import Path


class FeatureEngineer:
    """
    Advanced feature engineering for blockchain transaction fraud detection.
    
    Features extracted:
    1. Temporal features: time gaps, transaction frequency, time patterns
    2. Graph features: degree, centrality, clustering coefficients
    3. Transaction features: amount statistics, flow patterns
    4. Neighborhood features: local fraud density, risk propagation
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.scaler = RobustScaler()
        self.feature_names = []
        
    def extract_temporal_features(self, data: Data) -> torch.Tensor:
        """Extract temporal features from transaction timestamps."""
        time_steps = data.time_step.cpu().numpy()
        edge_index = data.edge_index.cpu().numpy()
        
        # Time gaps between consecutive transactions for each node
        node_time_gaps = []
        node_frequency = []
        node_time_variance = []
        
        for node_id in range(data.num_nodes):
            # Get all transactions involving this node
            node_edges = (edge_index[0] == node_id) | (edge_index[1] == node_id)
            node_times = time_steps[node_edges]
            
            if len(node_times) > 1:
                # Sort times and calculate gaps
                sorted_times = np.sort(node_times)
                gaps = np.diff(sorted_times)
                
                node_time_gaps.append(np.mean(gaps))
                node_frequency.append(len(node_times))
                node_time_variance.append(np.var(gaps))
            else:
                node_time_gaps.append(0.0)
                node_frequency.append(1.0)
                node_time_variance.append(0.0)
        
        temporal_features = np.column_stack([
            node_time_gaps,
            node_frequency,
            node_time_variance
        ])
        
        return torch.tensor(temporal_features, dtype=torch.float)
    
    def extract_graph_features(self, data: Data) -> torch.Tensor:
        """Extract graph-theoretic features."""
        edge_index = data.edge_index
        
        # Degree features
        in_deg = degree(edge_index[1], num_nodes=data.num_nodes)
        out_deg = degree(edge_index[0], num_nodes=data.num_nodes)
        total_deg = in_deg + out_deg
        
        # Degree ratios
        degree_ratio = torch.where(total_deg > 0, out_deg / total_deg, torch.zeros_like(total_deg))
        
        # Clustering coefficient (approximate)
        clustering = self._compute_clustering_coefficient(data)
        
        # PageRank centrality (approximate)
        pagerank = self._compute_pagerank(data)
        
        graph_features = torch.column_stack([
            in_deg,
            out_deg,
            total_deg,
            degree_ratio,
            clustering,
            pagerank
        ])
        
        return graph_features
    
    def extract_neighborhood_features(self, data: Data) -> torch.Tensor:
        """Extract neighborhood-based risk features."""
        edge_index = data.edge_index
        y = data.y
        
        # Neighbor fraud statistics
        neighbor_fraud_count = []
        neighbor_fraud_ratio = []
        high_degree_neighbor_count = []
        
        for node_id in range(data.num_nodes):
            # Get neighbors
            neighbors = torch.unique(torch.cat([
                edge_index[1][edge_index[0] == node_id],
                edge_index[0][edge_index[1] == node_id]
            ]))
            
            if len(neighbors) > 0:
                # Fraud statistics
                neighbor_labels = y[neighbors]
                fraud_count = (neighbor_labels == 1).sum().item()
                known_count = (neighbor_labels >= 0).sum().item()
                
                neighbor_fraud_count.append(fraud_count)
                neighbor_fraud_ratio.append(fraud_count / known_count if known_count > 0 else 0.0)
                
                # High-degree neighbors
                neighbor_degrees = degree(edge_index[0], num_nodes=data.num_nodes) + \
                                 degree(edge_index[1], num_nodes=data.num_nodes)
                high_degree_count = (neighbor_degrees[neighbors] > 10).sum().item()
                high_degree_neighbor_count.append(high_degree_count)
            else:
                neighbor_fraud_count.append(0)
                neighbor_fraud_ratio.append(0.0)
                high_degree_neighbor_count.append(0)
        
        neighborhood_features = torch.tensor(np.column_stack([
            neighbor_fraud_count,
            neighbor_fraud_ratio,
            high_degree_neighbor_count
        ]), dtype=torch.float)
        
        return neighborhood_features
    
    def _compute_clustering_coefficient(self, data: Data) -> torch.Tensor:
        """Compute clustering coefficient for each node."""
        # Convert to NetworkX for clustering computation
        G = nx.DiGraph()
        edge_index = data.edge_index.cpu().numpy()
        
        for i in range(edge_index.shape[1]):
            G.add_edge(edge_index[0, i], edge_index[1, i])
        
        clustering_dict = nx.clustering(G.to_undirected())
        clustering = torch.tensor([clustering_dict.get(i, 0.0) for i in range(data.num_nodes)], 
                                dtype=torch.float)
        return clustering
    
    def _compute_pagerank(self, data: Data, alpha: float = 0.85) -> torch.Tensor:
        """Compute PageRank centrality."""
        G = nx.DiGraph()
        edge_index = data.edge_index.cpu().numpy()
        
        for i in range(edge_index.shape[1]):
            G.add_edge(edge_index[0, i], edge_index[1, i])
        
        pagerank_dict = nx.pagerank(G, alpha=alpha)
        pagerank = torch.tensor([pagerank_dict.get(i, 0.0) for i in range(data.num_nodes)], 
                               dtype=torch.float)
        return pagerank
    
    def extract_transaction_patterns(self, data: Data) -> torch.Tensor:
        """Extract transaction pattern features."""
        edge_index = data.edge_index
        edge_attr = data.edge_attr if hasattr(data, 'edge_attr') else None
        
        # Amount statistics per node (if available)
        node_amount_stats = []
        
        for node_id in range(data.num_nodes):
            # Get outgoing and incoming edges
            out_edges = edge_index[1][edge_index[0] == node_id]
            in_edges = edge_index[0][edge_index[1] == node_id]
            
            # Compute pattern statistics
            out_count = len(out_edges)
            in_count = len(in_edges)
            total_count = out_count + in_count
            
            # Transaction ratio
            tx_ratio = out_count / total_count if total_count > 0 else 0.0
            
            node_amount_stats.append([out_count, in_count, total_count, tx_ratio])
        
        pattern_features = torch.tensor(node_amount_stats, dtype=torch.float)
        return pattern_features
    
    def fit_scaler(self, features: torch.Tensor):
        """Fit feature scaler on training data."""
        self.scaler.fit(features.numpy())
    
    def transform_features(self, features: torch.Tensor) -> torch.Tensor:
        """Transform features using fitted scaler."""
        return torch.tensor(self.scaler.transform(features.numpy()), dtype=torch.float)
    
    def engineer_features(self, data: Data, fit_scaler: bool = False) -> Data:
        """
        Main feature engineering pipeline.
        
        Parameters
        ----------
        data : Data
            Input graph data
        fit_scaler : bool
            Whether to fit the scaler (for training data)
            
        Returns
        -------
        Data
            Enhanced data with engineered features
        """
        # Extract all feature types
        temporal_feats = self.extract_temporal_features(data)
        graph_feats = self.extract_graph_features(data)
        neighborhood_feats = self.extract_neighborhood_features(data)
        pattern_feats = self.extract_transaction_patterns(data)
        
        # Combine all features
        engineered_features = torch.cat([
            temporal_feats,
            graph_feats,
            neighborhood_feats,
            pattern_feats
        ], dim=1)
        
        # Scale features
        if fit_scaler:
            self.fit_scaler(engineered_features)
        
        scaled_features = self.transform_features(engineered_features)
        
        # Combine with original features
        if hasattr(data, 'x') and data.x is not None:
            enhanced_x = torch.cat([data.x, scaled_features], dim=1)
        else:
            enhanced_x = scaled_features
        
        # Store feature names for interpretability
        self.feature_names = (
            ['time_gap_mean', 'tx_frequency', 'time_variance'] +
            ['in_degree', 'out_degree', 'total_degree', 'degree_ratio', 
             'clustering', 'pagerank'] +
            ['neighbor_fraud_count', 'neighbor_fraud_ratio', 'high_degree_neighbors'] +
            ['out_tx_count', 'in_tx_count', 'total_tx_count', 'tx_ratio']
        )
        
        # Create enhanced data object
        enhanced_data = Data(
            x=enhanced_x,
            edge_index=data.edge_index,
            edge_attr=getattr(data, 'edge_attr', None),
            y=data.y,
            time_step=data.time_step,
            tx_ids=getattr(data, 'tx_ids', None)
        )
        
        return enhanced_data
    
    def get_feature_importance_names(self) -> List[str]:
        """Get names of engineered features for interpretability."""
        return self.feature_names


class DataPreprocessor:
    """
    Complete data preprocessing pipeline for fraud detection.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.feature_engineer = FeatureEngineer(config)
        
    def preprocess_training_data(self, raw_data: Data) -> Tuple[Data, Dict]:
        """
        Preprocess training data with feature engineering.
        
        Returns
        -------
        Tuple[Data, Dict]
            Processed data and preprocessing metadata
        """
        # Feature engineering
        processed_data = self.feature_engineer.engineer_features(raw_data, fit_scaler=True)
        
        # Store preprocessing metadata
        metadata = {
            'feature_names': self.feature_engineer.get_feature_importance_names(),
            'original_feature_dim': raw_data.x.shape[1] if raw_data.x is not None else 0,
            'engineered_feature_dim': processed_data.x.shape[1],
            'num_nodes': processed_data.num_nodes,
            'num_edges': processed_data.edge_index.shape[1]
        }
        
        return processed_data, metadata
    
    def preprocess_inference_data(self, raw_data: Data) -> Data:
        """Preprocess inference data using fitted scalers."""
        return self.feature_engineer.engineer_features(raw_data, fit_scaler=False)
    
    def save_preprocessor(self, path: Path):
        """Save preprocessor state."""
        import pickle
        state = {
            'scaler': self.feature_engineer.scaler,
            'feature_names': self.feature_engineer.feature_names,
            'config': self.config
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)
    
    def load_preprocessor(self, path: Path):
        """Load preprocessor state."""
        import pickle
        with open(path, 'rb') as f:
            state = pickle.load(f)
        
        self.feature_engineer.scaler = state['scaler']
        self.feature_engineer.feature_names = state['feature_names']
        self.config = state['config']


if __name__ == "__main__":
    # Quick test
    import yaml
    from torch_geometric.data import Data
    
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    
    # Create dummy data
    num_nodes = 1000
    num_edges = 5000
    
    x = torch.randn(num_nodes, 165)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, 2)
    y = torch.randint(0, 2, (num_nodes,))
    time_step = torch.randint(0, 49, (num_nodes,))
    
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, 
                y=y, time_step=time_step)
    
    # Test preprocessing
    preprocessor = DataPreprocessor(config)
    processed_data, metadata = preprocessor.preprocess_training_data(data)
    
    print(f"Original features: {x.shape[1]}")
    print(f"Engineered features: {processed_data.x.shape[1]}")
    print(f"Feature names: {len(metadata['feature_names'])}")
    print(f"Feature names sample: {metadata['feature_names'][:5]}")
