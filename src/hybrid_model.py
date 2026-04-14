"""
src/hybrid_model.py
==================
Hybrid model combining XGBoost and Graph Neural Networks for fraud detection.

Novel Contribution
------------------
This model combines:
1. XGBoost: Captures tabular feature patterns and local transaction characteristics
2. ETGT-FRD: Captures temporal graph structure and neighborhood relationships
3. Attention-based fusion: Learns optimal combination of both modalities
4. Explainable outputs: Provides feature-level and graph-level explanations

Architecture
------------
Input Features (Node) -> XGBoost -> Feature Embeddings
Input Graph -> ETGT-FRD -> Graph Embeddings
          \-> Attention Fusion -> Final Prediction
          \-> Explanation Module
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

from .model import ETGT_FRD, FocalLoss


class XGBoostFeatureExtractor:
    """
    XGBoost wrapper for feature extraction and prediction.
    """
    
    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        use_gpu: bool = False
    ):
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            tree_method='gpu_hist' if use_gpu else 'hist',
            eval_metric='logloss',
            objective='binary:logistic'
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit XGBoost model."""
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit model
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Get class predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance scores."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        return self.model.feature_importances_
    
    def get_leaf_embeddings(self, X: np.ndarray) -> np.ndarray:
        """Get leaf node embeddings for each sample."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        X_scaled = self.scaler.transform(X)
        # Get leaf indices for each tree
        leaf_indices = self.model.predict(X_scaled, pred_leaf=True)
        return leaf_indices


class AttentionFusion(nn.Module):
    """
    Attention-based fusion of XGBoost and GNN embeddings.
    """
    
    def __init__(
        self,
        xgb_dim: int,
        gnn_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.xgb_dim = xgb_dim
        self.gnn_dim = gnn_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # Projection layers
        self.xgb_proj = nn.Linear(xgb_dim, hidden_dim)
        self.gnn_proj = nn.Linear(gnn_dim, hidden_dim)
        
        # Multi-head attention for fusion
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)  # Binary classification
        )
        
        # Learnable weights for modality importance
        self.xgb_weight = nn.Parameter(torch.ones(1))
        self.gnn_weight = nn.Parameter(torch.ones(1))
        
    def forward(self, xgb_emb: Tensor, gnn_emb: Tensor) -> Dict[str, Tensor]:
        """
        Forward pass with attention fusion.
        
        Parameters
        ----------
        xgb_emb : Tensor (N, xgb_dim)
            XGBoost embeddings
        gnn_emb : Tensor (N, gnn_dim)
            GNN embeddings
            
        Returns
        -------
        Dict[str, Tensor]
            Predictions and attention weights
        """
        # Project to common space
        xgb_proj = self.xgb_proj(xgb_emb)  # (N, hidden_dim)
        gnn_proj = self.gnn_proj(gnn_emb)  # (N, hidden_dim)
        
        # Stack for attention (sequence of 2 modalities)
        modalities = torch.stack([xgb_proj, gnn_proj], dim=1)  # (N, 2, hidden_dim)
        
        # Apply attention
        attended, attn_weights = self.attention(
            modalities, modalities, modalities
        )  # (N, 2, hidden_dim), (N, 2, 2)
        
        # Weighted combination
        weighted_xgb = attended[:, 0, :] * torch.sigmoid(self.xgb_weight)
        weighted_gnn = attended[:, 1, :] * torch.sigmoid(self.gnn_weight)
        
        fused = weighted_xgb + weighted_gnn  # (N, hidden_dim)
        
        # Final prediction
        logits = self.output_proj(fused).squeeze(-1)  # (N,)
        probs = torch.sigmoid(logits)
        
        return {
            'logits': logits,
            'probs': probs,
            'attention_weights': attn_weights,
            'fused_embeddings': fused
        }


class HybridXGBoostGNN(nn.Module):
    """
    Hybrid model combining XGBoost and ETGT-FRD for fraud detection.
    
    Novel Contribution:
    - Dual-modality learning (tabular + graph)
    - Attention-based feature fusion
    - Comprehensive explainability
    - Improved performance on complex fraud patterns
    """
    
    def __init__(
        self,
        node_feature_dim: int = 165,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.3,
        edge_feature_dim: int = 2,
        xgb_n_estimators: int = 200,
        xgb_max_depth: int = 6,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        use_gpu: bool = False
    ):
        super().__init__()
        
        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        
        # XGBoost component
        self.xgb_extractor = XGBoostFeatureExtractor(
            n_estimators=xgb_n_estimators,
            max_depth=xgb_max_depth,
            use_gpu=use_gpu
        )
        
        # GNN component (ETGT-FRD)
        self.gnn_model = ETGT_FRD(
            node_feature_dim=node_feature_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            edge_feature_dim=edge_feature_dim,
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma
        )
        
        # Attention fusion
        self.fusion = AttentionFusion(
            xgb_dim=1,  # XGBoost probability
            gnn_dim=2,  # GNN probability (licit, illicit)
            hidden_dim=hidden_dim // 2,
            num_heads=num_heads // 2,
            dropout=dropout
        )
        
        # Loss function
        self.criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        
        # Training state
        self.gnn_fitted = False
        self.xgb_fitted = False
        
    def fit_xgboost(self, x_features: np.ndarray, y: np.ndarray):
        """Fit XGBoost component."""
        self.xgb_extractor.fit(x_features, y)
        self.xgb_fitted = True
        
    def fit_gnn(self, data, train_mask=None, val_mask=None, epochs=100, lr=0.001):
        """Fit GNN component."""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.gnn_model.to(device)
        data = data.to(device)
        
        optimizer = torch.optim.Adam(self.gnn_model.parameters(), lr=lr)
        
        for epoch in range(epochs):
            self.gnn_model.train()
            optimizer.zero_grad()
            
            logits, probs = self.gnn_model(
                data.x, data.edge_index, data.edge_attr
            )
            
            if train_mask is not None:
                loss = self.gnn_model.compute_loss(logits, data.y, train_mask)
            else:
                loss = self.gnn_model.compute_loss(logits, data.y)
            
            loss.backward()
            optimizer.step()
            
            if epoch % 20 == 0:
                print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
        
        self.gnn_fitted = True
        self.gnn_model.eval()
        
    def forward(self, data, x_features=None) -> Dict[str, Tensor]:
        """
        Forward pass of hybrid model.
        
        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph data for GNN component
        x_features : np.ndarray, optional
            Tabular features for XGBoost component
            
        Returns
        -------
        Dict[str, Tensor]
            Predictions and intermediate outputs
        """
        device = next(self.parameters()).device
        data = data.to(device)
        
        # GNN predictions
        gnn_logits, gnn_probs = self.gnn_model(
            data.x, data.edge_index, data.edge_attr
        )
        
        # XGBoost predictions (if features provided)
        if x_features is not None and self.xgb_fitted:
            xgb_probs_full = self.xgb_extractor.predict_proba(x_features)
            xgb_probs = torch.tensor(xgb_probs_full[:, 1], dtype=torch.float, device=device)
        else:
            # Use GNN licit probability as fallback
            xgb_probs = gnn_probs[:, 0]
        
        # Fusion
        fusion_output = self.fusion(
            xgb_probs.unsqueeze(-1),  # (N, 1)
            gnn_probs  # (N, 2)
        )
        
        return {
            'final_logits': fusion_output['logits'],
            'final_probs': fusion_output['probs'],
            'gnn_logits': gnn_logits,
            'gnn_probs': gnn_probs,
            'xgb_probs': xgb_probs,
            'attention_weights': fusion_output['attention_weights'],
            'fused_embeddings': fusion_output['fused_embeddings']
        }
    
    def predict(self, data, x_features=None, threshold: float = 0.5) -> Dict:
        """
        Make predictions with explanations.
        
        Returns
        -------
        Dict
            Predictions, probabilities, and explanations
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(data, x_features)
            
            final_probs = output['final_probs'].cpu().numpy()
            predictions = (final_probs > threshold).astype(int)
            
            result = {
                'predictions': predictions,
                'probabilities': final_probs,
                'gnn_probs': output['gnn_probs'].cpu().numpy(),
                'xgb_probs': output['xgb_probs'].cpu().numpy(),
                'attention_weights': output['attention_weights'].cpu().numpy()
            }
            
            # Add explanations if available
            if self.xgb_fitted:
                result['xgb_feature_importance'] = self.xgb_extractor.get_feature_importance()
            
            return result
    
    def explain_prediction(self, data, node_idx: int, x_features=None) -> Dict:
        """
        Explain prediction for a specific node.
        
        Returns
        -------
        Dict
            Explanation including feature importance and attention weights
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(data, x_features)
            
            # Get node-specific information
            final_prob = output['final_probs'][node_idx].item()
            gnn_prob = output['gnn_probs'][node_idx].cpu().numpy()
            xgb_prob = output['xgb_probs'][node_idx].item()
            attention = output['attention_weights'][node_idx].cpu().numpy()
            
            explanation = {
                'node_idx': node_idx,
                'final_probability': final_prob,
                'prediction': 'fraud' if final_prob > 0.5 else 'legitimate',
                'gnn_contribution': {
                    'licit_prob': gnn_prob[0],
                    'illicit_prob': gnn_prob[1]
                },
                'xgb_contribution': xgb_prob,
                'attention_weights': {
                    'xgb_weight': attention[0, 0],
                    'gnn_weight': attention[0, 1]
                }
            }
            
            # Add feature importance if XGBoost is fitted
            if self.xgb_fitted and x_features is not None:
                explanation['xgb_feature_importance'] = self.xgb_extractor.get_feature_importance()
            
            # Add GNN attention maps
            if hasattr(self.gnn_model, 'get_attention_maps'):
                gnn_attention = self.gnn_model.get_attention_maps()
                if gnn_attention:
                    explanation['gnn_attention_maps'] = gnn_attention
            
            return explanation
    
    def compute_loss(self, output: Dict, targets: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Compute loss for hybrid model."""
        logits = output['final_logits']
        
        if mask is not None:
            logits = logits[mask]
            targets = targets[mask]
        
        return self.criterion(logits.unsqueeze(-1), targets.float())
    
    def save_model(self, path: str):
        """Save hybrid model."""
        state = {
            'gnn_state_dict': self.gnn_model.state_dict(),
            'xgb_model': self.xgb_extractor.model,
            'xgb_scaler': self.xgb_extractor.scaler,
            'fusion_state_dict': self.fusion.state_dict(),
            'config': {
                'node_feature_dim': self.node_feature_dim,
                'hidden_dim': self.hidden_dim,
                'focal_alpha': self.focal_alpha,
                'focal_gamma': self.focal_gamma
            }
        }
        
        torch.save(state, path)
        print(f"Hybrid model saved to {path}")
    
    def load_model(self, path: str):
        """Load hybrid model."""
        state = torch.load(path, map_location='cpu')
        
        self.gnn_model.load_state_dict(state['gnn_state_dict'])
        self.xgb_extractor.model = state['xgb_model']
        self.xgb_extractor.scaler = state['xgb_scaler']
        self.fusion.load_state_dict(state['fusion_state_dict'])
        
        self.gnn_fitted = True
        self.xgb_fitted = True
        
        print(f"Hybrid model loaded from {path}")


if __name__ == "__main__":
    # Quick test
    import torch_geometric.data as gd
    
    # Create dummy data
    num_nodes = 100
    num_edges = 300
    
    x = torch.randn(num_nodes, 165)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.randn(num_edges, 2)
    y = torch.randint(0, 2, (num_nodes,))
    
    data = gd.Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    
    # Create hybrid model
    model = HybridXGBoostGNN(
        node_feature_dim=165,
        hidden_dim=128,
        num_heads=4,
        num_layers=3
    )
    
    # Test forward pass
    output = model.forward(data)
    
    print("Hybrid Model Test:")
    print(f"Final logits shape: {output['final_logits'].shape}")
    print(f"Final probs shape: {output['final_probs'].shape}")
    print(f"Attention weights shape: {output['attention_weights'].shape}")
    print(f"Fused embeddings shape: {output['fused_embeddings'].shape}")
    
    # Test prediction
    predictions = model.predict(data)
    print(f"Predictions shape: {predictions['predictions'].shape}")
    print(f"Sample predictions: {predictions['predictions'][:5]}")
    
    # Test explanation
    explanation = model.explain_prediction(data, node_idx=0)
    print(f"Explanation keys: {explanation.keys()}")
    print(f"Final probability: {explanation['final_probability']:.3f}")
    print(f"Prediction: {explanation['prediction']}")
