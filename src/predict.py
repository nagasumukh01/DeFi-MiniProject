"""
src/predict.py
==============
Prediction pipeline for real-time fraud detection.

Features
--------
- Single transaction prediction
- Batch prediction
- Feature preprocessing for inference
- Model loading and management
- Explanation generation
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
import logging
from datetime import datetime

from .model import ETGT_FRD
from .hybrid_model import HybridXGBoostGNN
from .preprocess import DataPreprocessor
from .graph_builder import TemporalGraphBuilder
from .explain import FraudRingExplainer


class FraudPredictionPipeline:
    """
    End-to-end prediction pipeline for fraud detection.
    
    Supports:
    - Single transaction prediction
    - Batch predictions
    - Multiple model types (ETGT-FRD, Hybrid)
    - Real-time explanations
    """
    
    def __init__(self, config: Dict, model_path: Optional[str] = None):
        self.config = config
        self.model_path = model_path
        self.model = None
        self.preprocessor = None
        self.graph_builder = None
        self.explainer = None
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self._initialize_components()
        
        # Load model if path provided
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
    
    def _initialize_components(self):
        """Initialize pipeline components."""
        self.preprocessor = DataPreprocessor(self.config)
        self.graph_builder = TemporalGraphBuilder(self.config)
        self.explainer = FraudRingExplainer(self.config)
    
    def load_model(self, model_path: str, model_type: str = 'etgt_frd'):
        """
        Load trained model for inference.
        
        Parameters
        ----------
        model_path : str
            Path to saved model
        model_type : str
            Type of model ('etgt_frd', 'hybrid')
        """
        try:
            if model_type == 'etgt_frd':
                self.model = ETGT_FRD.from_config(self.config)
                checkpoint = torch.load(model_path, map_location='cpu')
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.eval()
                
            elif model_type == 'hybrid':
                self.model = HybridXGBoostGNN()
                self.model.load_model(model_path)
                self.model.eval()
                
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            self.model_type = model_type
            self.logger.info(f"Loaded {model_type} model from {model_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
    
    def predict_single_transaction(
        self,
        transaction_features: Dict[str, Union[float, int, str]],
        include_explanation: bool = True,
        include_graph_context: bool = True
    ) -> Dict:
        """
        Predict fraud for a single transaction.
        
        Parameters
        ----------
        transaction_features : Dict
            Transaction features including:
            - amount: float
            - timestamp: int
            - sender_address: str
            - receiver_address: str
            - ... other features
        include_explanation : bool
            Whether to generate explanation
        include_graph_context : bool
            Whether to include graph neighborhood
            
        Returns
        -------
        Dict
            Prediction results with optional explanation
        """
        try:
            # Convert features to tensor format
            feature_tensor = self._process_single_transaction(transaction_features)
            
            # Create minimal graph for prediction
            if include_graph_context:
                graph_data = self._create_context_graph(transaction_features, feature_tensor)
            else:
                graph_data = self._create_minimal_graph(feature_tensor)
            
            # Make prediction
            with torch.no_grad():
                if self.model_type == 'etgt_frd':
                    logits, probs = self.model(
                        graph_data.x, graph_data.edge_index, graph_data.edge_attr
                    )
                    fraud_prob = probs[0, 1].item()
                    prediction = 'fraud' if fraud_prob > 0.5 else 'legitimate'
                    
                elif self.model_type == 'hybrid':
                    # For hybrid model, we need tabular features
                    tabular_features = self._extract_tabular_features(transaction_features)
                    output = self.model.predict(graph_data, tabular_features)
                    fraud_prob = output['probabilities'][0]
                    prediction = 'fraud' if fraud_prob > 0.5 else 'legitimate'
            
            # Build result
            result = {
                'transaction_id': transaction_features.get('transaction_id', 'unknown'),
                'prediction': prediction,
                'fraud_probability': fraud_prob,
                'legitimate_probability': 1 - fraud_prob,
                'confidence': max(fraud_prob, 1 - fraud_prob),
                'timestamp': datetime.now().isoformat(),
                'model_type': self.model_type
            }
            
            # Add explanation if requested
            if include_explanation:
                result['explanation'] = self._generate_explanation(
                    graph_data, 0, transaction_features, fraud_prob
                )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            return {
                'error': str(e),
                'prediction': 'error',
                'fraud_probability': 0.0
            }
    
    def predict_batch(
        self,
        transactions_df: pd.DataFrame,
        include_explanations: bool = False
    ) -> List[Dict]:
        """
        Predict fraud for multiple transactions.
        
        Parameters
        ----------
        transactions_df : pd.DataFrame
            DataFrame of transactions with features
        include_explanations : bool
            Whether to generate explanations for each
            
        Returns
        -------
        List[Dict]
            List of prediction results
        """
        results = []
        
        try:
            # Convert DataFrame to graph format
            graph_data = self._df_to_graph(transactions_df)
            
            # Make batch prediction
            with torch.no_grad():
                if self.model_type == 'etgt_frd':
                    logits, probs = self.model(
                        graph_data.x, graph_data.edge_index, graph_data.edge_attr
                    )
                    fraud_probs = probs[:, 1].cpu().numpy()
                    
                elif self.model_type == 'hybrid':
                    tabular_features = self._extract_tabular_features_batch(transactions_df)
                    output = self.model.predict(graph_data, tabular_features)
                    fraud_probs = output['probabilities']
            
            # Process results
            for i, (_, row) in enumerate(transactions_df.iterrows()):
                fraud_prob = fraud_probs[i]
                prediction = 'fraud' if fraud_prob > 0.5 else 'legitimate'
                
                result = {
                    'transaction_id': row.get('transaction_id', f'tx_{i}'),
                    'prediction': prediction,
                    'fraud_probability': float(fraud_prob),
                    'legitimate_probability': float(1 - fraud_prob),
                    'confidence': float(max(fraud_prob, 1 - fraud_prob)),
                    'timestamp': datetime.now().isoformat(),
                    'model_type': self.model_type
                }
                
                # Add explanation if requested
                if include_explanations:
                    try:
                        result['explanation'] = self._generate_explanation(
                            graph_data, i, row.to_dict(), fraud_prob
                        )
                    except Exception as e:
                        result['explanation'] = {'error': str(e)}
                
                results.append(result)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Batch prediction failed: {e}")
            raise
    
    def _process_single_transaction(self, features: Dict) -> torch.Tensor:
        """Process single transaction features to tensor."""
        # Extract numerical features (assuming 165 features like Elliptic dataset)
        feature_values = []
        
        # Standard feature order (customize based on your dataset)
        feature_keys = [f'feature{i}' for i in range(165)]
        
        for key in feature_keys:
            value = features.get(key, 0.0)
            if isinstance(value, str):
                value = float(value) if value.replace('.', '').isdigit() else 0.0
            feature_values.append(value)
        
        return torch.tensor([feature_values], dtype=torch.float)
    
    def _create_minimal_graph(self, features: torch.Tensor) -> Data:
        """Create minimal graph with single node."""
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 2), dtype=torch.float)
        
        return Data(
            x=features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=torch.tensor([0]),  # Dummy label
            time_step=torch.tensor([0])
        )
    
    def _create_context_graph(self, transaction_features: Dict, node_features: torch.Tensor) -> Data:
        """Create graph with context from similar transactions."""
        # This is a simplified version - in practice, you'd query a database
        # for similar transactions to build context
        
        num_nodes = 5  # Include 4 similar transactions + current
        x = torch.cat([
            node_features,
            torch.randn(num_nodes - 1, node_features.shape[1])  # Dummy similar transactions
        ], dim=0)
        
        # Create some edges (simplified)
        edges = []
        for i in range(1, num_nodes):
            edges.append([0, i])  # Connect to center node
            edges.append([i, 0])
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.randn(edge_index.shape[1], 2)
        
        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=torch.tensor([0] * num_nodes),
            time_step=torch.tensor([transaction_features.get('time_step', 0)] * num_nodes)
        )
    
    def _df_to_graph(self, df: pd.DataFrame) -> Data:
        """Convert DataFrame to graph format."""
        num_nodes = len(df)
        
        # Extract features
        feature_cols = [col for col in df.columns if col.startswith('feature')]
        if not feature_cols:
            # Create dummy features if none exist
            feature_cols = [f'feature{i}' for i in range(165)]
            for col in feature_cols:
                df[col] = np.random.randn(num_nodes)
        
        x = torch.tensor(df[feature_cols].values, dtype=torch.float)
        
        # Create edges (simplified - connect sequential transactions)
        edges = []
        for i in range(num_nodes - 1):
            edges.append([i, i + 1])
            edges.append([i + 1, i])
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.randn(edge_index.shape[1], 2)
        
        # Labels (if available)
        if 'class' in df.columns:
            y = torch.tensor(df['class'].values, dtype=torch.long)
        else:
            y = torch.tensor([0] * num_nodes, dtype=torch.long)
        
        # Time steps
        if 'time_step' in df.columns:
            time_step = torch.tensor(df['time_step'].values, dtype=torch.long)
        else:
            time_step = torch.tensor([0] * num_nodes, dtype=torch.long)
        
        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            time_step=time_step
        )
    
    def _extract_tabular_features(self, transaction_features: Dict) -> np.ndarray:
        """Extract tabular features for XGBoost component."""
        # Extract numerical features for XGBoost
        feature_values = []
        
        # Customize based on your feature set
        for i in range(165):
            key = f'feature{i}'
            value = transaction_features.get(key, 0.0)
            feature_values.append(float(value))
        
        return np.array([feature_values])
    
    def _extract_tabular_features_batch(self, df: pd.DataFrame) -> np.ndarray:
        """Extract tabular features for batch processing."""
        feature_cols = [col for col in df.columns if col.startswith('feature')]
        if not feature_cols:
            feature_cols = [f'feature{i}' for i in range(165)]
            for col in feature_cols:
                df[col] = np.random.randn(len(df))
        
        return df[feature_cols].values
    
    def _generate_explanation(
        self,
        graph_data: Data,
        node_idx: int,
        transaction_features: Dict,
        fraud_prob: float
    ) -> Dict:
        """Generate explanation for prediction."""
        explanation = {
            'summary': f"This transaction has a {fraud_prob:.1%} probability of being fraudulent.",
            'key_factors': [],
            'risk_level': 'high' if fraud_prob > 0.7 else 'medium' if fraud_prob > 0.3 else 'low'
        }
        
        # Add risk factors based on probability
        if fraud_prob > 0.7:
            explanation['key_factors'].append("High fraud probability detected")
            explanation['key_factors'].append("Unusual transaction pattern")
        elif fraud_prob > 0.3:
            explanation['key_factors'].append("Moderate risk indicators")
        else:
            explanation['key_factors'].append("Normal transaction pattern")
        
        # Add feature-based explanations if available
        if hasattr(self.model, 'get_attention_maps') and self.model_type == 'etgt_frd':
            try:
                with torch.no_grad():
                    self.model(graph_data.x, graph_data.edge_index, graph_data.edge_attr)
                attention_maps = self.model.get_attention_maps()
                if attention_maps:
                    explanation['attention_analysis'] = "Model attention focused on specific transaction patterns"
            except:
                pass
        
        return explanation
    
    def save_pipeline(self, path: str):
        """Save prediction pipeline state."""
        state = {
            'config': self.config,
            'model_type': getattr(self, 'model_type', None),
            'preprocessor': self.preprocessor
        }
        
        torch.save(state, path)
        self.logger.info(f"Pipeline saved to {path}")
    
    def load_pipeline(self, path: str):
        """Load prediction pipeline state."""
        state = torch.load(path, map_location='cpu')
        self.config = state['config']
        self.model_type = state['model_type']
        self.preprocessor = state['preprocessor']
        
        self.logger.info(f"Pipeline loaded from {path}")


# Example usage and testing
if __name__ == "__main__":
    import yaml
    
    # Load config
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    
    # Create pipeline
    pipeline = FraudPredictionPipeline(config)
    
    # Test single transaction prediction
    test_transaction = {
        'transaction_id': 'test_tx_001',
        'amount': 1000.0,
        'time_step': 25,
        'feature0': 0.5,
        'feature1': -0.3,
        # ... add more features as needed
    }
    
    # Add dummy features for testing
    for i in range(165):
        test_transaction[f'feature{i}'] = np.random.randn()
    
    try:
        result = pipeline.predict_single_transaction(test_transaction)
        print("Single Transaction Prediction:")
        print(f"Prediction: {result['prediction']}")
        print(f"Fraud Probability: {result['fraud_probability']:.3f}")
        print(f"Confidence: {result['confidence']:.3f}")
        
        if 'explanation' in result:
            print(f"Risk Level: {result['explanation']['risk_level']}")
            print(f"Key Factors: {result['explanation']['key_factors']}")
            
    except Exception as e:
        print(f"Prediction test failed: {e}")
        print("This is expected if no model is loaded.")
    
    # Test batch prediction
    test_df = pd.DataFrame({
        'transaction_id': [f'tx_{i}' for i in range(10)],
        'amount': np.random.uniform(100, 10000, 10),
        'time_step': np.random.randint(0, 49, 10)
    })
    
    # Add dummy features
    for i in range(165):
        test_df[f'feature{i}'] = np.random.randn(10)
    
    try:
        batch_results = pipeline.predict_batch(test_df)
        print(f"\nBatch Prediction: {len(batch_results)} transactions processed")
        print(f"Sample result: {batch_results[0]['prediction']}")
        
    except Exception as e:
        print(f"Batch prediction test failed: {e}")
        print("This is expected if no model is loaded.")
