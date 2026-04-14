"""
src/model_manager.py
====================
Model management system with versioning, training, and deployment.

Features
--------
- Model versioning and metadata tracking
- Training pipeline with hyperparameter optimization
- Model evaluation and comparison
- Automatic model selection
- Model deployment and rollback
"""

from __future__ import annotations

import json
import logging
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
import uuid

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_fscore_support
from torch_geometric.data import Data

from .model import ETGT_FRD
from .hybrid_model import HybridXGBoostGNN
from .train import ModelTrainer
from .evaluate import ModelEvaluator


class ModelMetadata:
    """Model metadata container."""
    
    def __init__(
        self,
        model_id: str,
        model_type: str,
        version: str,
        config: Dict,
        training_metrics: Dict,
        created_at: Optional[datetime] = None,
        description: Optional[str] = None
    ):
        self.model_id = model_id
        self.model_type = model_type
        self.version = version
        self.config = config
        self.training_metrics = training_metrics
        self.created_at = created_at or datetime.now()
        self.description = description
        
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'model_id': self.model_id,
            'model_type': self.model_type,
            'version': self.version,
            'config': self.config,
            'training_metrics': self.training_metrics,
            'created_at': self.created_at.isoformat(),
            'description': self.description
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'ModelMetadata':
        """Create from dictionary."""
        data['created_at'] = datetime.fromisoformat(data['created_at'])
        return cls(**data)


class ModelVersionManager:
    """
    Manages model versions, metadata, and deployment.
    """
    
    def __init__(self, models_dir: Union[str, Path]):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # Subdirectories
        self.checkpoints_dir = self.models_dir / "checkpoints"
        self.metadata_dir = self.models_dir / "metadata"
        self.production_dir = self.models_dir / "production"
        
        for dir_path in [self.checkpoints_dir, self.metadata_dir, self.production_dir]:
            dir_path.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Load model registry
        self.registry_file = self.models_dir / "model_registry.json"
        self._load_registry()
    
    def _load_registry(self):
        """Load model registry from file."""
        if self.registry_file.exists():
            with open(self.registry_file, 'r') as f:
                self.registry = json.load(f)
        else:
            self.registry = {
                'models': {},
                'production_model': None,
                'last_updated': datetime.now().isoformat()
            }
    
    def _save_registry(self):
        """Save model registry to file."""
        self.registry['last_updated'] = datetime.now().isoformat()
        with open(self.registry_file, 'w') as f:
            json.dump(self.registry, f, indent=2)
    
    def register_model(
        self,
        model: Union[ETGT_FRD, HybridXGBoostGNN],
        model_type: str,
        version: str,
        config: Dict,
        training_metrics: Dict,
        description: Optional[str] = None
    ) -> str:
        """
        Register a new model version.
        
        Returns
        -------
        str
            Model ID
        """
        model_id = str(uuid.uuid4())
        
        # Create metadata
        metadata = ModelMetadata(
            model_id=model_id,
            model_type=model_type,
            version=version,
            config=config,
            training_metrics=training_metrics,
            description=description
        )
        
        # Save model checkpoint
        checkpoint_path = self.checkpoints_dir / f"{model_id}.pt"
        
        if model_type == 'etgt_frd':
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': config,
                'training_metrics': training_metrics
            }, checkpoint_path)
        elif model_type == 'hybrid':
            model.save_model(str(checkpoint_path))
        
        # Save metadata
        metadata_path = self.metadata_dir / f"{model_id}.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata.to_dict(), f, indent=2)
        
        # Update registry
        self.registry['models'][model_id] = metadata.to_dict()
        self._save_registry()
        
        self.logger.info(f"Registered model {model_id} ({model_type} v{version})")
        return model_id
    
    def get_model(self, model_id: str) -> Tuple[Union[ETGT_FRD, HybridXGBoostGNN], ModelMetadata]:
        """
        Load model by ID.
        
        Returns
        -------
        Tuple[model, metadata]
        """
        if model_id not in self.registry['models']:
            raise ValueError(f"Model {model_id} not found")
        
        model_info = self.registry['models'][model_id]
        checkpoint_path = self.checkpoints_dir / f"{model_id}.pt"
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for model {model_id}")
        
        # Load model based on type
        if model_info['model_type'] == 'etgt_frd':
            model = ETGT_FRD.from_config(model_info['config'])
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            
        elif model_info['model_type'] == 'hybrid':
            model = HybridXGBoostGNN()
            model.load_model(str(checkpoint_path))
        else:
            raise ValueError(f"Unknown model type: {model_info['model_type']}")
        
        metadata = ModelMetadata.from_dict(model_info)
        
        return model, metadata
    
    def list_models(self, model_type: Optional[str] = None) -> List[Dict]:
        """List all registered models."""
        models = []
        
        for model_id, model_info in self.registry['models'].items():
            if model_type is None or model_info['model_type'] == model_type:
                models.append({
                    'model_id': model_id,
                    'model_type': model_info['model_type'],
                    'version': model_info['version'],
                    'created_at': model_info['created_at'],
                    'metrics': model_info['training_metrics']
                })
        
        # Sort by creation time (newest first)
        models.sort(key=lambda x: x['created_at'], reverse=True)
        return models
    
    def get_best_model(self, metric: str = 'auc_roc', model_type: Optional[str] = None) -> Optional[str]:
        """
        Get best model ID based on metric.
        
        Parameters
        ----------
        metric : str
            Metric to compare ('auc_roc', 'f1_score', etc.)
        model_type : str, optional
            Filter by model type
            
        Returns
        -------
        str or None
            Best model ID
        """
        models = self.list_models(model_type)
        
        if not models:
            return None
        
        best_model = max(
            models,
            key=lambda x: x['metrics'].get(metric, 0)
        )
        
        return best_model['model_id']
    
    def deploy_model(self, model_id: str) -> bool:
        """
        Deploy model to production.
        
        Returns
        -------
        bool
            Success status
        """
        try:
            if model_id not in self.registry['models']:
                raise ValueError(f"Model {model_id} not found")
            
            # Copy to production directory
            checkpoint_path = self.checkpoints_dir / f"{model_id}.pt"
            production_path = self.production_dir / "production_model.pt"
            
            shutil.copy2(checkpoint_path, production_path)
            
            # Copy metadata
            metadata_path = self.metadata_dir / f"{model_id}.json"
            production_metadata_path = self.production_dir / "production_metadata.json"
            shutil.copy2(metadata_path, production_metadata_path)
            
            # Update registry
            self.registry['production_model'] = model_id
            self._save_registry()
            
            self.logger.info(f"Deployed model {model_id} to production")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to deploy model {model_id}: {e}")
            return False
    
    def get_production_model(self) -> Optional[Tuple[Union[ETGT_FRD, HybridXGBoostGNN], ModelMetadata]]:
        """Get currently deployed production model."""
        if not self.registry['production_model']:
            return None
        
        model_id = self.registry['production_model']
        return self.get_model(model_id)
    
    def rollback_model(self, target_model_id: Optional[str] = None) -> bool:
        """
        Rollback to previous model version.
        
        Parameters
        ----------
        target_model_id : str, optional
            Specific model to rollback to, or None for previous version
            
        Returns
        -------
        bool
            Success status
        """
        try:
            if target_model_id is None:
                # Get previous version
                current_model_id = self.registry['production_model']
                if not current_model_id:
                    raise ValueError("No production model to rollback from")
                
                models = self.list_models()
                current_idx = next((i for i, m in enumerate(models) 
                                  if m['model_id'] == current_model_id), -1)
                
                if current_idx <= 0:
                    raise ValueError("No previous version available")
                
                target_model_id = models[current_idx + 1]['model_id']
            
            return self.deploy_model(target_model_id)
            
        except Exception as e:
            self.logger.error(f"Rollback failed: {e}")
            return False
    
    def delete_model(self, model_id: str) -> bool:
        """Delete model from registry."""
        try:
            if model_id not in self.registry['models']:
                raise ValueError(f"Model {model_id} not found")
            
            # Check if it's production model
            if self.registry['production_model'] == model_id:
                raise ValueError("Cannot delete production model")
            
            # Delete files
            checkpoint_path = self.checkpoints_dir / f"{model_id}.pt"
            metadata_path = self.metadata_dir / f"{model_id}.json"
            
            for path in [checkpoint_path, metadata_path]:
                if path.exists():
                    path.unlink()
            
            # Remove from registry
            del self.registry['models'][model_id]
            self._save_registry()
            
            self.logger.info(f"Deleted model {model_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to delete model {model_id}: {e}")
            return False


class ModelTrainingPipeline:
    """
    Complete model training pipeline with versioning.
    """
    
    def __init__(self, config: Dict, models_dir: Union[str, Path]):
        self.config = config
        self.version_manager = ModelVersionManager(models_dir)
        self.trainer = ModelTrainer(config)
        self.evaluator = ModelEvaluator(config)
        self.logger = logging.getLogger(__name__)
    
    def train_and_register_model(
        self,
        model_type: str,
        data: Data,
        version: str,
        description: Optional[str] = None,
        hyperparams: Optional[Dict] = None
    ) -> str:
        """
        Train model and register in version manager.
        
        Returns
        -------
        str
            Model ID
        """
        try:
            # Update config with hyperparameters
            if hyperparams:
                config = self.config.copy()
                config.update(hyperparams)
            else:
                config = self.config
            
            # Train model
            if model_type == 'etgt_frd':
                model, training_metrics = self.trainer.train_etgt_frd(data, config)
            elif model_type == 'hybrid':
                model, training_metrics = self.trainer.train_hybrid_model(data, config)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            # Evaluate model
            eval_metrics = self.evaluator.evaluate_model(model, data)
            training_metrics.update(eval_metrics)
            
            # Register model
            model_id = self.version_manager.register_model(
                model=model,
                model_type=model_type,
                version=version,
                config=config,
                training_metrics=training_metrics,
                description=description
            )
            
            self.logger.info(f"Successfully trained and registered model {model_id}")
            return model_id
            
        except Exception as e:
            self.logger.error(f"Training pipeline failed: {e}")
            raise
    
    def compare_models(self, model_ids: List[str], test_data: Data) -> pd.DataFrame:
        """
        Compare multiple models on test data.
        
        Returns
        -------
        pd.DataFrame
            Comparison results
        """
        results = []
        
        for model_id in model_ids:
            try:
                model, metadata = self.version_manager.get_model(model_id)
                
                # Evaluate
                metrics = self.evaluator.evaluate_model(model, test_data)
                
                result = {
                    'model_id': model_id,
                    'model_type': metadata.model_type,
                    'version': metadata.version,
                    **metrics
                }
                results.append(result)
                
            except Exception as e:
                self.logger.error(f"Failed to evaluate model {model_id}: {e}")
                continue
        
        return pd.DataFrame(results)
    
    def auto_deploy_best_model(self, test_data: Data, metric: str = 'auc_roc') -> bool:
        """
        Automatically deploy best performing model.
        
        Returns
        -------
        bool
            Success status
        """
        try:
            # Get all models
            models = self.version_manager.list_models()
            model_ids = [m['model_id'] for m in models]
            
            if not model_ids:
                self.logger.warning("No models available for deployment")
                return False
            
            # Compare models
            comparison = self.compare_models(model_ids, test_data)
            
            # Find best model
            best_idx = comparison[metric].idxmax()
            best_model_id = comparison.loc[best_idx, 'model_id']
            
            # Deploy
            success = self.version_manager.deploy_model(best_model_id)
            
            if success:
                self.logger.info(f"Auto-deployed best model {best_model_id} with {metric}: {comparison.loc[best_idx, metric]:.4f}")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Auto-deployment failed: {e}")
            return False


if __name__ == "__main__":
    # Quick test
    import torch_geometric.data as gd
    
    # Create dummy config
    config = {
        'model': {
            'hidden_dim': 128,
            'num_heads': 4,
            'num_layers': 3
        },
        'training': {
            'epochs': 10,
            'lr': 0.001
        }
    }
    
    # Create version manager
    vm = ModelVersionManager("test_models")
    
    # Create dummy model
    model = ETGT_FRD(hidden_dim=128, num_heads=4, num_layers=3)
    
    # Register model
    model_id = vm.register_model(
        model=model,
        model_type='etgt_frd',
        version='1.0.0',
        config=config,
        training_metrics={'auc_roc': 0.85, 'f1_score': 0.82},
        description='Test model'
    )
    
    print(f"Registered model: {model_id}")
    
    # List models
    models = vm.list_models()
    print(f"Available models: {len(models)}")
    
    # Get best model
    best_id = vm.get_best_model('auc_roc')
    print(f"Best model ID: {best_id}")
    
    print("Model manager test completed successfully!")
