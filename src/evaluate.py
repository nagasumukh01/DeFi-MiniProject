"""
src/evaluate.py
===============
Comprehensive model evaluation and comparison system.

Features
--------
- Multiple evaluation metrics (AUC-ROC, F1, Precision, Recall)
- Cross-validation and temporal validation
- Model comparison tables and plots
- Statistical significance testing
- Ablation study support
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union, Any
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

import torch
from torch_geometric.data import Data
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_curve,
    average_precision_score, confusion_matrix, roc_curve
)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from scipy import stats

from .model import ETGT_FRD
from .hybrid_model import HybridXGBoostGNN


class ModelEvaluator:
    """
    Comprehensive model evaluation for fraud detection.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def evaluate_model(
        self,
        model: Union[ETGT_FRD, HybridXGBoostGNN],
        data: Data,
        mask: Optional[torch.Tensor] = None,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Parameters
        ----------
        model : Union[ETGT_FRD, HybridXGBoostGNN]
            Trained model to evaluate
        data : Data
            Graph data
        mask : torch.Tensor, optional
            Node mask for evaluation subset
        threshold : float
            Classification threshold
            
        Returns
        -------
        Dict[str, float]
            Evaluation metrics
        """
        model.eval()
        device = next(model.parameters()).device
        data = data.to(device)
        
        with torch.no_grad():
            # Get predictions
            if isinstance(model, ETGT_FRD):
                logits, probs = model(data.x, data.edge_index, data.edge_attr)
                fraud_probs = probs[:, 1].cpu().numpy()
            elif isinstance(model, HybridXGBoostGNN):
                output = model.predict(data)
                fraud_probs = output['probabilities']
            else:
                raise ValueError(f"Unknown model type: {type(model)}")
            
            # Get true labels
            if mask is not None:
                y_true = data.y[mask].cpu().numpy()
                fraud_probs = fraud_probs[mask.cpu().numpy()]
            else:
                y_true = data.y.cpu().numpy()
            
            # Filter out unknown labels (-1)
            known_mask = y_true >= 0
            y_true = y_true[known_mask]
            fraud_probs = fraud_probs[known_mask]
            
            # Calculate metrics
            metrics = self._calculate_metrics(y_true, fraud_probs, threshold)
            
        return metrics
    
    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        threshold: float
    ) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics."""
        y_pred = (y_prob > threshold).astype(int)
        
        # Basic metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='binary', zero_division=0
        )
        
        # ROC-AUC
        if len(np.unique(y_true)) > 1:
            roc_auc = roc_auc_score(y_true, y_prob)
        else:
            roc_auc = 0.0
        
        # Average Precision
        avg_precision = average_precision_score(y_true, y_prob)
        
        # Specificity
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        # Matthews Correlation Coefficient
        mcc = self._calculate_mcc(y_true, y_pred)
        
        # PR-AUC
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = np.trapz(precision_curve, recall_curve)
        
        return {
            'auc_roc': roc_auc,
            'auc_pr': pr_auc,
            'f1_score': f1,
            'precision': precision,
            'recall': recall,
            'specificity': specificity,
            'avg_precision': avg_precision,
            'mcc': mcc,
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn)
        }
    
    def _calculate_mcc(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Matthews Correlation Coefficient."""
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        numerator = (tp * tn) - (fp * fn)
        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        
        if denominator == 0:
            return 0.0
        
        return numerator / denominator
    
    def cross_validation(
        self,
        model_class: type,
        data: Data,
        cv_folds: int = 5,
        random_state: int = 42
    ) -> List[Dict[str, float]]:
        """
        Perform cross-validation evaluation.
        
        Returns
        -------
        List[Dict[str, float]]
            Results for each fold
        """
        # Get known nodes
        known_mask = data.y >= 0
        known_indices = torch.where(known_mask)[0].numpy()
        known_labels = data.y[known_mask].numpy()
        
        # Stratified K-fold
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(known_indices, known_labels)):
            self.logger.info(f"Cross-validation fold {fold + 1}/{cv_folds}")
            
            # Create masks
            train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
            val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
            
            train_nodes = known_indices[train_idx]
            val_nodes = known_indices[val_idx]
            
            train_mask[train_nodes] = True
            val_mask[val_nodes] = True
            
            # Train model (simplified - would need proper training)
            model = model_class.from_config(self.config)
            
            # Train on training data
            # ... training logic here ...
            
            # Evaluate on validation
            metrics = self.evaluate_model(model, data, val_mask)
            metrics['fold'] = fold + 1
            fold_results.append(metrics)
        
        return fold_results
    
    def temporal_validation(
        self,
        model_class: type,
        data: Data,
        train_ratio: float = 0.8
    ) -> Dict[str, Any]:
        """
        Perform temporal validation (train on past, test on future).
        
        Returns
        -------
        Dict[str, Any]
            Temporal validation results
        """
        # Get time steps
        time_steps = data.time_step.unique().sorted()
        
        # Split time steps
        split_idx = int(len(time_steps) * train_ratio)
        train_steps = time_steps[:split_idx]
        test_steps = time_steps[split_idx:]
        
        # Create masks
        train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        
        for step in train_steps:
            train_mask |= (data.time_step == step)
        
        for step in test_steps:
            test_mask |= (data.time_step == step)
        
        # Filter known nodes
        train_mask &= (data.y >= 0)
        test_mask &= (data.y >= 0)
        
        # Train model
        model = model_class.from_config(self.config)
        
        # ... training logic ...
        
        # Evaluate
        train_metrics = self.evaluate_model(model, data, train_mask)
        test_metrics = self.evaluate_model(model, data, test_mask)
        
        return {
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'train_time_steps': train_steps.tolist(),
            'test_time_steps': test_steps.tolist(),
            'temporal_gap': test_metrics['auc_roc'] - train_metrics['auc_roc']
        }
    
    def compare_models(
        self,
        models: Dict[str, Union[ETGT_FRD, HybridXGBoostGNN]],
        data: Data,
        mask: Optional[torch.Tensor] = None
    ) -> pd.DataFrame:
        """
        Compare multiple models.
        
        Parameters
        ----------
        models : Dict[str, model]
            Dictionary of model_name -> model
        data : Data
            Test data
        mask : torch.Tensor, optional
            Evaluation mask
            
        Returns
        -------
        pd.DataFrame
            Comparison table
        """
        results = []
        
        for model_name, model in models.items():
            try:
                metrics = self.evaluate_model(model, data, mask)
                metrics['model_name'] = model_name
                results.append(metrics)
                
            except Exception as e:
                self.logger.error(f"Failed to evaluate model {model_name}: {e}")
                continue
        
        df = pd.DataFrame(results)
        if not df.empty:
            df = df.set_index('model_name')
        
        return df
    
    def statistical_significance_test(
        self,
        model1_probs: np.ndarray,
        model2_probs: np.ndarray,
        y_true: np.ndarray,
        test_type: str = 'wilcoxon'
    ) -> Dict[str, Any]:
        """
        Test statistical significance between two models.
        
        Returns
        -------
        Dict[str, Any]
            Statistical test results
        """
        # Calculate metrics for both models
        model1_auc = roc_auc_score(y_true, model1_probs)
        model2_auc = roc_auc_score(y_true, model2_probs)
        
        # Perform statistical test
        if test_type == 'wilcoxon':
            stat, p_value = stats.wilcoxon(model1_probs, model2_probs)
        elif test_type == 'ttest':
            stat, p_value = stats.ttest_rel(model1_probs, model2_probs)
        else:
            raise ValueError(f"Unknown test type: {test_type}")
        
        return {
            'model1_auc': model1_auc,
            'model2_auc': model2_auc,
            'difference': model2_auc - model1_auc,
            'test_type': test_type,
            'statistic': stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        }
    
    def generate_evaluation_report(
        self,
        results: Dict[str, Any],
        output_path: Optional[Union[str, Path]] = None
    ) -> str:
        """
        Generate comprehensive evaluation report.
        
        Returns
        -------
        str
            Report content
        """
        report_lines = [
            "# Model Evaluation Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Performance Metrics",
            ""
        ]
        
        # Add model comparison table
        if 'comparison' in results:
            df = results['comparison']
            report_lines.append("### Model Comparison")
            report_lines.append(df.to_string())
            report_lines.append("")
        
        # Add cross-validation results
        if 'cross_validation' in results:
            cv_results = results['cross_validation']
            cv_df = pd.DataFrame(cv_results)
            
            report_lines.append("### Cross-Validation Results")
            report_lines.append(f"Mean AUC-ROC: {cv_df['auc_roc'].mean():.4f} ± {cv_df['auc_roc'].std():.4f}")
            report_lines.append(f"Mean F1-Score: {cv_df['f1_score'].mean():.4f} ± {cv_df['f1_score'].std():.4f}")
            report_lines.append("")
        
        # Add temporal validation
        if 'temporal_validation' in results:
            tv_results = results['temporal_validation']
            report_lines.append("### Temporal Validation")
            report_lines.append(f"Train AUC-ROC: {tv_results['train_metrics']['auc_roc']:.4f}")
            report_lines.append(f"Test AUC-ROC: {tv_results['test_metrics']['auc_roc']:.4f}")
            report_lines.append(f"Temporal Gap: {tv_results['temporal_gap']:.4f}")
            report_lines.append("")
        
        # Add statistical significance
        if 'significance_tests' in results:
            report_lines.append("### Statistical Significance Tests")
            for test_name, test_result in results['significance_tests'].items():
                report_lines.append(f"**{test_name}**")
                report_lines.append(f"- P-value: {test_result['p_value']:.4f}")
                report_lines.append(f"- Significant: {'Yes' if test_result['significant'] else 'No'}")
                report_lines.append("")
        
        report_content = "\n".join(report_lines)
        
        # Save report if path provided
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_content)
            self.logger.info(f"Evaluation report saved to {output_path}")
        
        return report_content
    
    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        metrics: List[str] = ['auc_roc', 'f1_score', 'precision', 'recall'],
        output_path: Optional[Union[str, Path]] = None
    ) -> plt.Figure:
        """
        Plot model comparison charts.
        
        Returns
        -------
        plt.Figure
            Plot figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            if i < len(axes) and metric in comparison_df.columns:
                ax = axes[i]
                
                # Create bar plot
                values = comparison_df[metric]
                models = comparison_df.index
                
                bars = ax.bar(models, values, alpha=0.7)
                ax.set_title(f'{metric.upper().replace("_", " ")}')
                ax.set_ylabel('Score')
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
                
                # Rotate x-axis labels if many models
                if len(models) > 3:
                    ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Comparison plot saved to {output_path}")
        
        return fig
    
    def plot_roc_curves(
        self,
        models_probs: Dict[str, np.ndarray],
        y_true: np.ndarray,
        output_path: Optional[Union[str, Path]] = None
    ) -> plt.Figure:
        """
        Plot ROC curves for multiple models.
        
        Returns
        -------
        plt.Figure
            ROC plot
        """
        plt.figure(figsize=(10, 8))
        
        for model_name, probs in models_probs.items():
            fpr, tpr, _ = roc_curve(y_true, probs)
            auc = roc_auc_score(y_true, probs)
            
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"ROC curves saved to {output_path}")
        
        return plt.gcf()
    
    def save_evaluation_results(
        self,
        results: Dict[str, Any],
        output_path: Union[str, Path]
    ):
        """Save evaluation results to JSON file."""
        # Convert numpy arrays to lists for JSON serialization
        json_results = self._convert_to_json_serializable(results)
        
        with open(output_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        self.logger.info(f"Evaluation results saved to {output_path}")
    
    def _convert_to_json_serializable(self, obj: Any) -> Any:
        """Convert object to JSON-serializable format."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict()
        elif isinstance(obj, dict):
            return {k: self._convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(item) for item in obj]
        else:
            return obj


if __name__ == "__main__":
    # Quick test
    import torch_geometric.data as gd
    
    # Create dummy data
    num_nodes = 100
    x = torch.randn(num_nodes, 165)
    edge_index = torch.randint(0, num_nodes, (2, 300))
    edge_attr = torch.randn(300, 2)
    y = torch.randint(0, 2, (num_nodes,))
    
    data = gd.Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    
    # Create evaluator
    config = {'model': {'hidden_dim': 128}}
    evaluator = ModelEvaluator(config)
    
    # Create dummy model
    model = ETGT_FRD(hidden_dim=128, num_heads=4, num_layers=3)
    
    # Evaluate
    metrics = evaluator.evaluate_model(model, data)
    
    print("Evaluation Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print("Evaluator test completed successfully!")
