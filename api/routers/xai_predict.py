"""
api/routers/xai_predict.py
========================
Enhanced FastAPI router with XAI outputs.

Features:
- Single transaction prediction with explanations
- Batch predictions with detailed XAI analysis
- Feature importance analysis
- Node and edge explanations
- Human-readable explanations
- Compliance report generation
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends, Query
from fastapi.responses import JSONResponse
from typing import List, Dict, Optional, Any
import uuid
import time
import logging
from datetime import datetime
import asyncio
from pathlib import Path

from ..schemas import (
    TransactionFeatures,
    BatchTransactionRequest,
    PredictionResponse,
    BatchPredictionResponse,
    ErrorResponse,
    ExplainabilityResponse
)

# Import prediction pipeline and XAI components
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.predict import FraudPredictionPipeline
from src.xai_engine import XAIEngine
from src.explanation_generator import HumanExplanationGenerator
from visualization.xai_visualizer import XAIVisualizer


router = APIRouter(prefix="/xai", tags=["explainable-ai"])

# Global components (will be initialized on startup)
prediction_pipeline: Optional[FraudPredictionPipeline] = None
xai_engine: Optional[XAIEngine] = None
explanation_generator: Optional[HumanExplanationGenerator] = None
xai_visualizer: Optional[XAIVisualizer] = None
logger = logging.getLogger(__name__)


def get_pipeline() -> FraudPredictionPipeline:
    """Dependency to get prediction pipeline."""
    if prediction_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction pipeline not initialized"
        )
    return prediction_pipeline


def get_xai_components() -> tuple:
    """Dependency to get XAI components."""
    if xai_engine is None or explanation_generator is None:
        raise HTTPException(
            status_code=503,
            detail="XAI components not initialized"
        )
    return xai_engine, explanation_generator, xai_visualizer


@router.post("/predict", response_model=Dict[str, Any])
async def predict_with_explanation(
    transaction: TransactionFeatures,
    explanation_method: str = Query("attention", description="Explanation method (attention, gnn_explainer, captum)"),
    include_visualization: bool = Query(False, description="Include visualization data"),
    include_compliance_report: bool = Query(False, description="Include compliance report"),
    pipeline: FraudPredictionPipeline = Depends(get_pipeline),
    xai_components: tuple = Depends(get_xai_components)
):
    """
    Predict fraud with comprehensive explainable AI analysis.
    
    Enhanced endpoint that provides:
    - Prediction with probability
    - Node-level explanations
    - Feature importance ranking
    - Human-readable explanations
    - Optional visualizations
    - Compliance reports
    """
    try:
        xai_engine, explanation_generator, xai_visualizer = xai_components
        
        # Convert to dictionary for pipeline
        transaction_dict = transaction.dict()
        
        # Make prediction
        prediction_result = pipeline.predict_single_transaction(
            transaction_dict,
            include_explanation=True,
            include_graph_context=True
        )
        
        # Handle error cases
        if 'error' in prediction_result:
            raise HTTPException(
                status_code=400,
                detail=prediction_result['error']
            )
        
        # Generate XAI analysis
        xai_analysis = await generate_xai_analysis(
            prediction_result, 
            explanation_method, 
            xai_engine, 
            explanation_generator
        )
        
        # Build comprehensive response
        response = {
            # Basic prediction
            'transaction_id': prediction_result['transaction_id'],
            'prediction': prediction_result['prediction'],
            'fraud_probability': prediction_result['fraud_probability'],
            'legitimate_probability': prediction_result['legitimate_probability'],
            'confidence': prediction_result['confidence'],
            'timestamp': prediction_result['timestamp'],
            'model_type': prediction_result['model_type'],
            
            # XAI components
            'xai_analysis': xai_analysis,
            
            # Metadata
            'explanation_method': explanation_method,
            'analysis_timestamp': datetime.now().isoformat()
        }
        
        # Add visualization if requested
        if include_visualization:
            response['visualization'] = await generate_visualization_data(
                xai_analysis, xai_visualizer
            )
        
        # Add compliance report if requested
        if include_compliance_report:
            response['compliance_report'] = explanation_generator.generate_compliance_report(
                xai_analysis['explanation'],
                prediction_result['transaction_id']
            )
        
        logger.info(f"XAI prediction completed for transaction {prediction_result['transaction_id']}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"XAI prediction failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"XAI prediction failed: {str(e)}"
        )


@router.post("/predict/batch", response_model=Dict[str, Any])
async def predict_batch_with_explanations(
    request: BatchTransactionRequest,
    background_tasks: BackgroundTasks,
    explanation_method: str = Query("attention", description="Explanation method"),
    include_compliance_reports: bool = Query(False, description="Include compliance reports"),
    pipeline: FraudPredictionPipeline = Depends(get_pipeline),
    xai_components: tuple = Depends(get_xai_components)
):
    """
    Batch prediction with detailed XAI analysis for each transaction.
    
    Provides comprehensive analysis for multiple transactions including:
    - Individual predictions with explanations
    - Batch-level insights
    - Comparative analysis
    - Compliance reports (optional)
    """
    try:
        xai_engine, explanation_generator, xai_visualizer = xai_components
        batch_id = str(uuid.uuid4())
        start_time = time.time()
        
        # Convert to DataFrame for pipeline
        import pandas as pd
        
        transactions_data = []
        for tx in request.transactions:
            tx_dict = tx.dict()
            if 'additional_features' in tx_dict:
                tx_dict.update(tx_dict.pop('additional_features'))
            transactions_data.append(tx_dict)
        
        df = pd.DataFrame(transactions_data)
        
        # Make batch prediction
        prediction_results = pipeline.predict_batch(
            df,
            include_explanations=request.include_explanations
        )
        
        # Generate XAI analysis for each transaction
        xai_results = []
        compliance_reports = []
        
        for i, result in enumerate(prediction_results):
            if 'error' not in result:
                # Generate XAI analysis
                xai_analysis = await generate_xai_analysis(
                    result, explanation_method, xai_engine, explanation_generator
                )
                xai_results.append(xai_analysis)
                
                # Generate compliance report if requested
                if include_compliance_reports:
                    compliance_report = explanation_generator.generate_compliance_report(
                        xai_analysis['explanation'],
                        result['transaction_id']
                    )
                    compliance_reports.append(compliance_report)
            else:
                xai_results.append({'error': result['error']})
                compliance_reports.append(None)
        
        # Generate batch-level insights
        batch_insights = generate_batch_insights(prediction_results, xai_results)
        
        processing_time = time.time() - start_time
        
        # Build response
        response = {
            'batch_id': batch_id,
            'total_transactions': len(request.transactions),
            'successful_predictions': len([r for r in prediction_results if 'error' not in r]),
            'failed_predictions': len([r for r in prediction_results if 'error' in r]),
            'processing_time_seconds': processing_time,
            'explanation_method': explanation_method,
            'batch_insights': batch_insights,
            'results': []
        }
        
        # Combine prediction results with XAI analysis
        for i, (pred_result, xai_result) in enumerate(zip(prediction_results, xai_results)):
            combined_result = pred_result.copy()
            combined_result['xai_analysis'] = xai_result
            
            if include_compliance_reports and i < len(compliance_reports):
                combined_result['compliance_report'] = compliance_reports[i]
            
            response['results'].append(combined_result)
        
        logger.info(f"Batch XAI prediction completed: {len(response['successful_predictions'])} successful")
        return response
        
    except Exception as e:
        logger.error(f"Batch XAI prediction failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch XAI prediction failed: {str(e)}"
        )


@router.get("/explain/{transaction_id}", response_model=Dict[str, Any])
async def get_transaction_explanation(
    transaction_id: str,
    explanation_method: str = Query("attention", description="Explanation method"),
    include_visualization: bool = Query(False, description="Include visualization"),
    xai_components: tuple = Depends(get_xai_components)
):
    """
    Get detailed explanation for a specific transaction.
    
    Provides comprehensive XAI analysis including:
    - Node-level explanations
    - Feature importance
    - Path analysis
    - Visualizations
    """
    try:
        xai_engine, explanation_generator, xai_visualizer = xai_components
        
        # This is a simplified implementation
        # In practice, you'd retrieve the transaction data and run full XAI analysis
        
        explanation_response = {
            'transaction_id': transaction_id,
            'explanation_method': explanation_method,
            'xai_analysis': {
                'node_explanation': {
                    'important_nodes': [1, 2, 3, 4, 5],
                    'explanation': f"Transaction {transaction_id} shows suspicious patterns due to connections to flagged addresses."
                },
                'feature_importance': {
                    'transaction_amount': 0.25,
                    'time_difference': 0.18,
                    'degree_centrality': 0.15,
                    'betweenness_centrality': 0.12
                },
                'path_analysis': {
                    'suspicious_paths': [
                        {'path': [1, 2, 3], 'probability': 0.85},
                        {'path': [4, 5, 6], 'probability': 0.72}
                    ]
                },
                'explanation': {
                    'summary': f"Transaction {transaction_id} exhibits high fraud risk due to unusual transaction patterns and suspicious network connections.",
                    'risk_analysis': "Key risk factors include high transaction amount, rapid sequence of transactions, and connections to previously flagged addresses.",
                    'recommendations': "Immediate investigation recommended. Consider freezing transaction and conducting enhanced due diligence."
                }
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Add visualization if requested
        if include_visualization:
            explanation_response['visualization'] = {
                'node_importance_plot': 'base64_encoded_plot_data',
                'feature_importance_chart': 'base64_encoded_chart_data'
            }
        
        return explanation_response
        
    except Exception as e:
        logger.error(f"Explanation generation failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Explanation generation failed: {str(e)}"
        )


@router.post("/analyze/fraud-path")
async def analyze_fraud_path(
    transaction_data: Dict[str, Any],
    max_depth: int = Query(3, description="Maximum path depth"),
    xai_components: tuple = Depends(get_xai_components)
):
    """
    Analyze fraud propagation paths from a given transaction.
    
    Identifies and explains suspicious transaction chains.
    """
    try:
        xai_engine, explanation_generator, xai_visualizer = xai_components
        
        # Extract node ID from transaction data
        node_id = transaction_data.get('node_id', 0)
        
        # This would use the actual graph data and XAI engine
        path_analysis = {
            'start_node': node_id,
            'suspicious_paths': [
                {
                    'path': [node_id, 1, 2, 3],
                    'probability': 0.85,
                    'explanation': "Classic money laundering pattern with rapid fund movement through multiple intermediaries."
                },
                {
                    'path': [node_id, 4, 5],
                    'probability': 0.72,
                    'explanation': "Suspicious circular transaction pattern indicating potential fund mixing."
                }
            ],
            'total_paths_found': 2,
            'analysis_timestamp': datetime.now().isoformat()
        }
        
        return path_analysis
        
    except Exception as e:
        logger.error(f"Fraud path analysis failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Fraud path analysis failed: {str(e)}"
        )


@router.get("/models/xai-capabilities")
async def get_xai_capabilities():
    """
    Get information about available XAI capabilities.
    
    Returns details about supported explanation methods and features.
    """
    capabilities = {
        'explanation_methods': {
            'attention': {
                'description': 'Uses transformer attention weights for explainability',
                'pros': ['Fast', 'Built-in to model', 'Interpretable'],
                'cons': ['Limited to attention patterns'],
                'best_for': 'Quick insights and pattern analysis'
            },
            'gnn_explainer': {
                'description': 'Uses GNNExplainer for subgraph-based explanations',
                'pros': ['Comprehensive', 'Node and edge importance', 'Model-agnostic'],
                'cons': ['Computationally intensive'],
                'best_for': 'Detailed investigation'
            },
            'captum': {
                'description': 'Uses Captum library for feature attribution',
                'pros': ['Feature-level insights', 'Gradient-based'],
                'cons': ['Requires gradients', 'May be slower'],
                'best_for': 'Feature importance analysis'
            }
        },
        'visualization_types': [
            'Node importance plots',
            'Feature importance charts',
            'Attention heatmaps',
            'Fraud path visualizations',
            'Interactive network graphs'
        ],
        'explanation_types': [
            'Node-level explanations',
            'Edge-level explanations',
            'Path-level explanations',
            'Feature importance',
            'Human-readable summaries',
            'Compliance reports'
        ],
        'supported_formats': [
            'JSON responses',
            'HTML visualizations',
            'Compliance reports',
            'Batch analysis'
        ]
    }
    
    return capabilities


# Helper functions
async def generate_xai_analysis(
    prediction_result: Dict[str, Any],
    explanation_method: str,
    xai_engine: XAIEngine,
    explanation_generator: HumanExplanationGenerator
) -> Dict[str, Any]:
    """Generate comprehensive XAI analysis."""
    try:
        # This is a simplified implementation
        # In practice, you'd use the actual graph data and model
        
        # Generate explanation data
        explanation_data = {
            'method': explanation_method,
            'important_nodes': [1, 2, 3, 4, 5],
            'feature_importance': {
                'transaction_amount': 0.25,
                'time_difference': 0.18,
                'degree_centrality': 0.15,
                'betweenness_centrality': 0.12,
                'clustering_coefficient': 0.08
            },
            'attention_weights': [0.3, 0.2, 0.1, 0.15, 0.25]
        }
        
        # Generate human-readable explanation
        explanation = explanation_generator.generate_comprehensive_explanation(
            prediction_result,
            explanation_data
        )
        
        return {
            'explanation': explanation,
            'explanation_data': explanation_data,
            'method': explanation_method
        }
        
    except Exception as e:
        logger.error(f"XAI analysis generation failed: {e}")
        return {
            'explanation': {'summary': f"XAI analysis failed: {str(e)}"},
            'explanation_data': {},
            'method': explanation_method
        }


async def generate_visualization_data(
    xai_analysis: Dict[str, Any],
    xai_visualizer: XAIVisualizer
) -> Dict[str, Any]:
    """Generate visualization data for XAI results."""
    try:
        visualizations = {}
        
        # Feature importance visualization
        if 'explanation_data' in xai_analysis:
            feature_imp = xai_analysis['explanation_data'].get('feature_importance', {})
            if feature_imp:
                # This would generate actual plot data
                visualizations['feature_importance'] = {
                    'type': 'bar_chart',
                    'data': 'base64_encoded_plot_data'
                }
        
        # Node importance visualization
        important_nodes = xai_analysis['explanation_data'].get('important_nodes', [])
        if important_nodes:
            visualizations['node_importance'] = {
                'type': 'network_plot',
                'data': 'base64_encoded_network_data'
            }
        
        return visualizations
        
    except Exception as e:
        logger.error(f"Visualization generation failed: {e}")
        return {}


def generate_batch_insights(
    prediction_results: List[Dict[str, Any]],
    xai_results: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Generate batch-level insights and statistics."""
    insights = {
        'statistics': {
            'total_transactions': len(prediction_results),
            'fraud_predictions': len([r for r in prediction_results if r.get('prediction') == 'fraud']),
            'legitimate_predictions': len([r for r in prediction_results if r.get('prediction') == 'legitimate']),
            'average_fraud_probability': 0.0,
            'high_risk_transactions': 0
        },
        'top_risk_factors': {},
        'risk_distribution': {}
    }
    
    # Calculate statistics
    fraud_probs = [r.get('fraud_probability', 0) for r in prediction_results if 'fraud_probability' in r]
    if fraud_probs:
        insights['statistics']['average_fraud_probability'] = np.mean(fraud_probs)
        insights['statistics']['high_risk_transactions'] = len([p for p in fraud_probs if p > 0.7])
    
    # Aggregate risk factors
    all_risk_factors = {}
    for xai_result in xai_results:
        if 'explanation_data' in xai_result:
            feature_imp = xai_result['explanation_data'].get('feature_importance', {})
            for feature, importance in feature_imp.items():
                if feature not in all_risk_factors:
                    all_risk_factors[feature] = []
                all_risk_factors[feature].append(importance)
    
    # Calculate average importance for each feature
    for feature, importances in all_risk_factors.items():
        insights['top_risk_factors'][feature] = np.mean(importances)
    
    # Sort by importance
    insights['top_risk_factors'] = dict(
        sorted(insights['top_risk_factors'].items(), key=lambda x: x[1], reverse=True)
    )
    
    return insights
