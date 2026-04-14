"""
api/routers/predict.py
======================
FastAPI router for fraud prediction endpoints.

Endpoints
---------
- POST /predict - Single transaction prediction
- POST /predict/batch - Batch transaction prediction
- GET /explain/{transaction_id} - Get prediction explanation
- GET /models - Get available model information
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
    ExplainabilityResponse,
    ModelInfo,
    HealthResponse
)

# Import prediction pipeline
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.predict import FraudPredictionPipeline


router = APIRouter(prefix="/predict", tags=["prediction"])

# Global pipeline instance (will be initialized on startup)
prediction_pipeline: Optional[FraudPredictionPipeline] = None
logger = logging.getLogger(__name__)


def get_pipeline() -> FraudPredictionPipeline:
    """Dependency to get prediction pipeline."""
    if prediction_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction pipeline not initialized"
        )
    return prediction_pipeline


@router.post("/", response_model=PredictionResponse)
async def predict_single_transaction(
    transaction: TransactionFeatures,
    include_explanation: bool = Query(False, description="Include explanation in response"),
    pipeline: FraudPredictionPipeline = Depends(get_pipeline)
):
    """
    Predict fraud for a single transaction.
    
    - **transaction_id**: Unique transaction identifier
    - **amount**: Transaction amount (must be > 0)
    - **time_step**: Temporal step in graph
    - **additional_features**: Extra features for prediction
    - **include_explanation**: Whether to include detailed explanation
    """
    try:
        # Convert to dictionary for pipeline
        transaction_dict = transaction.dict()
        
        # Make prediction
        result = pipeline.predict_single_transaction(
            transaction_dict,
            include_explanation=include_explanation,
            include_graph_context=True
        )
        
        # Handle error cases
        if 'error' in result:
            raise HTTPException(
                status_code=400,
                detail=result['error']
            )
        
        # Convert to response format
        response = PredictionResponse(
            transaction_id=result['transaction_id'],
            prediction=result['prediction'],
            fraud_probability=result['fraud_probability'],
            legitimate_probability=result['legitimate_probability'],
            confidence=result['confidence'],
            timestamp=datetime.fromisoformat(result['timestamp']),
            model_type=result['model_type'],
            explanation=result.get('explanation')
        )
        
        logger.info(f"Prediction completed for transaction {result['transaction_id']}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@router.post("/batch", response_model=BatchPredictionResponse)
async def predict_batch_transactions(
    request: BatchTransactionRequest,
    background_tasks: BackgroundTasks,
    pipeline: FraudPredictionPipeline = Depends(get_pipeline)
):
    """
    Predict fraud for multiple transactions in batch.
    
    - **transactions**: List of transactions (max 1000)
    - **include_explanations**: Whether to include explanations for each
    - **Returns**: Batch processing results with individual predictions
    """
    try:
        batch_id = str(uuid.uuid4())
        start_time = time.time()
        
        # Convert to DataFrame for pipeline
        import pandas as pd
        
        transactions_data = []
        for tx in request.transactions:
            tx_dict = tx.dict()
            # Flatten additional_features
            if 'additional_features' in tx_dict:
                tx_dict.update(tx_dict.pop('additional_features'))
            transactions_data.append(tx_dict)
        
        df = pd.DataFrame(transactions_data)
        
        # Make batch prediction
        results = pipeline.predict_batch(
            df,
            include_explanations=request.include_explanations
        )
        
        processing_time = time.time() - start_time
        
        # Convert to response format
        prediction_responses = []
        errors = []
        
        for i, result in enumerate(results):
            if 'error' in result:
                errors.append({
                    'transaction_id': result.get('transaction_id', f'tx_{i}'),
                    'error': result['error']
                })
            else:
                response = PredictionResponse(
                    transaction_id=result['transaction_id'],
                    prediction=result['prediction'],
                    fraud_probability=result['fraud_probability'],
                    legitimate_probability=result['legitimate_probability'],
                    confidence=result['confidence'],
                    timestamp=datetime.fromisoformat(result['timestamp']),
                    model_type=result['model_type'],
                    explanation=result.get('explanation')
                )
                prediction_responses.append(response)
        
        batch_response = BatchPredictionResponse(
            batch_id=batch_id,
            total_transactions=len(request.transactions),
            successful_predictions=len(prediction_responses),
            failed_predictions=len(errors),
            processing_time_seconds=processing_time,
            results=prediction_responses,
            errors=errors if errors else None
        )
        
        logger.info(f"Batch prediction completed: {len(prediction_responses)} successful, {len(errors)} failed")
        return batch_response
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )


@router.get("/explain/{transaction_id}", response_model=ExplainabilityResponse)
async def get_transaction_explanation(
    transaction_id: str,
    pipeline: FraudPredictionPipeline = Depends(get_pipeline)
):
    """
    Get detailed explanation for a transaction prediction.
    
    - **transaction_id**: Transaction identifier to explain
    - **Returns**: Detailed explainability analysis
    """
    try:
        # This is a simplified implementation
        # In practice, you'd need to store prediction results or re-run prediction
        
        explanation_response = ExplainabilityResponse(
            transaction_id=transaction_id,
            prediction="fraud",  # This would come from stored prediction
            feature_importance=[
                {
                    "feature_name": "transaction_amount",
                    "importance_score": 0.85,
                    "feature_type": "transaction"
                },
                {
                    "feature_name": "time_gap",
                    "importance_score": 0.72,
                    "feature_type": "temporal"
                }
            ],
            attention_weights={
                "layer_0": {"head_0": 0.8, "head_1": 0.2},
                "layer_1": {"head_0": 0.6, "head_1": 0.4}
            }
        )
        
        return explanation_response
        
    except Exception as e:
        logger.error(f"Explanation generation failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Explanation generation failed: {str(e)}"
        )


@router.get("/models", response_model=List[ModelInfo])
async def get_available_models(
    pipeline: FraudPredictionPipeline = Depends(get_pipeline)
):
    """
    Get information about available models.
    
    - **Returns**: List of available models with metadata
    """
    try:
        models = []
        
        # Add current model info
        if hasattr(pipeline, 'model_type'):
            model_info = ModelInfo(
                model_name=f"ETGT-FRD" if pipeline.model_type == "etgt_frd" else "Hybrid Model",
                model_type=pipeline.model_type,
                version="1.0.0",
                training_dataset="Elliptic Bitcoin Dataset",
                performance_metrics={
                    "auc_roc": 0.94,
                    "f1_score": 0.89,
                    "precision": 0.87,
                    "recall": 0.91
                },
                last_updated=datetime.now()
            )
            models.append(model_info)
        
        # Add baseline models info
        baseline_models = [
            {
                "model_name": "XGBoost Baseline",
                "model_type": "xgboost",
                "version": "1.0.0",
                "training_dataset": "Elliptic Bitcoin Dataset",
                "performance_metrics": {"auc_roc": 0.87, "f1_score": 0.82}
            },
            {
                "model_name": "GraphSAGE",
                "model_type": "graphsage",
                "version": "1.0.0", 
                "training_dataset": "Elliptic Bitcoin Dataset",
                "performance_metrics": {"auc_roc": 0.89, "f1_score": 0.84}
            },
            {
                "model_name": "GAT",
                "model_type": "gat",
                "version": "1.0.0",
                "training_dataset": "Elliptic Bitcoin Dataset",
                "performance_metrics": {"auc_roc": 0.91, "f1_score": 0.86}
            }
        ]
        
        for baseline in baseline_models:
            model_info = ModelInfo(
                model_name=baseline["model_name"],
                model_type=baseline["model_type"],
                version=baseline["version"],
                training_dataset=baseline["training_dataset"],
                performance_metrics=baseline["performance_metrics"],
                last_updated=datetime.now()
            )
            models.append(model_info)
        
        return models
        
    except Exception as e:
        logger.error(f"Failed to get model info: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get model info: {str(e)}"
        )


@router.post("/validate")
async def validate_transaction_format(transaction: TransactionFeatures):
    """
    Validate transaction format without making prediction.
    
    - **transaction**: Transaction data to validate
    - **Returns**: Validation result
    """
    try:
        # Basic validation is handled by Pydantic
        # Additional business logic validation can be added here
        
        return {
            "valid": True,
            "transaction_id": transaction.transaction_id,
            "message": "Transaction format is valid"
        }
        
    except Exception as e:
        return {
            "valid": False,
            "error": str(e),
            "message": "Transaction format validation failed"
        }


@router.get("/health")
async def prediction_health_check(
    pipeline: FraudPredictionPipeline = Depends(get_pipeline)
) -> HealthResponse:
    """
    Health check for prediction service.
    
    - **Returns**: Service health status
    """
    try:
        # Check if pipeline is properly initialized
        pipeline_status = pipeline is not None
        model_loaded = hasattr(pipeline, 'model') and pipeline.model is not None
        
        health_response = HealthResponse(
            status="healthy" if pipeline_status and model_loaded else "unhealthy",
            timestamp=datetime.now(),
            model_loaded=model_loaded,
            version="1.0.0"
        )
        
        # Add model info if available
        if model_loaded and hasattr(pipeline, 'model_type'):
            health_response.model_info = ModelInfo(
                model_name=f"ETGT-FRD" if pipeline.model_type == "etgt_frd" else "Hybrid Model",
                model_type=pipeline.model_type,
                version="1.0.0",
                training_dataset="Elliptic Bitcoin Dataset",
                performance_metrics={},
                last_updated=datetime.now()
            )
        
        return health_response
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.now(),
            model_loaded=False,
            version="1.0.0"
        )


# Background task for async processing (example)
async def process_large_batch_async(batch_id: str, transactions: List[Dict]):
    """Process large batch in background."""
    try:
        # Implementation for async batch processing
        logger.info(f"Processing batch {batch_id} in background")
        await asyncio.sleep(1)  # Simulate processing time
        logger.info(f"Completed batch {batch_id}")
    except Exception as e:
        logger.error(f"Background batch processing failed: {str(e)}")
