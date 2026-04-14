"""
api/schemas.py
=============
Pydantic schemas for API request/response validation.

Defines data models for:
- Transaction prediction requests
- Batch prediction requests
- API responses
- Error responses
"""

from pydantic import BaseModel, Field, validator
from typing import List, Dict, Optional, Union, Any
from datetime import datetime
from enum import Enum


class PredictionType(str, Enum):
    """Prediction type enumeration."""
    FRAUD = "fraud"
    LEGITIMATE = "legitimate"
    UNKNOWN = "unknown"


class RiskLevel(str, Enum):
    """Risk level enumeration."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TransactionFeatures(BaseModel):
    """Transaction features schema."""
    transaction_id: Optional[str] = Field(None, description="Unique transaction identifier")
    amount: float = Field(..., gt=0, description="Transaction amount")
    timestamp: Optional[int] = Field(None, description="Transaction timestamp")
    time_step: Optional[int] = Field(None, ge=0, description="Time step in temporal graph")
    sender_address: Optional[str] = Field(None, description="Sender wallet address")
    receiver_address: Optional[str] = Field(None, description="Receiver wallet address")
    
    # Additional features (flexible for different datasets)
    additional_features: Dict[str, Union[float, int, str]] = Field(
        default_factory=dict, description="Additional transaction features"
    )
    
    @validator('additional_features', pre=True)
    def validate_features(cls, v):
        """Validate additional features."""
        if v is None:
            return {}
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "transaction_id": "tx_12345",
                "amount": 1000.50,
                "timestamp": 1640995200,
                "time_step": 25,
                "sender_address": "0x1234...",
                "receiver_address": "0x5678...",
                "additional_features": {
                    "feature0": 0.5,
                    "feature1": -0.3,
                    "feature2": 1.2
                }
            }
        }


class BatchTransactionRequest(BaseModel):
    """Batch transaction prediction request."""
    transactions: List[TransactionFeatures] = Field(
        ..., min_items=1, max_items=1000, description="List of transactions to predict"
    )
    include_explanations: bool = Field(
        default=False, description="Whether to include explanations for each prediction"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "transactions": [
                    {
                        "transaction_id": "tx_001",
                        "amount": 1000.0,
                        "time_step": 25,
                        "additional_features": {"feature0": 0.5}
                    },
                    {
                        "transaction_id": "tx_002", 
                        "amount": 2500.0,
                        "time_step": 26,
                        "additional_features": {"feature0": -0.2}
                    }
                ],
                "include_explanations": True
            }
        }


class PredictionExplanation(BaseModel):
    """Prediction explanation schema."""
    summary: str = Field(..., description="Summary of prediction explanation")
    key_factors: List[str] = Field(..., description="Key factors influencing the prediction")
    risk_level: RiskLevel = Field(..., description="Risk level assessment")
    confidence_factors: Optional[Dict[str, float]] = Field(
        None, description="Confidence factors for different aspects"
    )
    model_attention: Optional[Dict[str, Any]] = Field(
        None, description="Model attention information"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "summary": "This transaction has a 85% probability of being fraudulent.",
                "key_factors": [
                    "High transaction amount",
                    "Unusual timing pattern",
                    "Connected to high-risk addresses"
                ],
                "risk_level": "high",
                "confidence_factors": {
                    "amount_risk": 0.8,
                    "temporal_risk": 0.6,
                    "network_risk": 0.9
                }
            }
        }


class PredictionResponse(BaseModel):
    """Single transaction prediction response."""
    transaction_id: str = Field(..., description="Transaction identifier")
    prediction: PredictionType = Field(..., description="Fraud/Legitimate prediction")
    fraud_probability: float = Field(..., ge=0, le=1, description="Probability of fraud")
    legitimate_probability: float = Field(..., ge=0, le=1, description="Probability of legitimate")
    confidence: float = Field(..., ge=0, le=1, description="Overall confidence score")
    timestamp: datetime = Field(..., description="Prediction timestamp")
    model_type: str = Field(..., description="Type of model used")
    explanation: Optional[PredictionExplanation] = Field(None, description="Prediction explanation")
    
    @validator('legitimate_probability')
    def validate_probabilities(cls, v, values):
        """Validate that probabilities sum to 1."""
        if 'fraud_probability' in values:
            fraud_prob = values['fraud_probability']
            if abs(fraud_prob + v - 1.0) > 0.01:
                raise ValueError("Probabilities must sum to approximately 1.0")
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "transaction_id": "tx_12345",
                "prediction": "fraud",
                "fraud_probability": 0.85,
                "legitimate_probability": 0.15,
                "confidence": 0.85,
                "timestamp": "2024-01-01T12:00:00Z",
                "model_type": "etgt_frd",
                "explanation": {
                    "summary": "High fraud risk detected",
                    "key_factors": ["Unusual amount", "Suspicious timing"],
                    "risk_level": "high"
                }
            }
        }


class BatchPredictionResponse(BaseModel):
    """Batch transaction prediction response."""
    batch_id: str = Field(..., description="Batch processing identifier")
    total_transactions: int = Field(..., description="Total number of transactions processed")
    successful_predictions: int = Field(..., description="Number of successful predictions")
    failed_predictions: int = Field(..., description="Number of failed predictions")
    processing_time_seconds: float = Field(..., description="Total processing time in seconds")
    results: List[PredictionResponse] = Field(..., description="Prediction results")
    errors: Optional[List[Dict[str, Any]]] = Field(None, description="Processing errors")
    
    class Config:
        schema_extra = {
            "example": {
                "batch_id": "batch_12345",
                "total_transactions": 100,
                "successful_predictions": 98,
                "failed_predictions": 2,
                "processing_time_seconds": 2.5,
                "results": [
                    {
                        "transaction_id": "tx_001",
                        "prediction": "legitimate",
                        "fraud_probability": 0.15,
                        "legitimate_probability": 0.85,
                        "confidence": 0.85,
                        "timestamp": "2024-01-01T12:00:00Z",
                        "model_type": "etgt_frd"
                    }
                ],
                "errors": [
                    {
                        "transaction_id": "tx_099",
                        "error": "Invalid feature format"
                    }
                ]
            }
        }


class ModelInfo(BaseModel):
    """Model information schema."""
    model_name: str = Field(..., description="Model name")
    model_type: str = Field(..., description="Model type (etgt_frd, hybrid, etc.)")
    version: str = Field(..., description="Model version")
    training_dataset: str = Field(..., description="Dataset used for training")
    performance_metrics: Dict[str, float] = Field(..., description="Performance metrics")
    last_updated: datetime = Field(..., description="Last model update timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "model_name": "ETGT-FRD v2.0",
                "model_type": "etgt_frd",
                "version": "2.0.1",
                "training_dataset": "Elliptic Bitcoin Dataset",
                "performance_metrics": {
                    "auc_roc": 0.94,
                    "f1_score": 0.89,
                    "precision": 0.87,
                    "recall": 0.91
                },
                "last_updated": "2024-01-01T00:00:00Z"
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    timestamp: datetime = Field(..., description="Health check timestamp")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_info: Optional[ModelInfo] = Field(None, description="Loaded model information")
    version: str = Field(..., description="API version")
    
    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "timestamp": "2024-01-01T12:00:00Z",
                "model_loaded": True,
                "model_info": {
                    "model_name": "ETGT-FRD v2.0",
                    "model_type": "etgt_frd",
                    "version": "2.0.1"
                },
                "version": "1.0.0"
            }
        }


class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
    timestamp: datetime = Field(..., description="Error timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Invalid transaction amount",
                "details": {
                    "field": "amount",
                    "value": -100.0,
                    "constraint": "must be greater than 0"
                },
                "timestamp": "2024-01-01T12:00:00Z"
            }
        }


class FeatureImportance(BaseModel):
    """Feature importance schema."""
    feature_name: str = Field(..., description="Feature name")
    importance_score: float = Field(..., ge=0, le=1, description="Importance score")
    feature_type: str = Field(..., description="Feature type (temporal, graph, etc.)")
    
    class Config:
        schema_extra = {
            "example": {
                "feature_name": "transaction_amount",
                "importance_score": 0.85,
                "feature_type": "transaction"
            }
        }


class ExplainabilityResponse(BaseModel):
    """Explainability response schema."""
    transaction_id: str = Field(..., description="Transaction identifier")
    prediction: PredictionType = Field(..., description="Model prediction")
    feature_importance: List[FeatureImportance] = Field(..., description="Feature importance ranking")
    attention_weights: Optional[Dict[str, Any]] = Field(None, description="Model attention weights")
    similar_transactions: Optional[List[Dict[str, Any]]] = Field(None, description="Similar transactions")
    fraud_ring_analysis: Optional[Dict[str, Any]] = Field(None, description="Fraud ring analysis")
    
    class Config:
        schema_extra = {
            "example": {
                "transaction_id": "tx_12345",
                "prediction": "fraud",
                "feature_importance": [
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
                "attention_weights": {
                    "layer_0": {"head_0": 0.8, "head_1": 0.2}
                }
            }
        }
