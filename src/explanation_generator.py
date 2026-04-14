"""
src/explanation_generator.py
=============================
Human-Readable Explanation Generation System.

Core Features:
- Template-based explanation generation
- Context-aware explanation synthesis
- Risk factor identification and prioritization
- Natural language explanation for fraud patterns
- Compliance-friendly explanation formats
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from datetime import datetime
import re


class HumanExplanationGenerator:
    """
    Advanced human-readable explanation generator for fraud detection.
    
    Generates explanations that are:
    1. Interpretable by non-technical users
    2. Actionable for compliance teams
    3. Detailed enough for investigation
    4. Consistent and reliable
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Explanation templates for different risk levels
        self.templates = {
            'critical_risk': {
                'opening': [
                    "CRITICAL: High-confidence fraud detection in transaction {node_id}.",
                    "ALERT: Transaction {node_id} exhibits multiple high-risk indicators.",
                    "WARNING: Strong evidence of fraudulent activity in transaction {node_id}."
                ],
                'risk_factors': [
                    "Critical risk factors identified: {factors}.",
                    "Multiple red flags detected: {factors}.",
                    "Suspicious patterns include: {factors}."
                ],
                'recommendation': [
                    "Immediate investigation and possible transaction freeze recommended.",
                    "Urgent compliance review required for this transaction.",
                    "Priority investigation needed - potential money laundering detected."
                ]
            },
            'high_risk': {
                'opening': [
                    "HIGH RISK: Transaction {node_id} shows strong fraud indicators.",
                    "SUSPICIOUS: Transaction {node_id} requires immediate review.",
                    "ATTENTION: Multiple risk factors detected in transaction {node_id}."
                ],
                'risk_factors': [
                    "Key risk factors: {factors}.",
                    "Suspicious patterns observed: {factors}.",
                    "Risk indicators include: {factors}."
                ],
                'recommendation': [
                    "Enhanced due diligence recommended for this transaction.",
                    "Compliance team should review this transaction promptly.",
                    "Further investigation advised before transaction completion."
                ]
            },
            'medium_risk': {
                'opening': [
                    "MODERATE RISK: Transaction {node_id} shows some concerning patterns.",
                    "CAUTION: Transaction {node_id} requires additional review.",
                    "NOTICE: Some risk indicators present in transaction {node_id}."
                ],
                'risk_factors': [
                    "Moderate risk factors: {factors}.",
                    "Some concerns identified: {factors}.",
                    "Risk indicators include: {factors}."
                ],
                'recommendation': [
                    "Standard review process recommended.",
                    "Routine compliance check advised.",
                    "Monitor for additional suspicious activity."
                ]
            },
            'low_risk': {
                'opening': [
                    "LOW RISK: Transaction {node_id} appears normal.",
                    "CLEAR: Transaction {node_id} shows standard patterns.",
                    "NORMAL: No significant risk factors in transaction {node_id}."
                ],
                'risk_factors': [
                    "Normal transaction patterns: {factors}.",
                    "Standard characteristics: {factors}.",
                    "No concerning indicators: {factors}."
                ],
                'recommendation': [
                    "No action required - transaction appears legitimate.",
                    "Standard processing recommended.",
                    "Continue normal monitoring."
                ]
            }
        }
        
        # Risk factor descriptions
        self.risk_factor_descriptions = {
            'high_amount': "unusually large transaction amount",
            'rapid_sequence': "rapid sequence of transactions",
            'suspicious_timing': "unusual transaction timing",
            'high_degree': "high number of connected transactions",
            'central_position': "central position in transaction network",
            'suspicious_neighbors': "connections to flagged addresses",
            'circular_pattern': "circular transaction patterns",
            'cross_chain': "cross-chain transaction activity",
            'mixing_pattern': "potential transaction mixing",
            'timing_anomaly': "anomalous time gaps between transactions"
        }
        
        # Feature importance mappings
        self.feature_mappings = {
            'transaction_amount': {
                'high': 'high_amount',
                'medium': 'moderate_amount',
                'low': 'low_amount'
            },
            'time_difference': {
                'high': 'rapid_sequence',
                'medium': 'suspicious_timing',
                'low': 'normal_timing'
            },
            'degree_centrality': {
                'high': 'central_position',
                'medium': 'moderate_connectivity',
                'low': 'peripheral_position'
            },
            'num_neighbors': {
                'high': 'high_degree',
                'medium': 'moderate_connections',
                'low': 'few_connections'
            }
        }
    
    def generate_comprehensive_explanation(
        self,
        prediction_result: Dict[str, Any],
        explanation_data: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, str]:
        """
        Generate comprehensive human-readable explanation.
        
        Returns structured explanation with multiple sections.
        """
        try:
            fraud_prob = prediction_result.get('probability', 0.5)
            node_id = prediction_result.get('node_id', 'Unknown')
            
            # Determine risk level
            risk_level = self._determine_risk_level(fraud_prob)
            
            # Extract and prioritize risk factors
            risk_factors = self._extract_risk_factors(explanation_data, fraud_prob)
            
            # Generate explanation sections
            explanation = {
                'summary': self._generate_summary(risk_level, node_id, fraud_prob, risk_factors),
                'risk_analysis': self._generate_risk_analysis(risk_factors, explanation_data),
                'network_context': self._generate_network_context(explanation_data),
                'recommendations': self._generate_recommendations(risk_level, risk_factors),
                'technical_details': self._generate_technical_details(prediction_result, explanation_data)
            }
            
            return explanation
            
        except Exception as e:
            self.logger.error(f"Explanation generation failed: {e}")
            return self._fallback_explanation(prediction_result)
    
    def _determine_risk_level(self, fraud_prob: float) -> str:
        """Determine risk level based on fraud probability."""
        if fraud_prob >= 0.85:
            return 'critical_risk'
        elif fraud_prob >= 0.7:
            return 'high_risk'
        elif fraud_prob >= 0.3:
            return 'medium_risk'
        else:
            return 'low_risk'
    
    def _extract_risk_factors(
        self,
        explanation_data: Dict[str, Any],
        fraud_prob: float
    ) -> List[str]:
        """Extract and prioritize risk factors from explanation data."""
        risk_factors = []
        
        # Feature importance factors
        if 'feature_importance' in explanation_data:
            feature_imp = explanation_data['feature_importance']
            
            for feature, importance in feature_imp.items():
                if importance > 0.15:  # Threshold for important features
                    factor_key = self._map_feature_to_risk_factor(feature, importance)
                    if factor_key:
                        risk_factors.append(factor_key)
        
        # Node importance factors
        important_nodes = explanation_data.get('important_nodes', [])
        if len(important_nodes) > 5:
            risk_factors.append('high_degree')
        elif len(important_nodes) > 2:
            risk_factors.append('moderate_connectivity')
        
        # Graph structure factors
        if 'edge_mask' in explanation_data:
            edge_weights = explanation_data['edge_mask']
            if np.any(edge_weights > 0.8):
                risk_factors.append('suspicious_timing')
        
        # Probability-based factors
        if fraud_prob > 0.9:
            risk_factors.append('critical_pattern')
        elif fraud_prob > 0.7:
            risk_factors.append('high_risk_pattern')
        
        return risk_factors
    
    def _map_feature_to_risk_factor(self, feature: str, importance: float) -> Optional[str]:
        """Map feature name to risk factor description."""
        feature_lower = feature.lower()
        
        # Direct mappings
        for mapped_feature, risk_factors in self.feature_mappings.items():
            if mapped_feature in feature_lower:
                if importance > 0.7:
                    return risk_factors['high']
                elif importance > 0.4:
                    return risk_factors['medium']
                else:
                    return risk_factors['low']
        
        # Pattern-based mappings
        if 'amount' in feature_lower:
            if importance > 0.5:
                return 'high_amount'
        
        if 'time' in feature_lower or 'temporal' in feature_lower:
            if importance > 0.5:
                return 'suspicious_timing'
        
        if 'degree' in feature_lower or 'centrality' in feature_lower:
            if importance > 0.5:
                return 'central_position'
        
        return None
    
    def _generate_summary(
        self,
        risk_level: str,
        node_id: str,
        fraud_prob: float,
        risk_factors: List[str]
    ) -> str:
        """Generate executive summary of the explanation."""
        templates = self.templates[risk_level]
        
        # Select opening template
        opening = np.random.choice(templates['opening']).format(node_id=node_id)
        
        # Format risk factors
        factor_descriptions = [
            self.risk_factor_descriptions.get(factor, factor.replace('_', ' '))
            for factor in risk_factors[:3]  # Top 3 factors
        ]
        factors_text = ", ".join(factor_descriptions) if factor_descriptions else "unusual transaction patterns"
        
        # Select risk factors template
        factors_template = np.random.choice(templates['risk_factors']).format(factors=factors_text)
        
        # Select recommendation template
        recommendation = np.random.choice(templates['recommendation'])
        
        # Combine into summary
        summary = f"{opening} {factors_template} {recommendation}"
        
        # Add probability information
        summary += f" Fraud probability: {fraud_prob:.1%}."
        
        return summary
    
    def _generate_risk_analysis(
        self,
        risk_factors: List[str],
        explanation_data: Dict[str, Any]
    ) -> str:
        """Generate detailed risk analysis."""
        analysis = []
        
        # Analyze each risk factor
        for factor in risk_factors:
            factor_desc = self.risk_factor_descriptions.get(factor, factor.replace('_', ' '))
            analysis.append(f"Factor: {factor_desc.title()}")
            
            # Add specific details for each factor
            if factor == 'high_amount':
                analysis.append("- Unusually large transaction amount compared to historical patterns")
            elif factor == 'rapid_sequence':
                analysis.append("- Multiple transactions in short time period indicating potential automation")
            elif factor == 'central_position':
                analysis.append("- Transaction occurs at a critical network position with high influence")
            elif factor == 'suspicious_neighbors':
                analysis.append("- Connections to previously flagged or suspicious addresses")
            elif factor == 'circular_pattern':
                analysis.append("- Circular transaction patterns typical of money laundering")
        
        # Add network analysis
        important_nodes = explanation_data.get('important_nodes', [])
        if important_nodes:
            analysis.append(f"Network Context: This transaction influences {len(important_nodes)} connected transactions")
        
        return "\n".join(analysis)
    
    def _generate_network_context(self, explanation_data: Dict[str, Any]) -> str:
        """Generate network context explanation."""
        context = []
        
        important_nodes = explanation_data.get('important_nodes', [])
        if important_nodes:
            context.append(f"Connected to {len(important_nodes)} influential transactions")
            
            if len(important_nodes) > 10:
                context.append("- High connectivity suggests potential money laundering hub")
            elif len(important_nodes) > 5:
                context.append("- Moderate network activity requires monitoring")
        
        # Edge analysis
        if 'edge_mask' in explanation_data:
            edge_weights = explanation_data['edge_mask']
            strong_edges = np.sum(edge_weights > 0.7)
            context.append(f"- {strong_edges} strong transaction connections identified")
        
        # Attention analysis
        if 'attention_weights' in explanation_data:
            attention = explanation_data['attention_weights']
            if isinstance(attention, (list, np.ndarray)):
                avg_attention = np.mean(attention)
                context.append(f"- Model attention score: {avg_attention:.3f}")
        
        return "\n".join(context) if context else "No significant network context identified."
    
    def _generate_recommendations(
        self,
        risk_level: str,
        risk_factors: List[str]
    ) -> str:
        """Generate actionable recommendations."""
        recommendations = []
        
        if risk_level in ['critical_risk', 'high_risk']:
            recommendations.extend([
                "IMMEDIATE ACTION REQUIRED:",
                "- Freeze transaction if still pending",
                "- Conduct enhanced due diligence",
                "- Report to compliance authorities",
                "- Investigate connected transactions"
            ])
        elif risk_level == 'medium_risk':
            recommendations.extend([
                "RECOMMENDED ACTIONS:",
                "- Conduct additional verification",
                "- Monitor related transactions",
                "- Review customer profile"
            ])
        else:
            recommendations.extend([
                "STANDARD PROCEDURES:",
                "- Process normally",
                "- Continue routine monitoring"
            ])
        
        # Factor-specific recommendations
        for factor in risk_factors:
            if factor == 'high_amount':
                recommendations.append("- Verify source of funds for large transaction")
            elif factor == 'rapid_sequence':
                recommendations.append("- Monitor for automated transaction patterns")
            elif factor == 'suspicious_neighbors':
                recommendations.append("- Investigate connected addresses")
        
        return "\n".join(recommendations)
    
    def _generate_technical_details(
        self,
        prediction_result: Dict[str, Any],
        explanation_data: Dict[str, Any]
    ) -> str:
        """Generate technical explanation for analysts."""
        details = []
        
        # Model information
        details.append(f"Model: ETGT-FRD (Explainable Temporal Graph Transformer)")
        details.append(f"Prediction Confidence: {prediction_result.get('probability', 0.5):.3f}")
        
        # Method information
        method = explanation_data.get('method', 'unknown')
        details.append(f"Explanation Method: {method}")
        
        # Feature importance
        if 'feature_importance' in explanation_data:
            feature_imp = explanation_data['feature_importance']
            top_features = sorted(feature_imp.items(), key=lambda x: x[1], reverse=True)[:5]
            details.append("Top Contributing Features:")
            for feature, importance in top_features:
                details.append(f"  - {feature}: {importance:.3f}")
        
        # Node importance
        important_nodes = explanation_data.get('important_nodes', [])
        if important_nodes:
            details.append(f"Influential Nodes: {len(important_nodes)}")
            details.append(f"Node IDs: {important_nodes[:10]}{'...' if len(important_nodes) > 10 else ''}")
        
        return "\n".join(details)
    
    def generate_compliance_report(
        self,
        explanation: Dict[str, str],
        transaction_id: str,
        timestamp: Optional[datetime] = None
    ) -> str:
        """
        Generate compliance-friendly report.
        
        Format suitable for regulatory reporting and audit trails.
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        report = f"""
FRAUD DETECTION COMPLIANCE REPORT
=====================================

Transaction ID: {transaction_id}
Report Generated: {timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}
Report Version: 1.0

EXECUTIVE SUMMARY
----------------
{explanation['summary']}

RISK ANALYSIS
--------------
{explanation['risk_analysis']}

NETWORK CONTEXT
--------------
{explanation['network_context']}

RECOMMENDATIONS
---------------
{explanation['recommendations']}

TECHNICAL DETAILS
----------------
{explanation['technical_details']}

REPORT METADATA
-------------
- Analysis Method: Explainable Temporal Graph Transformer
- Risk Level: {explanation.get('risk_level', 'Unknown')}
- Compliance Status: Action Required
- Next Review: {timestamp.strftime('%Y-%m-%d')}

---
End of Report
"""
        
        return report.strip()
    
    def _fallback_explanation(self, prediction_result: Dict[str, Any]) -> Dict[str, str]:
        """Generate fallback explanation when main generation fails."""
        fraud_prob = prediction_result.get('probability', 0.5)
        
        return {
            'summary': f"Transaction analysis shows fraud probability of {fraud_prob:.1%}. Further analysis recommended.",
            'risk_analysis': "Unable to generate detailed risk analysis due to computational constraints.",
            'network_context': "Network context analysis unavailable.",
            'recommendations': "Manual review recommended.",
            'technical_details': f"Prediction: {fraud_prob:.3f}"
        }


# Utility functions for explanation quality evaluation
def evaluate_explanation_quality(
    explanation: Dict[str, str],
    ground_truth: Optional[Dict[str, Any]] = None
) -> Dict[str, float]:
    """
    Evaluate explanation quality metrics.
    
    Returns:
    - Completeness: How comprehensive the explanation is
    - Readability: How easy to understand (simplified)
    - Actionability: How actionable the recommendations are
    """
    quality_scores = {}
    
    # Completeness (length-based heuristic)
    total_length = sum(len(section) for section in explanation.values())
    quality_scores['completeness'] = min(1.0, total_length / 1000)  # Normalize to 0-1
    
    # Readability (sentence count and complexity)
    total_sentences = sum(section.count('.') + section.count('!') + section.count('?') 
                        for section in explanation.values())
    quality_scores['readability'] = min(1.0, total_sentences / 20)  # Normalize to 0-1
    
    # Actionability (presence of actionable keywords)
    actionable_keywords = ['recommend', 'investigate', 'review', 'monitor', 'verify', 'freeze']
    actionable_count = sum(explanation['recommendations'].lower().count(keyword) 
                         for keyword in actionable_keywords)
    quality_scores['actionability'] = min(1.0, actionable_count / 5)  # Normalize to 0-1
    
    return quality_scores


if __name__ == "__main__":
    # Quick test
    generator = HumanExplanationGenerator()
    
    # Test explanation generation
    prediction_result = {
        'probability': 0.85,
        'node_id': 12345
    }
    
    explanation_data = {
        'feature_importance': {
            'transaction_amount': 0.25,
            'time_difference': 0.18,
            'degree_centrality': 0.15
        },
        'important_nodes': [1, 2, 3, 4, 5],
        'method': 'attention'
    }
    
    explanation = generator.generate_comprehensive_explanation(
        prediction_result, explanation_data
    )
    
    print("Explanation Generator Test:")
    print("Summary:", explanation['summary'])
    print("\nRisk Analysis:", explanation['risk_analysis'])
    
    print("Explanation generator test completed successfully!")
