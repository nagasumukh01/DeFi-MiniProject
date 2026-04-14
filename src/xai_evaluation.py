"""
src/xai_evaluation.py
=====================
Explanation Quality Evaluation Metrics.

Features:
- Explanation completeness assessment
- Readability scoring
- Actionability evaluation
- Fidelity measurement
- Consistency analysis
- User study framework
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from datetime import datetime
import re
from textstat import flesch_reading_ease, flesch_kincaid_grade
from sklearn.metrics import jaccard_score, pairwise_distances
from scipy.stats import spearmanr
import networkx as nx


class ExplanationQualityEvaluator:
    """
    Comprehensive evaluation of explanation quality for fraud detection.
    
    Evaluates explanations on multiple dimensions:
    1. Completeness: How comprehensive the explanation is
    2. Readability: How easy to understand for non-experts
    3. Actionability: How actionable the recommendations are
    4. Fidelity: How well the explanation reflects model reasoning
    5. Consistency: How consistent explanations are across similar cases
    6. Trustworthiness: How trustworthy the explanation appears
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Actionable keywords for different domains
        self.actionable_keywords = {
            'fraud_detection': [
                'investigate', 'review', 'monitor', 'verify', 'freeze', 'report',
                'analyze', 'examine', 'audit', 'validate', 'check', 'screen'
            ],
            'compliance': [
                'document', 'report', 'escalate', 'notify', 'record', 'file',
                'submit', 'register', 'declare', 'disclose', 'inform'
            ],
            'technical': [
                'debug', 'analyze', 'test', 'validate', 'verify', 'monitor',
                'track', 'log', 'measure', 'evaluate', 'assess'
            ]
        }
        
        # Trust indicators
        self.trust_indicators = [
            'confidence', 'probability', 'accuracy', 'precision', 'reliability',
            'certainty', 'evidence', 'data', 'analysis', 'method', 'algorithm'
        ]
        
        # Complexity indicators
        self.complexity_indicators = [
            'neural', 'network', 'transformer', 'attention', 'gradient', 'backprop',
            'optimization', 'regularization', 'embedding', 'vector', 'matrix'
        ]
    
    def evaluate_explanation_quality(
        self,
        explanation: Dict[str, str],
        ground_truth: Optional[Dict[str, Any]] = None,
        prediction_result: Optional[Dict[str, Any]] = None,
        domain: str = 'fraud_detection'
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of explanation quality.
        
        Returns scores for multiple quality dimensions.
        """
        try:
            quality_scores = {}
            
            # 1. Completeness Evaluation
            quality_scores['completeness'] = self._evaluate_completeness(explanation)
            
            # 2. Readability Evaluation
            quality_scores['readability'] = self._evaluate_readability(explanation)
            
            # 3. Actionability Evaluation
            quality_scores['actionability'] = self._evaluate_actionability(explanation, domain)
            
            # 4. Fidelity Evaluation (if ground truth available)
            if ground_truth is not None:
                quality_scores['fidelity'] = self._evaluate_fidelity(explanation, ground_truth)
            else:
                quality_scores['fidelity'] = 0.5  # Default score
            
            # 5. Consistency Evaluation (if multiple explanations)
            quality_scores['consistency'] = self._evaluate_consistency(explanation)
            
            # 6. Trustworthiness Evaluation
            quality_scores['trustworthiness'] = self._evaluate_trustworthiness(explanation)
            
            # 7. Overall Quality Score
            quality_scores['overall'] = np.mean(list(quality_scores.values()))
            
            return quality_scores
            
        except Exception as e:
            self.logger.error(f"Explanation quality evaluation failed: {e}")
            return self._fallback_quality_scores()
    
    def _evaluate_completeness(self, explanation: Dict[str, str]) -> float:
        """Evaluate how comprehensive the explanation is."""
        completeness_score = 0.0
        total_weight = 0.0
        
        # Check for essential sections
        section_weights = {
            'summary': 0.3,
            'risk_analysis': 0.25,
            'network_context': 0.2,
            'recommendations': 0.2,
            'technical_details': 0.05
        }
        
        for section, weight in section_weights.items():
            if section in explanation:
                section_text = explanation[section]
                section_length = len(section_text)
                
                # Score based on length (longer = more complete, up to a point)
                if section_length > 500:
                    section_score = 1.0
                elif section_length > 200:
                    section_score = 0.8
                elif section_length > 100:
                    section_score = 0.6
                elif section_length > 50:
                    section_score = 0.4
                else:
                    section_score = 0.2
                
                completeness_score += section_score * weight
            
            total_weight += weight
        
        # Normalize if some sections are missing
        if total_weight > 0:
            completeness_score /= total_weight
        
        return completeness_score
    
    def _evaluate_readability(self, explanation: Dict[str, str]) -> float:
        """Evaluate how easy the explanation is to read and understand."""
        readability_scores = []
        
        for section, text in explanation.items():
            if len(text) > 50:  # Only evaluate substantial sections
                try:
                    # Use textstat for readability metrics
                    flesch_score = flesch_reading_ease(text)
                    kincaid_score = flesch_kincaid_grade(text)
                    
                    # Convert to 0-1 scale
                    # Flesch: higher is better (0-100, 30+ is easy)
                    flesch_normalized = min(1.0, flesch_score / 100)
                    
                    # Kincaid: lower is better (grade level, 8th grade or less is good)
                    kincaid_normalized = max(0.0, 1.0 - kincaid_score / 12)
                    
                    # Combine scores
                    section_readability = (flesch_normalized + kincaid_normalized) / 2
                    readability_scores.append(section_readability)
                    
                except:
                    # Fallback: simple metrics
                    sentences = text.count('.') + text.count('!') + text.count('?')
                    words = len(text.split())
                    
                    if sentences > 0:
                        avg_sentence_length = words / sentences
                        # Ideal: 15-20 words per sentence
                        if 15 <= avg_sentence_length <= 20:
                            sentence_score = 1.0
                        elif avg_sentence_length <= 25:
                            sentence_score = 0.8
                        else:
                            sentence_score = 0.5
                    else:
                        sentence_score = 0.3
                    
                    readability_scores.append(sentence_score)
        
        return np.mean(readability_scores) if readability_scores else 0.5
    
    def _evaluate_actionability(self, explanation: Dict[str, str], domain: str) -> float:
        """Evaluate how actionable the recommendations are."""
        actionable_score = 0.0
        
        # Focus on recommendations section
        recommendations = explanation.get('recommendations', '')
        
        if not recommendations:
            return 0.1  # Very low score if no recommendations
        
        # Count actionable keywords
        domain_keywords = self.actionable_keywords.get(domain, self.actionable_keywords['fraud_detection'])
        
        actionable_count = 0
        total_keywords = len(domain_keywords)
        
        for keyword in domain_keywords:
            if keyword.lower() in recommendations.lower():
                actionable_count += 1
        
        # Base score from keyword presence
        keyword_score = actionable_count / total_keywords if total_keywords > 0 else 0
        
        # Bonus for specific, concrete actions
        specific_patterns = [
            r'\b(investigate|review|monitor)\s+\w+',  # Action + object
            r'\b(freeze|report|escalate)\s+\w+',    # Strong actions
            r'\b(immediately|urgently|promptly)\b',   # Time indicators
            r'\b(before|within|by)\s+\d+\b'          # Deadlines
        ]
        
        specificity_bonus = 0
        for pattern in specific_patterns:
            if re.search(pattern, recommendations, re.IGNORECASE):
                specificity_bonus += 0.1
        
        # Combine scores
        actionable_score = min(1.0, keyword_score + specificity_bonus)
        
        return actionable_score
    
    def _evaluate_fidelity(self, explanation: Dict[str, str], ground_truth: Dict[str, Any]) -> float:
        """Evaluate how well the explanation matches ground truth reasoning."""
        fidelity_score = 0.0
        
        try:
            # Compare risk factors
            explained_factors = self._extract_risk_factors_from_explanation(explanation)
            true_factors = ground_truth.get('true_risk_factors', [])
            
            if explained_factors and true_factors:
                # Jaccard similarity
                explained_set = set(explained_factors)
                true_set = set(true_factors)
                
                intersection = len(explained_set & true_set)
                union = len(explained_set | true_set)
                
                jaccard_similarity = intersection / union if union > 0 else 0
                fidelity_score = jaccard_similarity
            
            # Compare risk level
            explained_risk = self._extract_risk_level_from_explanation(explanation)
            true_risk = ground_truth.get('true_risk_level', 'medium')
            
            if explained_risk and true_risk:
                risk_levels = ['low', 'medium', 'high', 'critical']
                if explained_risk in risk_levels and true_risk in risk_levels:
                    explained_idx = risk_levels.index(explained_risk)
                    true_idx = risk_levels.index(true_risk)
                    
                    # Penalize differences in risk level
                    risk_diff = abs(explained_idx - true_idx)
                    risk_score = max(0, 1 - risk_diff / len(risk_levels))
                    
                    fidelity_score = (fidelity_score + risk_score) / 2
            
        except Exception as e:
            self.logger.error(f"Fidelity evaluation failed: {e}")
            fidelity_score = 0.5
        
        return fidelity_score
    
    def _evaluate_consistency(self, explanation: Dict[str, str]) -> float:
        """Evaluate internal consistency of the explanation."""
        consistency_score = 0.0
        
        try:
            # Check for contradictions
            contradictions = []
            
            # Risk level vs. probability consistency
            summary = explanation.get('summary', '')
            recommendations = explanation.get('recommendations', '')
            
            # Extract risk level
            risk_keywords = {
                'critical': ['critical', 'urgent', 'immediate'],
                'high': ['high', 'significant', 'serious'],
                'medium': ['moderate', 'some', 'concerning'],
                'low': ['low', 'minimal', 'normal']
            }
            
            detected_risks = []
            for risk_level, keywords in risk_keywords.items():
                for keyword in keywords:
                    if keyword in summary.lower():
                        detected_risks.append(risk_level)
            
            # Check recommendation consistency
            if detected_risks:
                highest_risk = max(detected_risks, key=lambda x: ['low', 'medium', 'high', 'critical'].index(x))
                
                # High risk should have strong recommendations
                if highest_risk in ['high', 'critical']:
                    strong_actions = ['freeze', 'immediate', 'urgent', 'escalate']
                    has_strong_actions = any(action in recommendations.lower() for action in strong_actions)
                    
                    if has_strong_actions:
                        consistency_score += 0.5
                    else:
                        consistency_score += 0.2
                else:
                    # Lower risk should have moderate recommendations
                    moderate_actions = ['review', 'monitor', 'check']
                    has_moderate_actions = any(action in recommendations.lower() for action in moderate_actions)
                    
                    if has_moderate_actions:
                        consistency_score += 0.5
                    else:
                        consistency_score += 0.3
            
            # Check for logical consistency
            if 'fraud' in summary.lower() and 'legitimate' in summary.lower():
                consistency_score -= 0.3  # Contradiction
            
            consistency_score = max(0, min(1, consistency_score))
            
        except Exception as e:
            self.logger.error(f"Consistency evaluation failed: {e}")
            consistency_score = 0.5
        
        return consistency_score
    
    def _evaluate_trustworthiness(self, explanation: Dict[str, str]) -> float:
        """Evaluate how trustworthy the explanation appears."""
        trustworthiness_score = 0.0
        
        try:
            all_text = ' '.join(explanation.values())
            all_text_lower = all_text.lower()
            
            # Positive trust indicators
            trust_count = 0
            for indicator in self.trust_indicators:
                if indicator in all_text_lower:
                    trust_count += 1
            
            trust_score = min(1.0, trust_count / len(self.trust_indicators))
            
            # Negative indicators (too much jargon)
            complexity_count = 0
            for indicator in self.complexity_indicators:
                if indicator in all_text_lower:
                    complexity_count += 1
            
            complexity_penalty = min(0.5, complexity_count / len(self.complexity_indicators))
            
            # Quantitative indicators
            quantitative_count = len(re.findall(r'\d+\.?\d*%', all_text))  # Percentages
            quantitative_count += len(re.findall(r'\b\d+\.?\d*\b', all_text))  # Numbers
            
            quantitative_bonus = min(0.3, quantitative_count / 10)
            
            # Combine scores
            trustworthiness_score = trust_score - complexity_penalty + quantitative_bonus
            trustworthiness_score = max(0, min(1, trustworthiness_score))
            
        except Exception as e:
            self.logger.error(f"Trustworthiness evaluation failed: {e}")
            trustworthiness_score = 0.5
        
        return trustworthiness_score
    
    def _extract_risk_factors_from_explanation(self, explanation: Dict[str, str]) -> List[str]:
        """Extract risk factors mentioned in explanation."""
        risk_factors = []
        
        # Common risk factor patterns
        risk_patterns = [
            r'(high|large|unusual)\s+(amount|volume|value)',
            r'(rapid|quick|fast)\s+(sequence|series|pattern)',
            r'(suspicious|unusual|abnormal)\s+(timing|pattern)',
            r'(connections?|neighbors?|linked)',
            r'(central|hub|key)\s+(position|node)',
            r'(circular|loop)\s+(pattern|transaction)'
        ]
        
        all_text = ' '.join(explanation.values())
        
        for pattern in risk_patterns:
            matches = re.findall(pattern, all_text, re.IGNORECASE)
            for match in matches:
                if isinstance(match, tuple):
                    risk_factors.append(' '.join(match))
                else:
                    risk_factors.append(match)
        
        return risk_factors
    
    def _extract_risk_level_from_explanation(self, explanation: Dict[str, str]) -> Optional[str]:
        """Extract risk level from explanation."""
        summary = explanation.get('summary', '').lower()
        
        risk_keywords = {
            'critical': ['critical', 'urgent', 'immediate', 'severe'],
            'high': ['high', 'significant', 'serious', 'major'],
            'medium': ['moderate', 'some', 'concerning', 'elevated'],
            'low': ['low', 'minimal', 'normal', 'slight']
        }
        
        for risk_level, keywords in risk_keywords.items():
            for keyword in keywords:
                if keyword in summary:
                    return risk_level
        
        return None
    
    def _fallback_quality_scores(self) -> Dict[str, float]:
        """Fallback scores when evaluation fails."""
        return {
            'completeness': 0.5,
            'readability': 0.5,
            'actionability': 0.5,
            'fidelity': 0.5,
            'consistency': 0.5,
            'trustworthiness': 0.5,
            'overall': 0.5
        }
    
    def evaluate_multiple_explanations(
        self,
        explanations: List[Dict[str, str]],
        ground_truths: Optional[List[Dict[str, Any]]] = None
    ) -> pd.DataFrame:
        """
        Evaluate multiple explanations and return comparison table.
        
        Returns DataFrame with quality scores for each explanation.
        """
        results = []
        
        for i, explanation in enumerate(explanations):
            ground_truth = ground_truths[i] if ground_truths and i < len(ground_truths) else None
            
            scores = self.evaluate_explanation_quality(explanation, ground_truth)
            scores['explanation_id'] = i
            results.append(scores)
        
        df = pd.DataFrame(results)
        df.set_index('explanation_id', inplace=True)
        
        return df
    
    def generate_quality_report(
        self,
        evaluation_results: pd.DataFrame,
        output_path: Optional[str] = None
    ) -> str:
        """Generate comprehensive quality evaluation report."""
        report_lines = [
            "# Explanation Quality Evaluation Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Total Explanations Evaluated: {len(evaluation_results)}",
            "",
            "## Quality Metrics Summary",
            ""
        ]
        
        # Add statistics for each metric
        for metric in evaluation_results.columns:
            if metric != 'overall':
                mean_score = evaluation_results[metric].mean()
                std_score = evaluation_results[metric].std()
                min_score = evaluation_results[metric].min()
                max_score = evaluation_results[metric].max()
                
                report_lines.extend([
                    f"### {metric.title().replace('_', ' ')}",
                    f"- Mean: {mean_score:.3f}",
                    f"- Std Dev: {std_score:.3f}",
                    f"- Range: {min_score:.3f} - {max_score:.3f}",
                    ""
                ])
        
        # Add overall statistics
        overall_mean = evaluation_results['overall'].mean()
        report_lines.extend([
            "### Overall Quality",
            f"- Average Score: {overall_mean:.3f}",
            f"- Quality Level: {self._get_quality_level(overall_mean)}",
            ""
        ])
        
        # Add recommendations
        report_lines.extend([
            "## Recommendations",
            ""
        ])
        
        for metric in evaluation_results.columns:
            if metric != 'overall':
                mean_score = evaluation_results[metric].mean()
                if mean_score < 0.6:
                    report_lines.append(f"- **Improve {metric.title().replace('_', ' ')}**: Current score {mean_score:.3f} is below acceptable threshold")
        
        report_content = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_content)
            self.logger.info(f"Quality report saved to {output_path}")
        
        return report_content
    
    def _get_quality_level(self, score: float) -> str:
        """Get quality level description based on score."""
        if score >= 0.8:
            return "Excellent"
        elif score >= 0.7:
            return "Good"
        elif score >= 0.6:
            return "Acceptable"
        elif score >= 0.5:
            return "Needs Improvement"
        else:
            return "Poor"


class UserStudyFramework:
    """
    Framework for conducting user studies on explanation quality.
    
    Provides tools for:
    - User study design
    - Question generation
    - Response collection
    - Analysis of user feedback
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def generate_user_study_questions(self) -> List[Dict[str, Any]]:
        """Generate standardized questions for user studies."""
        questions = [
            {
                'id': 'clarity',
                'question': 'How clear and easy to understand was the explanation?',
                'type': 'likert',
                'scale': 5,
                'labels': ['Very Unclear', 'Unclear', 'Neutral', 'Clear', 'Very Clear']
            },
            {
                'id': 'usefulness',
                'question': 'How useful was the explanation for making a decision?',
                'type': 'likert',
                'scale': 5,
                'labels': ['Not Useful', 'Slightly Useful', 'Moderately Useful', 'Very Useful', 'Extremely Useful']
            },
            {
                'id': 'trust',
                'question': 'How much do you trust the explanation provided?',
                'type': 'likert',
                'scale': 5,
                'labels': ['No Trust', 'Low Trust', 'Moderate Trust', 'High Trust', 'Complete Trust']
            },
            {
                'id': 'actionable',
                'question': 'How actionable were the recommendations provided?',
                'type': 'likert',
                'scale': 5,
                'labels': ['Not Actionable', 'Slightly Actionable', 'Moderately Actionable', 'Very Actionable', 'Extremely Actionable']
            },
            {
                'id': 'sufficient',
                'question': 'Was the explanation sufficiently detailed?',
                'type': 'likert',
                'scale': 5,
                'labels': ['Insufficient', 'Slightly Insufficient', 'Adequate', 'Sufficient', 'Very Sufficient']
            },
            {
                'id': 'feedback',
                'question': 'Please provide any additional feedback or suggestions:',
                'type': 'text',
                'required': False
            }
        ]
        
        return questions
    
    def analyze_user_feedback(self, feedback_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze user feedback from study."""
        analysis = {
            'participant_count': len(feedback_data),
            'metric_scores': {},
            'qualitative_feedback': [],
            'summary': {}
        }
        
        # Analyze Likert scale responses
        likert_questions = [q for q in self.generate_user_study_questions() if q['type'] == 'likert']
        
        for question in likert_questions:
            question_id = question['id']
            responses = [feedback.get(question_id, 3) for feedback in feedback_data if question_id in feedback]
            
            if responses:
                analysis['metric_scores'][question_id] = {
                    'mean': np.mean(responses),
                    'std': np.std(responses),
                    'median': np.median(responses),
                    'min': np.min(responses),
                    'max': np.max(responses),
                    'distribution': pd.Series(responses).value_counts().to_dict()
                }
        
        # Collect qualitative feedback
        for feedback in feedback_data:
            if 'feedback' in feedback and feedback['feedback'].strip():
                analysis['qualitative_feedback'].append(feedback['feedback'])
        
        # Generate summary
        analysis['summary'] = self._generate_user_study_summary(analysis['metric_scores'])
        
        return analysis
    
    def _generate_user_study_summary(self, metric_scores: Dict[str, Any]) -> Dict[str, Any]:
        """Generate summary of user study results."""
        summary = {
            'overall_satisfaction': 0.0,
            'key_insights': [],
            'recommendations': []
        }
        
        if metric_scores:
            # Calculate overall satisfaction (average of all metrics)
            all_means = [scores['mean'] for scores in metric_scores.values()]
            summary['overall_satisfaction'] = np.mean(all_means)
            
            # Identify best and worst performing metrics
            best_metric = max(metric_scores.items(), key=lambda x: x[1]['mean'])
            worst_metric = min(metric_scores.items(), key=lambda x: x[1]['mean'])
            
            summary['key_insights'].extend([
                f"Best performing aspect: {best_metric[0]} (mean: {best_metric[1]['mean']:.2f})",
                f"Worst performing aspect: {worst_metric[0]} (mean: {worst_metric[1]['mean']:.2f})"
            ])
            
            # Generate recommendations
            for metric_id, scores in metric_scores.items():
                if scores['mean'] < 3.0:  # Below neutral
                    summary['recommendations'].append(f"Improve {metric_id.replace('_', ' ').title()} - current score: {scores['mean']:.2f}")
        
        return summary


if __name__ == "__main__":
    # Quick test
    evaluator = ExplanationQualityEvaluator()
    
    # Test explanation
    test_explanation = {
        'summary': 'High fraud risk detected due to unusual transaction patterns and suspicious connections.',
        'risk_analysis': 'Key risk factors include high transaction amount, rapid sequence of transactions, and connections to flagged addresses.',
        'network_context': 'This transaction influences 5 connected transactions in the network.',
        'recommendations': 'Investigate immediately and consider freezing the transaction.',
        'technical_details': 'Model confidence: 0.85'
    }
    
    # Test ground truth
    test_ground_truth = {
        'true_risk_factors': ['high amount', 'rapid sequence', 'suspicious connections'],
        'true_risk_level': 'high'
    }
    
    # Evaluate
    scores = evaluator.evaluate_explanation_quality(test_explanation, test_ground_truth)
    
    print("XAI Evaluation Test:")
    for metric, score in scores.items():
        print(f"  {metric}: {score:.3f}")
    
    print("XAI evaluation test completed successfully!")
