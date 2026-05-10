"""
Scoring mechanism for comparing controller designs from multiple APIs.
"""

import numpy as np
from typing import Dict, Any, Optional


def score_design(performance: Dict[str, float], thresholds: Dict[str, Dict[str, Any]], 
                 weights: Optional[Dict[str, float]] = None) -> float:
    """
    Score a controller design based on how well it meets the requirements.
    
    Args:
        performance: Dictionary with performance metrics:
            - 'stability_margin': stability margin value
            - 'phase_margin': phase margin in degrees
            - 'rise_time': rise time in seconds
            - 'ITAE': ITAE value
            - 'is_stable': boolean indicating stability
        thresholds: Dictionary with threshold requirements for each metric:
            - Each metric has 'min' and/or 'max' values
            - Example: {'stability_margin': {'min': 0.5}, 'phase_margin': {'min': 45}}
        weights: Optional weights for each metric. If None, uses equal weights.
            Default weights favor stability and meeting requirements.
    
    Returns:
        Score between 0 and 100. Higher is better.
    """
    if weights is None:
        weights = {
            'stability_margin': 0.3,
            'phase_margin': 0.3,
            'rise_time': 0.2,
            'ITAE': 0.2
        }
    
    # Check stability first - unstable designs get very low score
    if not performance.get('is_stable', False):
        return 0.0
    
    total_score = 0.0
    total_weight = 0.0
    
    # Score each metric
    for metric, weight in weights.items():
        if metric not in performance:
            continue
            
        value = performance[metric]
        threshold = thresholds.get(metric, {})
        
        # Skip if value is None or invalid
        if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
            continue
        
        metric_score = 0.0
        
        if metric == 'stability_margin':
            # Higher stability margin is better
            min_val = threshold.get('min', 0.0)
            if value >= min_val:
                # Bonus for exceeding minimum
                metric_score = 50 + min(50, (value - min_val) / max(min_val, 0.1) * 50)
            else:
                # Penalty for not meeting minimum
                metric_score = max(0, 50 * (value / min_val))
        
        elif metric == 'phase_margin':
            # Higher phase margin is better (up to a reasonable limit)
            min_val = threshold.get('min', 0.0)
            if value >= min_val:
                # Bonus for exceeding minimum
                metric_score = 50 + min(50, (value - min_val) / max(min_val, 1) * 50)
            else:
                # Penalty for not meeting minimum
                metric_score = max(0, 50 * (value / min_val))
        
        elif metric == 'rise_time':
            # Lower rise time is better, but must be within bounds
            min_val = threshold.get('min', 0.0)
            max_val = threshold.get('max', float('inf'))
            
            if min_val <= value <= max_val:
                # Within bounds - score based on how close to minimum
                if max_val != float('inf'):
                    range_val = max_val - min_val
                    if range_val > 0:
                        metric_score = 50 + 50 * (1 - (value - min_val) / range_val)
                    else:
                        metric_score = 100
                else:
                    # No upper bound, lower is better
                    metric_score = 50 + min(50, 50 * (min_val / max(value, min_val)))
            elif value < min_val:
                # Too fast - slight penalty
                metric_score = max(0, 50 * (value / min_val))
            else:
                # Too slow - penalty
                metric_score = max(0, 50 * (max_val / value) if max_val != float('inf') else 0)
        
        elif metric == 'ITAE':
            # Lower ITAE is better
            max_val = threshold.get('max', float('inf'))
            if max_val != float('inf'):
                if value <= max_val:
                    # Within bounds - lower is better
                    metric_score = 50 + 50 * (1 - value / max_val)
                else:
                    # Exceeds maximum - penalty
                    metric_score = max(0, 50 * (max_val / value))
            else:
                # No upper bound - lower is better (normalize)
                # Use a reference value for normalization
                ref_value = max(value, 0.1)
                metric_score = 50 + min(50, 50 / ref_value)
        
        total_score += metric_score * weight
        total_weight += weight
    
    # Normalize by total weight
    if total_weight > 0:
        final_score = total_score / total_weight
    else:
        final_score = 0.0
    
    return min(100.0, max(0.0, final_score))


def compare_designs(design1: Dict[str, Any], design2: Dict[str, Any], 
                   thresholds: Dict[str, Dict[str, Any]],
                   weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """
    Compare two designs and return the better one with scores.
    
    Args:
        design1: First design with 'parameters' and 'performance' keys
        design2: Second design with 'parameters' and 'performance' keys
        thresholds: Threshold requirements
        weights: Optional weights for scoring
    
    Returns:
        Dictionary with:
            - 'winner': 'design1' or 'design2'
            - 'score1': score of design1
            - 'score2': score of design2
            - 'best_design': the winning design dictionary
    """
    score1 = score_design(design1['performance'], thresholds, weights)
    score2 = score_design(design2['performance'], thresholds, weights)
    
    if score1 > score2:
        winner = 'design1'
        best_design = design1
    elif score2 > score1:
        winner = 'design2'
        best_design = design2
    else:
        # Tie - prefer the one with better stability margin
        sm1 = design1['performance'].get('stability_margin', 0)
        sm2 = design2['performance'].get('stability_margin', 0)
        if sm1 >= sm2:
            winner = 'design1'
            best_design = design1
        else:
            winner = 'design2'
            best_design = design2
    
    return {
        'winner': winner,
        'score1': score1,
        'score2': score2,
        'best_design': best_design
    }

