"""
Prompt Ranking and Selection.

Scores and ranks prompt variants based on their empirical stability.
Useful for identifying the most robust version of a prompt before
deploying to production.
"""

from __future__ import annotations

from typing import Dict, List, Any
import numpy as np

from src.core.experiment import ExperimentResult


class PromptRanker:
    """
    Ranks prompt variants by their robustness and stability scores.
    """

    def __init__(self, primary_metric: str = "cosine_similarity"):
        """
        Args:
            primary_metric: The metric to use for sorting if there's a tie,
                            or for simplified ranking.
        """
        self.primary_metric = primary_metric

    def rank_variants(self, experiment_result: ExperimentResult) -> List[Dict[str, Any]]:
        """
        Rank variants from an experiment result based on their stability.
        
        Note: Since ExperimentResult typically compares variants *against* the
        original, the original usually scores 1.0. For true ranking, we look at
        how well a variant's response aligns with the consensus or original.
        """
        rankings = []
        
        for pr in experiment_result.prompt_results:
            for vr in pr.variant_results:
                # Calculate a composite score based on available metrics
                score = 0.0
                metrics_count = 0
                
                # Weight semantic and lexical similarity
                if "cosine_similarity" in vr.metrics:
                    score += vr.metrics["cosine_similarity"] * 0.5
                    metrics_count += 0.5
                
                if "rouge-l" in vr.metrics:
                    score += vr.metrics["rouge-l"] * 0.3
                    metrics_count += 0.3
                    
                if "bleu" in vr.metrics:
                    score += vr.metrics["bleu"] * 0.2
                    metrics_count += 0.2
                    
                final_score = score / metrics_count if metrics_count > 0 else 0.0
                
                rankings.append({
                    "base_prompt": pr.base_prompt,
                    "variant_type": vr.variant_type,
                    "prompt": vr.prompt,
                    "score": final_score,
                    "primary_metric_val": vr.metrics.get(self.primary_metric, 0.0),
                    "response": vr.response,
                })
                
        # Sort by composite score (descending)
        return sorted(rankings, key=lambda x: x["score"], reverse=True)

    def select_best_prompt(self, experiment_result: ExperimentResult) -> str:
        """Returns the text of the highest-ranked prompt."""
        rankings = self.rank_variants(experiment_result)
        if not rankings:
            return ""
        
        # Usually 'original' is at the top because it's compared to itself.
        # We want the best *alternative* if possible.
        alternatives = [r for r in rankings if r["variant_type"] != "original"]
        if alternatives:
            return alternatives[0]["prompt"]
            
        return rankings[0]["prompt"]
