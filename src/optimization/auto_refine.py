"""
Automated Prompt Refinement.

Uses an LLM as an optimizer to iteratively improve a prompt
based on its measured stability scores.
"""

from __future__ import annotations

import logging
from typing import Optional, List, Dict, Any

from src.core.pipeline import Pipeline
from src.core.experiment import Experiment

logger = logging.getLogger(__name__)


class AutoRefiner:
    """
    Iteratively refines a prompt by evaluating its stability and
    asking a meta-model to improve it.
    
    (Note: Full automated refinement requires an API-based meta-model
    like GPT-4 to propose the changes. This is a framework stub for Phase 6
    that demonstrates the loop).
    """

    def __init__(self, pipeline: Pipeline, max_iterations: int = 3):
        self.pipeline = pipeline
        self.max_iterations = max_iterations

    def refine(self, initial_prompt: str, target_stability: float = 0.9) -> Dict[str, Any]:
        """
        Run the iterative refinement loop.
        """
        current_prompt = initial_prompt
        history = []
        
        for iteration in range(self.max_iterations):
            logger.info(f"Refinement iteration {iteration+1}/{self.max_iterations}")
            
            # 1. Evaluate current prompt's stability
            exp = Experiment(
                name=f"refine_iter_{iteration}",
                prompts=[current_prompt],
                perturbation_types=["lexical", "syntactic"],
            )
            
            result = self.pipeline.run(exp)
            
            if not result.prompt_results:
                break
                
            pr = result.prompt_results[0]
            
            # Get overall stability score
            stability = 0.0
            if "cosine_similarity" in pr.statistical_analysis:
                stability = pr.statistical_analysis["cosine_similarity"].get("stability_score", 0.0)
            
            history.append({
                "iteration": iteration,
                "prompt": current_prompt,
                "stability": stability
            })
            
            logger.info(f"Stability score: {stability:.4f}")
            
            if stability >= target_stability:
                logger.info("Target stability reached!")
                break
                
            # 2. Propose new prompt (In a real system, call GPT-4 here)
            # For this prototype, we just apply a basic clarifying template
            if iteration == 0:
                current_prompt = f"Please provide a clear and detailed answer to the following: {initial_prompt}"
            elif iteration == 1:
                current_prompt = f"Act as an expert. {initial_prompt} Be concise and factual."
            else:
                break # Give up if simple templates don't work
                
        # Find the best prompt from history
        best_iteration = max(history, key=lambda x: x["stability"])
        
        return {
            "original_prompt": initial_prompt,
            "optimized_prompt": best_iteration["prompt"],
            "initial_stability": history[0]["stability"],
            "final_stability": best_iteration["stability"],
            "history": history
        }
