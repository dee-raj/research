"""
Prompt Ensembling.

Generates multiple paraphrased versions of a prompt, runs them all,
and aggregates the answers (e.g., via majority vote or semantic consensus).
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import List, Dict, Any, Optional

from src.core.pipeline import Pipeline
from src.core.experiment import Experiment

logger = logging.getLogger(__name__)


class PromptEnsembler:
    """
    Implements Prompt Ensembling to improve output reliability.
    
    Workflow:
      1. Generate N semantic variants of the base prompt.
      2. Run inference on all variants.
      3. Select the most common or representative response.
    """

    def __init__(self, pipeline: Pipeline, n_variants: int = 3):
        self.pipeline = pipeline
        self.n_variants = n_variants

    def run_ensemble(self, base_prompt: str, task: str = "question_answering") -> Dict[str, Any]:
        """
        Run ensemble inference for a single prompt.
        """
        logger.info(f"Running ensemble ({self.n_variants} variants) for: {base_prompt[:50]}...")
        
        # We use the pipeline to generate and run variants, but only keep Semantic Paraphrases
        exp = Experiment(
            name="ensemble",
            prompts=[base_prompt],
            perturbation_types=["semantic"],
            task=task,
        )
        
        result = self.pipeline.run(exp)
        
        if not result.prompt_results:
            return {"consensus": "", "variants": []}
            
        pr = result.prompt_results[0]
        
        # Collect all responses
        responses = [vr.response.strip() for vr in pr.variant_results]
        
        # Simple majority vote for exact matches (best for short QA)
        # For longer text, we would need semantic clustering (future work)
        counts = Counter(responses)
        consensus = counts.most_common(1)[0][0]
        
        confidence = counts[consensus] / len(responses)
        
        return {
            "base_prompt": base_prompt,
            "consensus_response": consensus,
            "confidence": confidence,
            "all_responses": counts.most_common(),
            "n_variants_used": len(responses)
        }
