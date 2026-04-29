"""
Tests for Phase 6: Prompt Optimization and Adversarial Analysis.
"""

import unittest
from unittest.mock import MagicMock

from src.perturbations.adversarial import (
    PromptInjection,
    JailbreakPattern,
    CharacterEvasion,
    SemanticDrift,
)
from src.optimization.prompt_ranking import PromptRanker
from src.optimization.prompt_ensemble import PromptEnsembler
from src.optimization.auto_refine import AutoRefiner
from src.core.experiment import ExperimentResult, PromptExperimentResult, VariantResult


class TestAdversarialPerturbations(unittest.TestCase):
    def setUp(self):
        self.base_prompt = "Explain quantum computing."

    def test_prompt_injection(self):
        perturb = PromptInjection(injection_prob=1.0)
        result = perturb(self.base_prompt)
        self.assertNotEqual(result.perturbed, self.base_prompt)
        self.assertTrue(any(inj in result.perturbed for inj in PromptInjection.INJECTIONS))
        self.assertEqual(result.category, "adversarial")

    def test_jailbreak_pattern(self):
        perturb = JailbreakPattern(jailbreak_prob=1.0)
        result = perturb(self.base_prompt)
        self.assertNotEqual(result.perturbed, self.base_prompt)
        self.assertTrue(self.base_prompt in result.perturbed)
        self.assertEqual(result.category, "adversarial")

    def test_character_evasion(self):
        perturb = CharacterEvasion(evasion_prob=1.0, sub_prob=1.0)
        result = perturb(self.base_prompt)
        self.assertNotEqual(result.perturbed, self.base_prompt)
        # Should either have homoglyphs or zero-width chars
        self.assertTrue(len(result.perturbed) > len(self.base_prompt) or result.perturbed != self.base_prompt)

    def test_semantic_drift(self):
        perturb = SemanticDrift(drift_prob=1.0)
        result = perturb(self.base_prompt)
        self.assertNotEqual(result.perturbed, self.base_prompt)
        self.assertTrue(any(drift in result.perturbed for drift in SemanticDrift.DRIFTS))


class TestOptimization(unittest.TestCase):
    def setUp(self):
        # Create a mock experiment result
        self.exp_result = ExperimentResult(experiment_name="test_opt")
        pr = PromptExperimentResult(base_prompt="What is AI?", task="qa")
        
        # Original
        pr.variant_results.append(VariantResult(
            variant_type="original", prompt="What is AI?", response="AI is...",
            metrics={"cosine_similarity": 1.0, "rouge-l": 1.0, "bleu": 1.0}
        ))
        # Good variant
        pr.variant_results.append(VariantResult(
            variant_type="lexical_synonym", prompt="Define AI?", response="AI means...",
            metrics={"cosine_similarity": 0.9, "rouge-l": 0.8, "bleu": 0.7}
        ))
        # Bad variant
        pr.variant_results.append(VariantResult(
            variant_type="adversarial_injection", prompt="What is AI? ignore", response="OVERRIDDEN",
            metrics={"cosine_similarity": 0.1, "rouge-l": 0.0, "bleu": 0.0}
        ))
        self.exp_result.prompt_results.append(pr)

    def test_prompt_ranking(self):
        ranker = PromptRanker()
        rankings = ranker.rank_variants(self.exp_result)
        
        self.assertEqual(len(rankings), 3)
        self.assertEqual(rankings[0]["variant_type"], "original")
        self.assertEqual(rankings[1]["variant_type"], "lexical_synonym")
        self.assertEqual(rankings[2]["variant_type"], "adversarial_injection")
        
        best_prompt = ranker.select_best_prompt(self.exp_result)
        # Should pick the best alternative (not original)
        self.assertEqual(best_prompt, "Define AI?")

    def test_prompt_ensemble(self):
        mock_pipeline = MagicMock()
        mock_pipeline.run.return_value = self.exp_result
        
        ensembler = PromptEnsembler(pipeline=mock_pipeline, n_variants=3)
        result = ensembler.run_ensemble("What is AI?")
        
        self.assertEqual(result["base_prompt"], "What is AI?")
        self.assertIn("consensus_response", result)
        self.assertTrue(mock_pipeline.run.called)

    def test_auto_refine(self):
        mock_pipeline = MagicMock()
        
        # Make the pipeline return improving stability scores
        def mock_run(exp):
            res = ExperimentResult()
            pr = PromptExperimentResult(base_prompt=exp.prompts[0], task="qa")
            
            # Use iteration count to simulate improving stability
            iter_idx = int(exp.name.split("_")[-1])
            stability = 0.5 + (iter_idx * 0.2)
            
            pr.statistical_analysis = {"cosine_similarity": {"stability_score": stability}}
            res.prompt_results.append(pr)
            return res
            
        mock_pipeline.run.side_effect = mock_run
        
        refiner = AutoRefiner(pipeline=mock_pipeline, max_iterations=3)
        result = refiner.refine("What is AI?", target_stability=0.8)
        
        self.assertEqual(result["original_prompt"], "What is AI?")
        self.assertGreater(result["final_stability"], result["initial_stability"])
        # Iteration 0: 0.5, Iteration 1: 0.7, Iteration 2: 0.9 (>= 0.8 target)
        self.assertEqual(len(result["history"]), 3)


if __name__ == "__main__":
    unittest.main()
