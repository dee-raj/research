"""
Tests for Phase 5: Multi-Run and Batch Experiment components.
"""

import os
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.core.experiment import Experiment, ExperimentResult, PromptExperimentResult, VariantResult
from src.core.pipeline import Pipeline
from src.core.multi_run import MultiRunRunner, MultiRunExperimentResult, MultiRunVariantResult
from src.core.checkpoint import CheckpointManager
from src.core.batch_runner import BatchRunner, BatchExperimentEntry


class TestCheckpointManager(unittest.TestCase):
    """Test checkpointing mechanism."""

    def setUp(self):
        self.output_dir = "tests/test_outputs"
        self.exp_id = "test_chkpt_123"
        self.manager = CheckpointManager(self.output_dir, self.exp_id)
        # Clean up any existing
        self.manager.clear()

    def tearDown(self):
        self.manager.clear()
        if os.path.exists(self.output_dir) and not os.listdir(self.output_dir):
            os.rmdir(self.output_dir)

    def test_initialization(self):
        self.assertFalse(self.manager.has_checkpoint)
        self.assertEqual(self.manager.get_completed_runs(), [])
        self.assertEqual(self.manager.get_resume_index(), 0)

    def test_save_and_load(self):
        self.manager.save_run_checkpoint(
            run_index=0,
            seed=42,
            result_path="outputs/fake_result.json",
        )
        self.assertTrue(self.manager.has_checkpoint)
        self.assertEqual(self.manager.get_completed_runs(), [0])
        self.assertEqual(self.manager.get_resume_index(), 1)
        
        # Test paths
        paths = self.manager.get_completed_result_paths()
        self.assertEqual(paths, ["outputs/fake_result.json"])

    def test_clear(self):
        self.manager.save_run_checkpoint(0, 42, "path")
        self.assertTrue(self.manager.has_checkpoint)
        self.manager.clear()
        self.assertFalse(self.manager.has_checkpoint)


class TestMultiRunRunner(unittest.TestCase):
    """Test multi-run aggregation and variance calculations."""

    def setUp(self):
        self.mock_pipeline = MagicMock(spec=Pipeline)
        self.runner = MultiRunRunner(self.mock_pipeline, n_runs=3, base_seed=42)
        
        self.exp = Experiment(
            name="test_multirun",
            prompts=["What is AI?"],
            model_key="test_model"
        )
        
        # Create a mock result for the pipeline to return
        def make_mock_result(*args, **kwargs):
            res = ExperimentResult(experiment_name="test_multirun", model_name="test_model")
            pr = PromptExperimentResult(base_prompt="What is AI?", task="qa")
            # Original
            pr.variant_results.append(VariantResult(
                variant_type="original", prompt="What is AI?", response="AI is...",
                metrics={"bleu": 1.0, "cosine": 1.0}
            ))
            # Synonym
            pr.variant_results.append(VariantResult(
                variant_type="lexical_synonym", prompt="Define AI?", response="AI means...",
                metrics={"bleu": 0.5, "cosine": 0.8}
            ))
            pr.variance = {"bleu": 0.1}
            pr.statistical_analysis = {"bleu": {"stability_score": 0.5}}
            res.prompt_results.append(pr)
            return res
            
        self.mock_pipeline.run.side_effect = make_mock_result

    def test_seeds_generated(self):
        seeds = self.runner._generate_seeds()
        self.assertEqual(len(seeds), 3)
        self.assertEqual(len(set(seeds)), 3) # Should be unique

    def test_run_aggregation(self):
        result = self.runner.run(self.exp)
        
        # Assert pipeline was called n_runs times
        self.assertEqual(self.mock_pipeline.run.call_count, 3)
        
        # Check result structure
        self.assertIsInstance(result, MultiRunExperimentResult)
        self.assertEqual(result.n_runs, 3)
        self.assertEqual(len(result.prompt_results), 1)
        
        # Check aggregated variant
        pr = result.prompt_results[0]
        self.assertEqual(len(pr.variant_results), 2)
        
        synonym_vr = next(vr for vr in pr.variant_results if vr.variant_type == "lexical_synonym")
        
        # The mock returns the exact same metrics every time, so std should be 0 and mean should be exact
        self.assertEqual(synonym_vr.aggregated_metrics.n_runs, 3)
        self.assertAlmostEqual(synonym_vr.aggregated_metrics.mean["bleu"], 0.5)
        self.assertAlmostEqual(synonym_vr.aggregated_metrics.std["bleu"], 0.0)
        self.assertEqual(synonym_vr.response_consistency, 1.0) # exact same response returned

    def test_response_consistency(self):
        responses_identical = ["hello", "hello", "hello"]
        self.assertEqual(MultiRunRunner._compute_response_consistency(responses_identical), 1.0)
        
        responses_different = ["hello", "world", "test"]
        self.assertEqual(MultiRunRunner._compute_response_consistency(responses_different), 0.0)
        
        responses_mixed = ["hello", "hello", "world"]
        # Pairs: (0,1)=match, (0,2)=no, (1,2)=no -> 1 match out of 3 pairs
        self.assertAlmostEqual(MultiRunRunner._compute_response_consistency(responses_mixed), 1/3)


class TestBatchRunner(unittest.TestCase):
    """Test batch execution of multiple experiments."""

    def setUp(self):
        self.mock_pipeline = MagicMock(spec=Pipeline)
        
        def mock_factory(model_key):
            return self.mock_pipeline
            
        self.runner = BatchRunner(
            pipeline_factory=mock_factory,
            output_dir="tests/test_outputs/batch",
            enable_checkpoints=False
        )
        
        self.exp1 = Experiment(name="exp1", prompts=["A"], model_key="m1")
        self.exp2 = Experiment(name="exp2", prompts=["B"], model_key="m2")

    def test_queueing(self):
        self.runner.add_experiment(self.exp1, n_runs=1)
        self.runner.add_experiment(self.exp2, n_runs=2)
        self.assertEqual(len(self.runner._queue), 2)

    @patch("src.core.batch_runner.MultiRunRunner")
    def test_run_all_routing(self, mock_multirun_class):
        # Setup mock returns
        mock_res1 = MagicMock(spec=ExperimentResult)
        self.mock_pipeline.run.return_value = mock_res1
        
        mock_multirun_instance = MagicMock()
        mock_res2 = MagicMock(spec=MultiRunExperimentResult)
        mock_multirun_instance.run.return_value = mock_res2
        mock_multirun_class.return_value = mock_multirun_instance
        
        self.runner.add_experiment(self.exp1, n_runs=1)
        self.runner.add_experiment(self.exp2, n_runs=3) # Should route to multirun
        
        result = self.runner.run_all()
        
        # Verify routing
        self.assertEqual(self.mock_pipeline.run.call_count, 1) # exp1
        self.assertEqual(mock_multirun_instance.run.call_count, 1) # exp2
        
        # Verify results
        self.assertEqual(len(result.entries), 2)
        self.assertEqual(result.entries[0].status, "completed")
        self.assertEqual(result.entries[1].status, "completed")
        self.assertIsNotNone(result.entries[0].result)


if __name__ == "__main__":
    unittest.main()
