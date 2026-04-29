"""
Comprehensive tests for the PSOS framework.

Tests all core modules: config, perturbations, models, evaluation,
tasks, pipeline, and statistical analysis.
"""

import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestConfig(unittest.TestCase):
    """Test the Pydantic configuration system."""

    def test_model_config_defaults(self):
        from src.config.settings import ModelConfig
        config = ModelConfig()
        self.assertEqual(config.model_name, "google/flan-t5-base")
        self.assertEqual(config.temperature, 0.0)
        self.assertEqual(config.do_sample, False)
        self.assertEqual(config.max_new_tokens, 512)

    def test_model_config_validation(self):
        from src.config.settings import ModelConfig
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            ModelConfig(temperature=-1.0)
        with self.assertRaises(ValidationError):
            ModelConfig(top_p=2.0)

    def test_experiment_config_serialization(self):
        from src.config.settings import ExperimentConfig
        config = ExperimentConfig(name="test_exp", n_runs=3)
        data = config.model_dump()
        self.assertEqual(data["name"], "test_exp")
        self.assertEqual(data["n_runs"], 3)

    def test_experiment_config_save_load(self):
        from src.config.settings import ExperimentConfig
        config = ExperimentConfig(name="save_test", n_runs=5)
        path = "outputs/_test_config.json"
        config.save(path)
        loaded = ExperimentConfig.load(path)
        self.assertEqual(loaded.name, "save_test")
        self.assertEqual(loaded.n_runs, 5)
        os.remove(path)

    def test_perturbation_config(self):
        from src.config.settings import PerturbationConfig
        config = PerturbationConfig()
        self.assertIn("lexical", config.enabled_types)
        self.assertIn("syntactic", config.enabled_types)
        self.assertIn("semantic", config.enabled_types)
        self.assertEqual(config.lexical.n_synonyms, 3)

    def test_defaults(self):
        from src.config.defaults import DEFAULT_PROMPTS, SUPPORTED_METRICS, TASK_TYPES
        self.assertIn("question_answering", DEFAULT_PROMPTS)
        self.assertTrue(len(DEFAULT_PROMPTS["question_answering"]) >= 5)
        self.assertIn("bleu", SUPPORTED_METRICS)
        self.assertIn("question_answering", TASK_TYPES)

    def test_model_registry(self):
        from src.config.models import MODEL_REGISTRY, get_model_info
        self.assertIn("flan-t5-base", MODEL_REGISTRY)
        info = get_model_info("flan-t5-base")
        self.assertEqual(info.model_type, "seq2seq")
        self.assertEqual(info.model_id, "google/flan-t5-base")

    def test_model_registry_key_error(self):
        from src.config.models import get_model_info
        with self.assertRaises(KeyError):
            get_model_info("nonexistent_model")


class TestRegistry(unittest.TestCase):
    """Test the component registry system."""

    def test_component_registry(self):
        from src.core.registry import ComponentRegistry
        reg = ComponentRegistry("test")
        reg.register("foo", lambda: "bar")
        self.assertTrue(reg.has("foo"))
        self.assertEqual(reg.get("foo")(), "bar")
        self.assertIn("foo", reg.list_keys())

    def test_registry_key_error(self):
        from src.core.registry import ComponentRegistry
        reg = ComponentRegistry("test")
        with self.assertRaises(KeyError):
            reg.get("nonexistent")

    def test_global_registry(self):
        from src.core.registry import get_registry
        reg = get_registry()
        self.assertIsNotNone(reg)
        self.assertIsNotNone(reg.models)
        self.assertIsNotNone(reg.metrics)

    def test_decorator_registration(self):
        from src.core.registry import Registry
        reg = Registry()

        @reg.register_metric("test_metric")
        def my_metric(ref, hyp):
            return 1.0

        self.assertTrue(reg.metrics.has("test_metric"))
        self.assertEqual(reg.metrics.get("test_metric")("a", "b"), 1.0)


class TestPerturbations(unittest.TestCase):
    """Test all perturbation techniques."""

    def setUp(self):
        self.test_prompt = "Explain what machine learning is to a five year old"

    def test_perturbation_manager(self):
        from src.perturbations.manager import PerturbationManager
        pm = PerturbationManager()
        variants = pm.generate_variants(self.test_prompt)
        self.assertIn("original", variants)
        self.assertEqual(variants["original"], self.test_prompt)
        self.assertGreater(len(variants), 1)

    def test_perturbation_categories(self):
        from src.perturbations.manager import PerturbationManager
        pm = PerturbationManager()
        # Lexical only
        variants = pm.generate_variants(self.test_prompt, ["lexical"])
        has_lexical = any("lexical" in k for k in variants.keys())
        has_syntactic = any("syntactic" in k for k in variants.keys())
        self.assertTrue(has_lexical)
        self.assertFalse(has_syntactic)

    def test_synonym_replacement(self):
        from src.perturbations.lexical import SynonymReplacement
        perturb = SynonymReplacement()
        self.assertEqual(perturb.name, "lexical_synonym")
        self.assertEqual(perturb.category, "lexical")
        result = perturb(self.test_prompt)
        self.assertEqual(result.perturbation_type, "lexical_synonym")
        self.assertIsInstance(result.perturbed, str)

    def test_contraction_expansion(self):
        from src.perturbations.lexical import ContractionExpansion
        perturb = ContractionExpansion()
        result = perturb("I can't explain it")
        self.assertIsInstance(result.perturbed, str)

    def test_keyboard_typo(self):
        from src.perturbations.lexical import KeyboardTypo
        perturb = KeyboardTypo(typo_prob=1.0)  # Force typos
        result = perturb(self.test_prompt)
        self.assertIsInstance(result.perturbed, str)

    def test_word_dropout(self):
        from src.perturbations.lexical import WordDropout
        perturb = WordDropout(dropout_prob=0.5)
        result = perturb(self.test_prompt)
        self.assertIsInstance(result.perturbed, str)
        # Should have fewer words (probabilistic, but with high prob)

    def test_clause_reorder(self):
        from src.perturbations.syntactic import ClauseReorder
        perturb = ClauseReorder()
        result = perturb(self.test_prompt)
        self.assertEqual(result.category, "syntactic")

    def test_passive_active_swap(self):
        from src.perturbations.syntactic import PassiveActiveSwap
        perturb = PassiveActiveSwap()
        result = perturb("The cat was chased by the dog")
        self.assertIsInstance(result.perturbed, str)

    def test_question_transform(self):
        from src.perturbations.syntactic import QuestionTransform
        perturb = QuestionTransform()
        result = perturb("What is machine learning")
        self.assertIn("Explain your reasoning", result.perturbed)

    def test_semantic_paraphrase(self):
        from src.perturbations.semantic import SemanticParaphrase
        perturb = SemanticParaphrase()
        result = perturb(self.test_prompt)
        self.assertEqual(result.category, "semantic")

    def test_negation_flip(self):
        from src.perturbations.semantic import NegationFlip
        perturb = NegationFlip()
        # Add negation to positive prompt
        result = perturb(self.test_prompt)
        self.assertIn("not", result.perturbed.lower())
        # Remove negation from negative prompt
        result2 = perturb("I do not understand machine learning")
        self.assertNotIn("not", result2.perturbed.lower())

    def test_antonym_replacement(self):
        from src.perturbations.semantic import AntonymReplacement
        perturb = AntonymReplacement(replace_prob=1.0)
        result = perturb("This is a good and fast approach")
        self.assertIsInstance(result.perturbed, str)

    def test_perturbation_result_structure(self):
        from src.perturbations.base import PerturbationResult
        result = PerturbationResult(
            original="hello",
            perturbed="world",
            perturbation_type="test",
            category="test",
        )
        self.assertTrue(result.was_changed)
        result2 = PerturbationResult(
            original="hello",
            perturbed="hello",
            perturbation_type="test",
            category="test",
        )
        self.assertFalse(result2.was_changed)


class TestEvaluation(unittest.TestCase):
    """Test evaluation metrics."""

    def test_bleu_metric(self):
        from src.evaluation.lexical_metrics import BLEUMetric
        bleu = BLEUMetric()
        score = bleu.compute("the cat sat on the mat", "the cat sat on the mat")
        self.assertGreater(score, 0.5)
        score2 = bleu.compute("hello world", "completely different text")
        self.assertLess(score2, score)

    def test_rouge_metric(self):
        from src.evaluation.lexical_metrics import ROUGEMetric
        rouge = ROUGEMetric()
        scores = rouge.compute_all("the quick brown fox", "the quick brown fox")
        self.assertAlmostEqual(scores["rouge-1"], 1.0)
        self.assertAlmostEqual(scores["rouge-l"], 1.0)

    def test_chrf_metric(self):
        from src.evaluation.lexical_metrics import ChrFMetric
        chrf = ChrFMetric()
        score = chrf.compute("identical text here", "identical text here")
        self.assertGreater(score, 0.5)

    def test_edit_distance(self):
        from src.evaluation.lexical_metrics import EditDistanceMetric
        ed = EditDistanceMetric()
        score = ed.compute("hello", "hello")
        self.assertEqual(score, 1.0)
        score2 = ed.compute("hello", "world")
        self.assertLess(score2, 1.0)

    def test_cosine_similarity(self):
        from src.evaluation.semantic_metrics import CosineSimilarityMetric
        cosine = CosineSimilarityMetric()
        score = cosine.compute("machine learning is great", "machine learning is great")
        self.assertGreater(score, 0.9)

    def test_meteor_metric(self):
        from src.evaluation.advanced_metrics import METEORMetric
        meteor = METEORMetric()
        score = meteor.compute("the cat sat on the mat", "the cat sat on the mat")
        if score is not None:  # May not be available
            self.assertGreater(score, 0.5)

    def test_psi_from_scores(self):
        from src.evaluation.advanced_metrics import PromptSensitivityIndex
        scores = {
            "cosine_similarity": 0.9,
            "bleu": 0.8,
            "rouge-l": 0.85,
            "edit_distance": 0.75,
            "chrf": 0.7,
        }
        psi = PromptSensitivityIndex.compute_from_scores(scores)
        self.assertGreater(psi, 0.0)
        self.assertLess(psi, 1.0)
        # High scores → low sensitivity → low PSI
        self.assertLess(psi, 0.3)

    def test_evaluator_pair(self):
        from src.evaluation.evaluator import Evaluator
        ev = Evaluator(enable_meteor=True, enable_psi=True)
        metrics = ev.evaluate_pair("the cat sat on the mat", "the cat sat on a mat")
        self.assertIn("bleu", metrics)
        self.assertIn("rouge-1", metrics)
        self.assertIn("cosine_similarity", metrics)
        self.assertIn("edit_distance", metrics)
        self.assertIn("psi", metrics)


class TestStatisticalAnalysis(unittest.TestCase):
    """Test statistical analysis modules."""

    def setUp(self):
        import pandas as pd
        self.df = pd.DataFrame([
            {"variant_type": "original", "bleu": 1.0, "cosine_similarity": 1.0, "rouge-1": 1.0},
            {"variant_type": "lexical_synonym", "bleu": 0.8, "cosine_similarity": 0.9, "rouge-1": 0.85},
            {"variant_type": "lexical_typo", "bleu": 0.7, "cosine_similarity": 0.85, "rouge-1": 0.75},
            {"variant_type": "syntactic_reorder", "bleu": 0.5, "cosine_similarity": 0.7, "rouge-1": 0.6},
            {"variant_type": "semantic_negation", "bleu": 0.3, "cosine_similarity": 0.5, "rouge-1": 0.4},
        ])

    def test_variance_calculation(self):
        from src.evaluation.statistical import StatisticalAnalyzer
        analyzer = StatisticalAnalyzer()
        variance = analyzer.calculate_variance(self.df)
        self.assertIn("bleu_variance", variance)
        self.assertIn("bleu_std", variance)
        self.assertIn("bleu_mean", variance)
        self.assertGreater(variance["bleu_variance"], 0)

    def test_stability_analysis(self):
        from src.evaluation.statistical import StatisticalAnalyzer
        analyzer = StatisticalAnalyzer()
        stats = analyzer.calculate_statistical_significance(self.df)
        self.assertIn("bleu", stats)
        self.assertIn("stability_score", stats["bleu"])
        self.assertGreater(stats["bleu"]["stability_score"], 0)
        self.assertLess(stats["bleu"]["stability_score"], 1)

    def test_paired_t_test(self):
        from src.evaluation.advanced_stats import AdvancedStatisticalAnalyzer
        analyzer = AdvancedStatisticalAnalyzer()
        results = analyzer.paired_t_test(self.df)
        self.assertIn("bleu", results)
        self.assertIn("t_statistic", results["bleu"])
        self.assertIn("p_value", results["bleu"])
        self.assertIn("significant", results["bleu"])

    def test_anova(self):
        from src.evaluation.advanced_stats import AdvancedStatisticalAnalyzer
        analyzer = AdvancedStatisticalAnalyzer()
        results = analyzer.one_way_anova(self.df)
        # May or may not have results depending on group sizes
        self.assertIsInstance(results, dict)

    def test_cohens_d(self):
        from src.evaluation.advanced_stats import AdvancedStatisticalAnalyzer
        analyzer = AdvancedStatisticalAnalyzer()
        results = analyzer.cohens_d(self.df)
        self.assertIn("bleu", results)
        self.assertIn("cohens_d", results["bleu"])
        self.assertIn("effect_size", results["bleu"])

    def test_confidence_intervals(self):
        from src.evaluation.advanced_stats import AdvancedStatisticalAnalyzer
        analyzer = AdvancedStatisticalAnalyzer()
        results = analyzer.confidence_intervals(self.df)
        self.assertIn("bleu", results)
        self.assertLess(results["bleu"]["ci_lower"], results["bleu"]["ci_upper"])

    def test_full_analysis(self):
        from src.evaluation.advanced_stats import AdvancedStatisticalAnalyzer
        analyzer = AdvancedStatisticalAnalyzer()
        analysis = analyzer.full_analysis(self.df)
        self.assertIn("paired_t_tests", analysis)
        self.assertIn("effect_sizes", analysis)
        self.assertIn("confidence_intervals", analysis)
        self.assertIn("summary", analysis)

    def test_bonferroni_correction(self):
        from src.evaluation.advanced_stats import AdvancedStatisticalAnalyzer
        analyzer = AdvancedStatisticalAnalyzer()
        p_values = {"test1": 0.01, "test2": 0.04, "test3": 0.06}
        results = analyzer.bonferroni_correction(p_values, alpha=0.05)
        # corrected alpha = 0.05/3 ≈ 0.0167
        self.assertTrue(results["test1"]["significant_after_correction"])
        self.assertFalse(results["test2"]["significant_after_correction"])


class TestTasks(unittest.TestCase):
    """Test NLP task definitions."""

    def test_task_factory(self):
        from src.tasks.factory import create_task, list_tasks
        tasks = list_tasks()
        self.assertIn("question_answering", tasks)
        self.assertIn("summarization", tasks)
        self.assertIn("code_generation", tasks)
        self.assertIn("sentiment_analysis", tasks)

    def test_create_task(self):
        from src.tasks.factory import create_task
        task = create_task("question_answering")
        self.assertEqual(task.name, "question_answering")
        prompts = task.get_base_prompts()
        self.assertGreater(len(prompts), 0)
        criteria = task.get_evaluation_criteria()
        self.assertGreater(len(criteria), 0)

    def test_invalid_task(self):
        from src.tasks.factory import create_task
        with self.assertRaises(KeyError):
            create_task("nonexistent_task")

    def test_all_tasks_have_prompts(self):
        from src.tasks.factory import TASK_REGISTRY
        for name, cls in TASK_REGISTRY.items():
            task = cls()
            prompts = task.get_base_prompts()
            self.assertGreater(len(prompts), 0, f"Task {name} has no prompts")


class TestModelFactory(unittest.TestCase):
    """Test model factory and registry."""

    def test_list_available_models(self):
        from src.models.factory import list_available_models
        models = list_available_models()
        self.assertIn("flan-t5-base", models)
        self.assertIn("gpt2", models)

    def test_create_seq2seq_runner(self):
        from src.models.factory import create_model_runner
        runner = create_model_runner("flan-t5-base")
        self.assertFalse(runner.is_loaded)
        info = runner.get_model_info()
        self.assertEqual(info.model_type, "seq2seq")

    def test_create_causal_runner(self):
        from src.models.factory import create_model_runner
        runner = create_model_runner("gpt2")
        self.assertFalse(runner.is_loaded)
        info = runner.get_model_info()
        self.assertEqual(info.model_type, "causal")

    def test_infer_model_type(self):
        from src.models.factory import _infer_model_type
        self.assertEqual(_infer_model_type("google/flan-t5-base"), "seq2seq")
        self.assertEqual(_infer_model_type("facebook/bart-large"), "seq2seq")
        self.assertEqual(_infer_model_type("openai-community/gpt2"), "causal")
        self.assertEqual(_infer_model_type("microsoft/phi-2"), "causal")


class TestExperiment(unittest.TestCase):
    """Test experiment data model."""

    def test_experiment_creation(self):
        from src.core.experiment import Experiment
        exp = Experiment(
            name="test",
            prompts=["Hello", "World"],
            model_key="flan-t5-base",
        )
        self.assertEqual(exp.name, "test")
        self.assertEqual(len(exp.prompts), 2)
        data = exp.to_dict()
        self.assertIn("id", data)
        self.assertIn("created_at", data)

    def test_experiment_result_dataframe(self):
        from src.core.experiment import ExperimentResult, PromptExperimentResult, VariantResult
        result = ExperimentResult(model_name="test-model")
        pr = PromptExperimentResult(base_prompt="Hello", task="qa")
        pr.variant_results.append(VariantResult(
            variant_type="original",
            prompt="Hello",
            response="Hi there",
            metrics={"bleu": 1.0, "cosine_similarity": 1.0},
        ))
        pr.variant_results.append(VariantResult(
            variant_type="lexical_synonym",
            prompt="Greetings",
            response="Hey there",
            metrics={"bleu": 0.5, "cosine_similarity": 0.8},
        ))
        result.prompt_results.append(pr)

        df = result.to_dataframe()
        self.assertEqual(len(df), 2)
        self.assertIn("bleu", df.columns)
        self.assertIn("variant_type", df.columns)

    def test_experiment_result_save_load(self):
        from src.core.experiment import ExperimentResult, PromptExperimentResult, VariantResult
        result = ExperimentResult(model_name="test")
        pr = PromptExperimentResult(base_prompt="Test", task="qa")
        pr.variant_results.append(VariantResult(
            variant_type="original", prompt="Test", response="Response",
        ))
        result.prompt_results.append(pr)

        path = result.save("outputs")
        self.assertTrue(os.path.exists(path))

        loaded = ExperimentResult.load(path)
        self.assertEqual(loaded.model_name, "test")
        self.assertEqual(len(loaded.prompt_results), 1)
        os.remove(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
