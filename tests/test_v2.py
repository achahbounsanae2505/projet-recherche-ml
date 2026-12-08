import json
import statistics
import tempfile
import unittest
from pathlib import Path

from agents import (
    AnalysteXAIAgent, BibliographeAgent, CodeurAgent, RedacteurAgent, ReviewerAgent,
    ReportVerificationError,
)
from llm_router import LLMRouter
from main import run_script


class BibliographeTests(unittest.TestCase):
    def test_records_from_public_apis_are_written_as_bibtex(self):
        arxiv_response = b"""<?xml version="1.0"?>
        <feed xmlns="http://www.w3.org/2005/Atom"
              xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry>
            <id>https://arxiv.org/abs/2401.12345v2</id>
            <published>2024-01-03T00:00:00Z</published>
            <title>Verified study</title><summary>Observed abstract.</summary>
            <author><name>Example Author</name></author>
            <arxiv:doi>10.1234/example</arxiv:doi>
          </entry>
        </feed>"""
        semantic_response = json.dumps({"data": [{
            "title": "Verified study",
            "authors": [{"name": "Example Author"}],
            "year": 2024,
            "abstract": "Observed abstract.",
            "externalIds": {"DOI": "10.1234/example"},
            "url": "https://example.org/paper",
        }]}).encode()
        agent = BibliographeAgent()
        agent._request = lambda url: (
            arxiv_response if "export.arxiv.org" in url else semantic_response
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            results = agent.search("verified study")
            agent.write_artifacts(results, temp_dir)
            bib = (Path(temp_dir) / "references.bib").read_text(encoding="utf-8")
            state_of_art = (Path(temp_dir) / "etat_de_lart.md").read_text(encoding="utf-8")

        self.assertEqual(len(results["records"]), 1)
        self.assertIn("doi = {10.1234/example}", bib)
        self.assertIn("eprint = {2401.12345v2}", bib)
        self.assertIn("Observed abstract.", state_of_art)

    def test_offline_mode_does_not_invent_references(self):
        results = BibliographeAgent().search("offline question", offline=True)
        self.assertEqual(results["records"], [])
        self.assertEqual(results["errors"], [])


class AgentContractTests(unittest.TestCase):
    @staticmethod
    def mock_router():
        return LLMRouter(
            models={"mock": {"provider": "mock", "model": "mock"}},
            phases={"analyse_xai": "mock", "review": "mock"},
        )

    def test_xai_extracts_false_positives_and_false_negatives(self):
        agent = AnalysteXAIAgent(self.mock_router())
        analysis = agent.analyze({
            "confusion_matrix": [[9, 2], [3, 8]],
            "feature_importance": [{"feature": "x", "importance": 0.4}],
            "calibration": {"brier_score": 0.12},
        })
        self.assertEqual(analysis["error_analysis"]["false_positives"], 2)
        self.assertEqual(analysis["error_analysis"]["false_negatives"], 3)
        self.assertEqual(analysis["feature_importance"][0]["feature"], "x")

    def test_review_in_mock_is_explicitly_non_scientific(self):
        agent = ReviewerAgent(self.mock_router())
        result = agent.review("demo", {}, {})
        self.assertEqual(result["verdict"], "non évaluable — mode démonstration")

    def test_decimal_verification_rejects_unreported_numbers(self):
        with self.assertRaises(ReportVerificationError):
            RedacteurAgent.verify_report_numbers(
                "La performance est 0.93.", {"accuracy": 0.83}
            )
        RedacteurAgent.verify_report_numbers(
            "La performance est 0.83.", {"accuracy": 0.83}
        )

    def test_ollama_is_a_zero_cost_provider(self):
        router = LLMRouter(
            models={"local": {
                "provider": "ollama", "model": "llama3.1:8b",
            }},
            phases={"review": "local"},
        )
        self.assertEqual(router._cost(router.models["local"], 100, 100), 0.0)

    def test_result_contract_checks_aggregates_p_value_and_figure_dpi(self):
        from PIL import Image
        from scipy.stats import ttest_rel

        scores = [0.8, 0.7, 0.9]
        baseline = [0.5, 0.5, 0.5]
        metrics = [{"accuracy": value} for value in scores]
        p_value = float(ttest_rel(scores, baseline).pvalue)
        with tempfile.TemporaryDirectory() as temp_dir:
            figure_dir = Path(temp_dir) / "figures"
            figure_dir.mkdir()
            for name in ("roc_pr.png", "confusion_matrix.png"):
                Image.new("RGB", (20, 20)).save(figure_dir / name, dpi=(300, 300))
            results = {
                "seed_results": [
                    {"seed": seed, "metrics": metric}
                    for seed, metric in zip((42, 43, 44), metrics)
                ],
                "aggregate_metrics": {
                    "accuracy": {
                        "mean": statistics.mean(scores),
                        "std": statistics.stdev(scores),
                    }
                },
                "statistical_tests": [{
                    "test": "paired_t_test",
                    "metric": "accuracy",
                    "model_scores": scores,
                    "baseline_scores": baseline,
                    "p_value": p_value,
                }],
                "figures": {
                    "roc_pr": "figures/roc_pr.png",
                    "confusion_matrix": "figures/confusion_matrix.png",
                },
            }
            CodeurAgent.validate_results(results, temp_dir, expected_seeds=[42, 43, 44])
            results["aggregate_metrics"]["accuracy"]["std"] = 0.0
            with self.assertRaisesRegex(ValueError, "écart-type"):
                CodeurAgent.validate_results(results, temp_dir)


class ScriptExecutionTests(unittest.TestCase):
    def test_isolated_script_can_import_matplotlib_without_user_profile(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            script = run_dir / "experiment.py"
            output = run_dir / "raw_results.json"
            script.write_text(
                "import argparse, json, os, matplotlib\n"
                "from pathlib import Path\n"
                "parser = argparse.ArgumentParser()\n"
                "parser.add_argument('--output', required=True)\n"
                "output = Path(parser.parse_args().output)\n"
                "config = Path(os.environ['MPLCONFIGDIR'])\n"
                "output.write_text(json.dumps({'config_dir_exists': config.is_dir()}))\n",
                encoding="utf-8",
            )
            result = run_script(script, output, run_dir, timeout=30)
            self.assertTrue(result["config_dir_exists"])


if __name__ == "__main__":
    unittest.main()
