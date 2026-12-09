import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.eval_retrieval import _load_specs, _validate_specs, evaluate_one


class RetrievalEvaluationTests(unittest.TestCase):
    def test_medical_evaluation_set_has_35_runnable_cases(self) -> None:
        specs = _load_specs(Path(__file__).resolve().parents[1] / "eval.json")

        self.assertEqual(len(specs), 35)
        self.assertEqual(
            sum(spec.get("status") == "blocked" for spec in specs),
            0,
        )
        self.assertEqual(
            next(spec for spec in specs if spec["id"] == "P-04")[
                "expected_term_counts"
            ],
            {"2%": 2},
        )

    def test_validation_rejects_duplicate_ids_and_invalid_term_counts(self) -> None:
        spec = {"id": "Q-01", "type": "fact", "query": "Find the fact"}
        with self.assertRaisesRegex(ValueError, "duplicate query id"):
            _validate_specs([spec, dict(spec)])

        with self.assertRaisesRegex(ValueError, "expected_term_counts"):
            _validate_specs(
                [
                    {
                        **spec,
                        "expected_term_counts": {"2%": 0},
                    }
                ]
            )

    def test_repeated_expected_term_must_appear_required_number_of_times(self) -> None:
        spec = {
            "id": "Q-01",
            "type": "sparse-table",
            "query": "Find the two rates",
            "expected_sources": ["label.pdf"],
            "expected_term_counts": {"2%": 2},
        }
        retrieved = [
            {"source": "label.pdf", "page": 1, "text": "Anxiety occurred at 2%."}
        ]
        with patch("scripts.eval_retrieval.retrieve_chunks", return_value=retrieved):
            result = evaluate_one(spec, "hybrid", 5)

        self.assertFalse(result["hit"])
        self.assertEqual(result["term_counts_missing"], {"2%": 2})


if __name__ == "__main__":
    unittest.main()
