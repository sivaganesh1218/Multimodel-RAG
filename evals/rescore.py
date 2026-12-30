
import json
from datetime import datetime
from pathlib import Path

from evals.metrics import is_rejected
from evals.evaluate import aggregate_results


RESULTS_DIR = Path(__file__).resolve().parent / "results"

REPORT_PATH = (
    RESULTS_DIR / "evaluation_20261230_135918_290028.json"
)


def main():

    with open(REPORT_PATH, "r", encoding="utf-8") as file:
        report = json.load(file)

    results = report["test_results"]

    original_summary = report["summary"]

    elapsed_seconds = original_summary[
        "performance_metrics"
    ]["total_evaluation_seconds"]

    corrected_cases = 0

    for result in results:

        if result["status"] != "success":
            continue

        old_rejected = result["rejected"]

        new_rejected = is_rejected(
            result["actual_answer"]
        )

        result["rejected"] = new_rejected

        result["scores"]["rejection_correct"] = (
            new_rejected == (not result["answerable"])
        )

        if old_rejected != new_rejected:

            corrected_cases += 1

            print(
                f"{result['id']}: "
                f"{old_rejected} -> {new_rejected}"
            )

    new_summary = aggregate_results(
        results,
        elapsed_seconds
    )

    # Preserve original measured performance metrics.
    new_summary["performance_metrics"] = (
        original_summary["performance_metrics"]
    )

    report["original_summary"] = original_summary

    report["summary"] = new_summary

    report["rescoring"] = {
        "source_report": REPORT_PATH.name,
        "timestamp": datetime.now().isoformat(),
        "corrected_cases": corrected_cases,
        "method": "Updated rejection phrase detection",
        "new_llm_calls": 0
    }

    output_path = RESULTS_DIR / (
        f"rescored_{datetime.now():%Y%m%d_%H%M%S}.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("RESCORED EVALUATION SUMMARY")
    print("=" * 60)

    print(json.dumps(new_summary, indent=2))

    print(f"\nCorrected cases: {corrected_cases}")
    print("Additional LLM calls: 0")
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
