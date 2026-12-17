import json
from pathlib import Path

from src.gemini_client import GeminiClient


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.json"
REPORT_PATH = BASE_DIR / "evaluation_report.json"


def load_dataset():
    """Load evaluation cases from the JSON dataset."""

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_coverage(response: str, required_facts: list[str]) -> float:
    """Calculate the percentage of required facts found in the response."""

    if not required_facts:
        return 0.0

    response = response.lower()

    matched_facts = sum(
        fact.lower() in response
        for fact in required_facts
    )

    return round(matched_facts / len(required_facts) * 100, 2)


def evaluate_case(client: GeminiClient, case: dict) -> dict:
    """Generate and evaluate a response for one test case."""

    answer = client.generate_standalone_response(case["question"])

    score = calculate_coverage(
        answer,
        case["required_facts"],
    )

    return {
        "id": case["id"],
        "question": case["question"],
        "answer": answer,
        "required_facts": case["required_facts"],
        "coverage_score": score,
    }

def run_evaluation():
    """Run evaluation for all dataset cases and save the report."""

    dataset = load_dataset()
    client = GeminiClient()

    results = []

    for case in dataset:
        print(f"Evaluating: {case['id']}")

        result = evaluate_case(client, case)
        results.append(result)

        print(f"Coverage: {result['coverage_score']}%")
        print("-" * 40)

    average_score = round(
        sum(item["coverage_score"] for item in results) / len(results),
        2,
    ) if results else 0.0

    report = {
        "total_cases": len(results),
        "average_coverage": average_score,
        "results": results,
    }

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print(f"\nAverage Coverage: {average_score}%")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    run_evaluation()