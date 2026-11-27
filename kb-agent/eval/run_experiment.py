import argparse
import csv
import json
import time

from pathlib import Path

from main import run_mode
from eval.citations import evaluate_trace


ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "eval" / "experiment_set.json"

OUTPUT = (
    ROOT.parent
    / "docs"
    / "experiments"
    / "comparison"
)

MODES = ("oneshot", "rag", "agent")

FIELDS = [
    "id",
    "type",
    "mode",
    "status",
    "correctness",
    "groundedness",
    "hallucination",
    "citation_count",
    "valid_citation_count",
    "invalid_citation_count",
    "note_coverage",
    "llm_calls",
    "embedding_calls",
    "tool_calls",
    "search_calls",
    "read_calls",
    "not_found_count",
    "steps",
    "seconds",
    "stop_reason",
    "assessment_notes"
]


def save_json(path: Path, data) -> None:
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


def make_row(case: dict, data: dict) -> dict:
    evaluation = evaluate_trace(
        data,
        case["expected_notes"]
    )

    row = {
        "id": case["id"],
        "type": case["type"],
        "mode": data["mode"],
        "status": (
            "OK"
            if data["stop_reason"] == "finish"
            else "CHECK_REQUIRED"
        ),
        "correctness": "",
        "hallucination": "",
        "assessment_notes": ""
    }

    for key in (
        "groundedness",
        "citation_count",
        "valid_citation_count",
        "invalid_citation_count",
        "note_coverage"
    ):
        row[key] = evaluation[key]

    for key in (
        "llm_calls",
        "embedding_calls",
        "tool_calls",
        "search_calls",
        "read_calls",
        "not_found_count",
        "steps",
        "seconds",
        "stop_reason"
    ):
        row[key] = data.get(key)

    return row


def save_table(rows: list[dict]) -> None:
    with (OUTPUT / "metrics.csv").open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(rows)


def save_answers(results: list[dict]) -> None:
    sections = [
        "# Comparative experiment",
        ""
    ]

    for data in results:
        sections.extend([
            f"## {data['id']} — {data['mode']}",
            "",
            f"**Запит:** {data['goal']}",
            "",
            "**Відповідь:**",
            "",
            data.get("final_answer") or "",
            "",
            f"**Статус:** {data['stop_reason']}",
            "",
            "---",
            ""
        ])

    (OUTPUT / "answers.md").write_text(
        "\n".join(sections),
        encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--delay",
        type=float,
        default=2.0
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    if args.delay < 0:
        parser.error("Delay must not be negative")

    dataset = json.loads(
        DATASET.read_text(encoding="utf-8")
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []
    rows = []

    total = len(dataset) * len(MODES)
    current = 0

    for case in dataset:
        for mode in MODES:
            current += 1

            name = f"{case['id']}_{mode}"

            path = OUTPUT / f"{name}.json"

            print(
                f"\n[{current}/{total}] "
                f"{case['id']} | {mode}",
                flush=True
            )

            if args.resume and path.exists():
                data = json.loads(
                    path.read_text(encoding="utf-8")
                )

                if (
                    data.get("goal") != case["query"]
                    or data.get("mode") != mode
                    or data.get("expected_notes")
                    != case["expected_notes"]
                ):
                    raise RuntimeError(
                        f"Saved result mismatch: {path}"
                    )

                print("Using saved result")

            else:
                data = run_mode(
                    case["query"],
                    mode=mode,
                    verbose=False
                )

                data.update({
                    "id": case["id"],
                    "type": case["type"],
                    "expected_notes": case["expected_notes"]
                })

                data["citation_evaluation"] = (
                    evaluate_trace(
                        data,
                        case["expected_notes"]
                    )
                )

                save_json(path, data)

                if current < total:
                    time.sleep(args.delay)

            row = make_row(case, data)

            results.append(data)
            rows.append(row)

            save_json(
                OUTPUT / "results.json",
                results
            )

            save_table(rows)
            save_answers(results)

            print("Stop reason:", row["stop_reason"])
            print("LLM calls:", row["llm_calls"])
            print("Embedding calls:", row["embedding_calls"])
            print("Groundedness:", row["groundedness"])
            print("Note coverage:", row["note_coverage"])
            print("Time:", row["seconds"], "s")

    print("\n" + "=" * 65)
    print("EXPERIMENT SUMMARY")
    print("=" * 65)
    print("Completed runs:", len(results))

    print(
        "Successful finishes:",
        sum(
            row["status"] == "OK"
            for row in rows
        )
    )

    print(
        "Total LLM calls:",
        sum(row["llm_calls"] for row in rows)
    )

    print(
        "Total embedding calls:",
        sum(row["embedding_calls"] for row in rows)
    )

    print(
        "Total execution time:",
        round(
            sum(row["seconds"] for row in rows),
            3
        ),
        "s"
    )

    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
