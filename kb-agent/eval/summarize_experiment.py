import csv
import json

from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT.parent / "docs" / "experiments" / "comparison"

ASSESSMENT = ROOT / "eval" / "manual_assessment.json"

MODES = ("oneshot", "rag", "agent")


def main() -> None:
    assessment = json.loads(
        ASSESSMENT.read_text(encoding="utf-8")
    )

    with (OUTPUT / "metrics.csv").open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)

    keys = {
        f"{row['id']}_{row['mode']}"
        for row in rows
    }

    assert len(rows) == 15
    assert len(keys) == 15
    assert keys == set(assessment)

    for row in rows:
        key = f"{row['id']}_{row['mode']}"
        result = assessment[key]

        assert result["correctness"] in {0, 1, 2}
        assert result["hallucination"] in {0, 1}

        row.update(result)

    with (OUTPUT / "metrics-assessed.csv").open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    summary = {}

    for mode in MODES:
        group = [
            row for row in rows
            if row["mode"] == mode
        ]

        count = len(group)

        correctness = sum(
            int(row["correctness"])
            for row in group
        )

        hallucinations = sum(
            int(row["hallucination"])
            for row in group
        )

        coverage = [
            float(row["note_coverage"])
            for row in group
            if row["note_coverage"] != ""
        ]

        summary[mode] = {
            "runs": count,
            "successful_finishes": sum(
                row["stop_reason"] == "finish"
                for row in group
            ),
            "correctness_total": correctness,
            "correctness_max": count * 2,
            "correctness_mean": round(
                correctness / count, 4
            ),
            "correctness_percent": round(
                correctness / (count * 2) * 100, 2
            ),
            "fully_correct": sum(
                int(row["correctness"]) == 2
                for row in group
            ),
            "groundedness_mean": round(
                mean(
                    float(row["groundedness"])
                    for row in group
                ), 4
            ),
            "hallucinations": hallucinations,
            "hallucination_rate": round(
                hallucinations / count, 4
            ),
            "note_coverage_mean": round(
                mean(coverage), 4
            ),
            "llm_calls_total": sum(
                int(row["llm_calls"])
                for row in group
            ),
            "embedding_calls_total": sum(
                int(row["embedding_calls"])
                for row in group
            ),
            "valid_citations_total": sum(
                int(row["valid_citation_count"])
                for row in group
            ),
            "invalid_citations_total": sum(
                int(row["invalid_citation_count"])
                for row in group
            ),
            "seconds_total": round(
                sum(
                    float(row["seconds"])
                    for row in group
                ), 3
            ),
            "seconds_mean": round(
                mean(
                    float(row["seconds"])
                    for row in group
                ), 3
            )
        }

    (OUTPUT / "summary.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("=" * 75)
    print("COMPARATIVE EXPERIMENT — FINAL SUMMARY")
    print("=" * 75)

    print(
        f"{'Metric':<33}"
        f"{'One-shot':>14}"
        f"{'Naive RAG':>14}"
        f"{'Agent':>14}"
    )

    print("-" * 75)

    for key in summary["oneshot"]:
        values = [
            summary[mode][key]
            for mode in MODES
        ]

        print(
            f"{key:<33}"
            + "".join(
                f"{str(value):>14}"
                for value in values
            )
        )

    print("-" * 75)
    print("Assessed runs:", len(rows))
    print("Status: OK")


if __name__ == "__main__":
    main()
