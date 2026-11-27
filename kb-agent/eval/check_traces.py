import json
import re

from pathlib import Path


TRACE_DIR = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "experiments"
)

CITATION_PATTERN = re.compile(
    r"\[\[[^\]\n]+\]\]"
)


def inspect_trace(path):
    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    actions = [
        record["action"]
        for record in data["trace"]
    ]

    citations = set(
        CITATION_PATTERN.findall(
            data.get("final_answer") or ""
        )
    )

    available = set(
        data.get("available_citations", [])
    )

    unknown = citations - available

    finished = (
        data["stop_reason"] == "finish"
        and bool(actions)
        and actions[-1] == "finish"
    )

    searched = "search_knowledge" in actions

    valid = finished and searched and not unknown

    return {
        "file": path.name,
        "finished": finished,
        "searched": searched,
        "steps": data["steps"],
        "llm_calls": data["llm_calls"],
        "tool_calls": data["tool_calls"],
        "search_calls": data["search_calls"],
        "read_calls": data["read_calls"],
        "embedding_calls": data["embedding_calls"],
        "not_found": data["not_found_count"],
        "citations": len(citations),
        "unknown_citations": sorted(unknown),
        "rejected_actions": actions.count("rejected"),
        "actions": actions,
        "seconds": data["seconds"],
        "valid": valid
    }


def main():
    paths = sorted(
        TRACE_DIR.glob("agent-*.json")
    )

    if not paths:
        raise RuntimeError("No experiment traces found")

    results = []

    for path in paths:
        result = inspect_trace(path)
        results.append(result)

        print("\n" + "=" * 65)
        print("FILE:", result["file"])
        print("=" * 65)

        for key, value in result.items():
            if key != "file":
                print(f"{key}: {value}")

    print("\n=== TRACE VERIFICATION SUMMARY ===")

    valid_count = sum(
        result["valid"]
        for result in results
    )

    print("Total traces:", len(results))
    print("Valid traces:", valid_count)
    print(
        "Multistep traces:",
        sum(r["steps"] >= 3 for r in results)
    )
    print(
        "Unknown citations:",
        sum(
            len(r["unknown_citations"])
            for r in results
        )
    )
    print(
        "Total LLM calls:",
        sum(r["llm_calls"] for r in results)
    )
    print(
        "Total tool calls:",
        sum(r["tool_calls"] for r in results)
    )
    print(
        "Average time:",
        round(
            sum(r["seconds"] for r in results)
            / len(results),
            3
        )
    )

    print(
        "Status:",
        "OK"
        if valid_count == len(results)
        else "CHECK REQUIRED"
    )

    output = TRACE_DIR / "agent-trace-summary.json"

    output.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("Report:", output)


if __name__ == "__main__":
    main()
