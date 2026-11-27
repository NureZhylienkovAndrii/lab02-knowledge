import argparse
import json
import time

from pathlib import Path
from statistics import mean

from kb.config import load_config
from kb.embedder import GeminiEmbedder
from kb.store import KnowledgeStore


SET_PATH = Path(__file__).with_name("retrieval_set.json")
RESULT_PATH = Path(__file__).with_name("results.json")


def evaluate(store, dataset, k=4, max_distance=0.45):
    if k < 1:
        raise ValueError("k must be positive")

    started = time.perf_counter()
    initial_calls = store.embedder.calls

    rows = []

    for item in dataset:
        expected = set(item["expected"])

        hits = store.search(
            item["query"],
            k=k
        )

        correct_hits = [
            (rank, hit)
            for rank, hit in enumerate(hits, 1)
            if hit.title in expected
        ]

        rank = (
            correct_hits[0][0]
            if correct_hits else None
        )

        best_distance = min(
            (hit.distance for hit in hits),
            default=None
        )

        correct_distance = min(
            (hit.distance for _, hit in correct_hits),
            default=None
        )

        accepted = [
            hit for hit in hits
            if hit.distance <= max_distance
        ]

        accepted_correct = any(
            hit.title in expected
            for hit in accepted
        )

        row = {
            "id": item["id"],
            "query": item["query"],
            "expected": item["expected"],
            "in_scope": bool(expected),
            "rank": rank,
            "best_distance": best_distance,
            "correct_distance": correct_distance,
            "accepted": bool(accepted),
            "accepted_correct": accepted_correct,
            "hits": [
                {
                    "rank": i,
                    "title": hit.title,
                    "path": hit.path,
                    "heading": hit.heading,
                    "distance": hit.distance,
                    "text": hit.text
                }
                for i, hit in enumerate(hits, 1)
            ]
        }

        rows.append(row)

        print(
            f"{item['id']} | "
            f"rank={str(rank):>4} | "
            f"distance={best_distance} | "
            f"{item['query']}"
        )

    positive = [r for r in rows if r["in_scope"]]
    negative = [r for r in rows if not r["in_scope"]]

    hit_at_k = mean(
        int(r["rank"] is not None)
        for r in positive
    ) if positive else 0.0

    mrr = mean(
        1 / r["rank"] if r["rank"] else 0.0
        for r in positive
    ) if positive else 0.0

    return {
        "embedder": store.embedder.name,
        "collection": store.name,
        "k": k,
        "max_distance": max_distance,
        "total_queries": len(rows),
        "in_scope": len(positive),
        "out_of_scope": len(negative),
        "hit_at_k": hit_at_k,
        "mrr": mrr,
        "out_of_scope_accepted": sum(
            r["accepted"] for r in negative
        ),
        "in_scope_correct_accepted": sum(
            r["accepted_correct"] for r in positive
        ),
        "embedding_calls": (
            store.embedder.calls - initial_calls
        ),
        "elapsed_seconds": round(
            time.perf_counter() - started, 3
        ),
        "rows": rows
    }


def calibrate(rows, thresholds):
    positive = [r for r in rows if r["in_scope"]]
    negative = [r for r in rows if not r["in_scope"]]

    results = []

    for threshold in thresholds:
        correct_accepted = sum(
            r["correct_distance"] is not None
            and r["correct_distance"] <= threshold
            for r in positive
        )

        false_accepted = sum(
            r["best_distance"] is not None
            and r["best_distance"] <= threshold
            for r in negative
        )

        recall = (
            correct_accepted / len(positive)
            if positive else 0.0
        )

        specificity = (
            1 - false_accepted / len(negative)
            if negative else 0.0
        )

        results.append({
            "threshold": threshold,
            "correct_accepted": correct_accepted,
            "correct_missed": len(positive) - correct_accepted,
            "false_accepted": false_accepted,
            "true_rejected": len(negative) - false_accepted,
            "recall": recall,
            "specificity": specificity,
            "balanced_score": (
                recall + specificity
            ) / 2
        })

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--k",
        type=int,
        default=4
    )

    args = parser.parse_args()

    cfg = load_config()

    embedder = GeminiEmbedder(
        model=cfg.embed_model,
        dim=cfg.embed_dim
    )

    store = KnowledgeStore(
        embedder=embedder,
        collection=cfg.collection,
        path=cfg.chroma_path
    )

    if store.count() == 0:
        raise RuntimeError("Knowledge index is empty")

    dataset = json.loads(
        SET_PATH.read_text(encoding="utf-8")
    )

    print("=== RETRIEVAL EVALUATION ===")
    print("Collection:", store.name)
    print("Embedder:", embedder.name)
    print("Stored chunks:", store.count())
    print("Queries:", len(dataset))
    print("Top K:", args.k)
    print("Current threshold:", cfg.max_distance)
    print()

    report = evaluate(
        store,
        dataset,
        k=args.k,
        max_distance=cfg.max_distance
    )

    print("\n=== METRICS ===")
    print(f"Hit@{args.k}: {report['hit_at_k']:.4f}")
    print(f"MRR: {report['mrr']:.4f}")
    print(
        "Correct accepted:",
        report["in_scope_correct_accepted"],
        "/",
        report["in_scope"]
    )
    print(
        "Out-of-scope accepted:",
        report["out_of_scope_accepted"],
        "/",
        report["out_of_scope"]
    )
    print("Embedding calls:", report["embedding_calls"])
    print("Elapsed seconds:", report["elapsed_seconds"])

    print("\n=== CALIBRATION DATA ===")

    for row in report["rows"]:
        best = row["best_distance"]
        correct = row["correct_distance"]

        best_text = f"{best:.6f}" if best is not None else "-"
        correct_text = f"{correct:.6f}" if correct is not None else "-"

        print(
            f"{row['id']} | "
            f"rank={str(row['rank']):>4} | "
            f"best={best_text:>8} | "
            f"correct={correct_text:>8} | "
            f"accepted={row['accepted']}"
        )

    thresholds = sorted(
        set(
            [round(i / 100, 2) for i in range(20, 81, 5)]
            + [cfg.max_distance]
        )
    )

    calibration = calibrate(
        report["rows"],
        thresholds
    )

    report["calibration"] = calibration

    print("\n=== THRESHOLD COMPARISON ===")
    print(
        f"{'Threshold':>10} "
        f"{'Correct':>8} "
        f"{'Missed':>8} "
        f"{'False':>8} "
        f"{'Rejected':>9} "
        f"{'Score':>8}"
    )

    for row in calibration:
        print(
            f"{row['threshold']:>10.2f} "
            f"{row['correct_accepted']:>8} "
            f"{row['correct_missed']:>8} "
            f"{row['false_accepted']:>8} "
            f"{row['true_rejected']:>9} "
            f"{row['balanced_score']:>8.4f}"
        )

    recommended = max(
        calibration,
        key=lambda row: (
            row["balanced_score"],
            -row["false_accepted"],
            -row["threshold"]
        )
    )

    report["recommended_threshold"] = recommended

    print(
        "\nRecommended threshold:",
        recommended["threshold"]
    )

    print("\n=== DISTANCE SEPARATION ===")

    positive = [
        r for r in report["rows"]
        if r["in_scope"]
    ]

    negative = [
        r for r in report["rows"]
        if not r["in_scope"]
    ]

    positive_distances = [
        r["correct_distance"]
        for r in positive
        if r["correct_distance"] is not None
    ]

    negative_distances = [
        r["best_distance"]
        for r in negative
        if r["best_distance"] is not None
    ]

    if positive_distances and negative_distances:
        upper = max(positive_distances)
        lower = min(negative_distances)

        print("Maximum correct distance:", round(upper, 6))
        print("Minimum out-of-scope distance:", round(lower, 6))

        if len(positive_distances) != len(positive):
            print("Perfect separation: NO (retrieval misses)")
        elif upper < lower:
            midpoint = (upper + lower) / 2

            print("Perfect separation: YES")
            print("Midpoint threshold:", round(midpoint, 6))

            report["separation_threshold"] = midpoint
        else:
            print("Perfect separation: NO")
            print("Distance ranges overlap")

    RESULT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nResults saved:", RESULT_PATH)
    print("Status: OK")


if __name__ == "__main__":
    main()
