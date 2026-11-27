import argparse
import json
import time

from datetime import datetime
from pathlib import Path

from agent.loop import MAX_STEPS, MAX_LLM_CALLS, run_agent
from agent.reasoning import MODEL
from baseline import one_shot_answer, rag_answer

from kb.config import load_config
from kb.embedder import GeminiEmbedder
from kb.store import KnowledgeStore
from kb.tools import KnowledgeTools


def save_trace(payload: dict, mode: str) -> Path:
    directory = Path("traces")
    directory.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = directory / f"{mode}_{timestamp}.json"

    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    return path


def run_mode(
    goal: str,
    mode: str = "agent",
    max_steps: int = MAX_STEPS,
    max_llm_calls: int = MAX_LLM_CALLS,
    verbose: bool = True
) -> dict:
    if mode not in {"oneshot", "rag", "agent"}:
        raise ValueError(f"Unknown mode: {mode}")

    if max_steps < 1 or max_llm_calls < 1:
        raise ValueError("Limits must be positive integers")

    started = time.perf_counter()

    payload = {
        "mode": mode,
        "model": MODEL,
        "goal": goal
    }

    if mode == "oneshot":
        answer = one_shot_answer(goal)

        payload.update({
            "stop_reason": (
                "finish" if answer.strip()
                else "empty_response"
            ),
            "steps": 1,
            "llm_calls": 1,
            "tool_calls": 0,
            "embedding_calls": 0,
            "search_calls": 0,
            "read_calls": 0,
            "not_found_count": 0,
            "available_paths": [],
            "read_paths": [],
            "available_citations": [],
            "observations": [],
            "final_answer": answer,
            "trace": []
        })

    else:
        cfg = load_config()

        embedder = GeminiEmbedder(
            cfg.embed_model,
            cfg.embed_dim
        )

        store = KnowledgeStore(
            embedder=embedder,
            collection=cfg.collection,
            path=cfg.chroma_path
        )

        if store.count() == 0:
            raise RuntimeError("Knowledge index is empty")

        tools = KnowledgeTools(
            cfg.vault_path,
            store,
            cfg.top_k,
            cfg.max_distance
        )

        payload.update({
            "embedder": embedder.name,
            "collection": store.name,
            "top_k": cfg.top_k,
            "max_distance": cfg.max_distance,
            "indexed_chunks": store.count()
        })

        if verbose:
            print("COLLECTION:", store.name)
            print("EMBEDDER:", embedder.name)
            print("INDEXED CHUNKS:", store.count())
            print("TOP K:", cfg.top_k)
            print("MAX DISTANCE:", cfg.max_distance)

        if mode == "rag":
            result = rag_answer(goal, tools)
            payload.update(result)

            if verbose:
                print("\nRETRIEVED CONTEXT")
                print(result["observations"][0])

        else:
            state = run_agent(
                goal,
                tools=tools,
                max_steps=max_steps,
                max_llm_calls=max_llm_calls,
                verbose=verbose
            )

            payload.update({
                "stop_reason": state.stop_reason,
                "steps": state.step,
                "llm_calls": state.llm_calls,
                "tool_calls": state.tool_calls,
                "search_calls": state.search_calls,
                "read_calls": state.read_calls,
                "not_found_count": state.not_found_count,
                "available_paths": sorted(
                    state.available_paths
                ),
                "read_paths": sorted(
                    state.read_paths
                ),
                "available_citations": sorted(
                    state.citations
                ),
                "observations": state.observations,
                "final_answer": state.final_answer,
                "trace": state.trace
            })

        payload["embedding_calls"] = embedder.calls

    payload["seconds"] = round(
        time.perf_counter() - started, 3
    )

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optical Lens Knowledge Agent"
    )

    parser.add_argument("goal")

    parser.add_argument(
        "--mode",
        choices=["agent", "oneshot", "rag"],
        default="agent"
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=MAX_STEPS
    )

    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=MAX_LLM_CALLS
    )

    args = parser.parse_args()

    if args.max_steps < 1 or args.max_llm_calls < 1:
        parser.error("Limits must be positive integers")

    print("=" * 65)
    print("OPTICAL LENS KNOWLEDGE AGENT")
    print("=" * 65)
    print("MODEL:", MODEL)
    print("MODE:", args.mode)
    print("GOAL:", args.goal)

    payload = run_mode(
        args.goal,
        mode=args.mode,
        max_steps=args.max_steps,
        max_llm_calls=args.max_llm_calls
    )

    path = save_trace(payload, args.mode)

    print("\n" + "=" * 65)
    print("FINAL ANSWER")
    print("=" * 65)
    print(payload["final_answer"])

    print("\nEXECUTION STATISTICS")
    print("Stop reason:    ", payload["stop_reason"])
    print("Steps:          ", payload["steps"])
    print("LLM calls:      ", payload["llm_calls"])
    print("Tool calls:     ", payload["tool_calls"])
    print("Embedding calls:", payload["embedding_calls"])
    print("Search calls:   ", payload["search_calls"])
    print("Read calls:     ", payload["read_calls"])
    print("NOT_FOUND:      ", payload["not_found_count"])
    print("Time:           ", payload["seconds"], "s")
    print("Trace:          ", path)


if __name__ == "__main__":
    main()
