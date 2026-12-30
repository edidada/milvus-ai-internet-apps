"""Command-line entry point for serving the retrieval API."""

from __future__ import annotations

import argparse
import json

from milvus_ai_apps._version import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="milvus-ai-apps",
        description="Multi-tenant Milvus knowledge-base retrieval service",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command")
    serve = subparsers.add_parser("serve", help="Run the HTTP API with uvicorn")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    evaluate = subparsers.add_parser(
        "eval", help="Run offline retrieval evaluation on a JSON dataset"
    )
    evaluate.add_argument("--dataset", required=True, help="Path to evaluation JSON dataset")
    evaluate.add_argument("--tenant", default="eval", help="Tenant namespace used for evaluation")
    evaluate.add_argument("--top-k", type=int, default=5, help="Number of hits to retrieve")

    args = parser.parse_args(argv)
    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "milvus_ai_apps.api:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    if args.command == "eval":
        from milvus_ai_apps.config import Settings
        from milvus_ai_apps.evaluation import load_eval_dataset, run_evaluation
        from milvus_ai_apps.service import KnowledgeBaseService

        try:
            documents, cases = load_eval_dataset(args.dataset)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        service = KnowledgeBaseService(Settings())
        service.startup()
        try:
            metrics = run_evaluation(
                service, args.tenant, documents, cases, top_k=args.top_k
            )
        finally:
            service.shutdown()
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())