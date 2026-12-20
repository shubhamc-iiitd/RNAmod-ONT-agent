"""Command line entry point: python -m rnamod_agent ..."""
from __future__ import annotations

import argparse
import os
import sys

from .llm import ChatClient, LLMError
from .loop import run_agent
from .tools import ToolError, Toolbox


def default_pipeline_dir():
    return os.environ.get("RNAMOD_PIPELINE_DIR", "../RNAmod_ONT_pipeline")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m rnamod_agent",
        description="Natural-language agent for the RNAmod-ONT pipeline.",
    )
    parser.add_argument(
        "request",
        nargs="*",
        help="What you want to do. Omit for an interactive prompt.",
    )
    parser.add_argument(
        "--pipeline-dir",
        default=default_pipeline_dir(),
        help="Path to the RNAmod-ONT checkout (env: RNAMOD_PIPELINE_DIR).",
    )
    parser.add_argument("--model", help="Model name (env: RNAMOD_AGENT_MODEL).")
    parser.add_argument(
        "--base-url",
        help="OpenAI-compatible endpoint (env: OPENAI_BASE_URL).",
    )
    parser.add_argument("--max-steps", type=int, default=12)
    return parser


def print_event(kind, payload):
    if kind == "tool":
        print(f"\n[tool] {payload['name']}({payload['arguments']})", flush=True)
    elif kind == "result":
        text = payload["result"]
        if len(text) > 1200:
            text = text[:1200] + "\n... (truncated)"
        print(text, flush=True)


def main(argv=None):
    args = build_parser().parse_args(argv)

    try:
        toolbox = Toolbox(args.pipeline_dir)
    except ToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    base_url = args.base_url or os.environ.get(
        "OPENAI_BASE_URL", "https://api.openai.com/v1"
    )
    if not os.environ.get("OPENAI_API_KEY") and "api.openai.com" in base_url:
        print(
            "error: OPENAI_API_KEY is not set. Use any OpenAI-compatible "
            "endpoint: set OPENAI_API_KEY (and optionally OPENAI_BASE_URL, "
            "RNAMOD_AGENT_MODEL).",
            file=sys.stderr,
        )
        return 2

    client = ChatClient(model=args.model, base_url=args.base_url)
    try:
        request = " ".join(args.request).strip()
        if request:
            answer, _ = run_agent(
                client, toolbox, request, args.max_steps, print_event
            )
            print(f"\n{answer}")
            return 0

        print("RNAmod-ONT-agent - type a request, or 'exit'.")
        while True:
            try:
                line = input("\n> ").strip()
            except EOFError:
                break
            if line.lower() in {"exit", "quit"}:
                break
            if not line:
                continue
            answer, _ = run_agent(client, toolbox, line, args.max_steps, print_event)
            print(f"\n{answer}")
        return 0
    except LLMError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
