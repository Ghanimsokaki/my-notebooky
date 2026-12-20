#!/usr/bin/env python
"""Talk to the engineering agent from a terminal.

    python scripts/chat.py                      # offline deterministic router
    MODELSCOPE_API_KEY=... python scripts/chat.py --llm
    python scripts/chat.py --ask "warp at 0.5c with a 100 m radius"

Every answer is produced by running the numerical modules in `notebooky/`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notebooky.agent import Agent, LLMClient  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", action="store_true",
                    help="force the LLM router (needs MODELSCOPE_API_KEY or OPENAI_API_KEY)")
    ap.add_argument("--model", default=None, help="override the model id")
    ap.add_argument("--ask", default=None, help="one-shot question, then exit")
    ap.add_argument("--full", action="store_true",
                    help="slower, bigger searches and surrogate")
    args = ap.parse_args()

    llm = LLMClient.from_env(model=args.model) if args.llm else LLMClient.from_env()
    if args.llm and llm is None:
        print("--llm given but no API key found (MODELSCOPE_API_KEY / OPENAI_API_KEY).")
        return 2

    agent = Agent(llm=llm, quick=not args.full)
    print(f"router: {'LLM ' + llm.model if llm else 'offline parser'}")
    print("type 'quit' to exit; 'help' for capabilities\n")

    if args.ask:
        out = agent.chat(args.ask)
        print(out["reply"])
        if out.get("artifacts"):
            print("\nfiles:", *out["artifacts"], sep="\n  ")
        return 0

    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"quit", "exit"}:
            break
        out = agent.chat(q)
        print("\n" + out["reply"])
        if out.get("tool"):
            print(f"\n[{out['tool']}]")
        if out.get("artifacts"):
            print("files:", *out["artifacts"], sep="\n  ")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
