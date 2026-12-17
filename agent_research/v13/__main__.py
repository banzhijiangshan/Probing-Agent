"""Read-only live diagnostics. Cooperative sampling belongs to the job controller."""

import argparse
import json

from agent.models.local import Local

from .native import NativeLive, installed, training


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--expected", type=int, required=True)
    p.add_argument("--catalog", action="store_true")
    p.add_argument("--model-socket")
    p.add_argument("--budget", type=int, default=6)
    p.add_argument("--question", default="检查训练状态")
    p.add_argument("--stall", type=float, default=30)
    args = p.parse_args()
    if args.catalog:
        with NativeLive(args.url, args.expected) as live:
            live.check()
            live.discover()
            output = {
                "tools": sorted(live.client.tools),
                "tables": sorted(live.tables) if live.tables else None,
                "skills": sorted(installed(live.client))
                if "list_skills" in live.client.tools
                else None,
            }
    else:
        output = training(
            args.url,
            args.expected,
            question=args.question,
            budget=args.budget,
            stall=args.stall,
            model=Local(args.model_socket) if args.model_socket else None,
        )
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
