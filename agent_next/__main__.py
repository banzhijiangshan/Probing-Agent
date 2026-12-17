"""Read-only live MCP client and recorded observation reader."""
import argparse
import json
from . import Investigator, Live
from agent.tools.signals import Snapshot
from agent.models.local import Local


def main():
    p=argparse.ArgumentParser()
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--url')
    source.add_argument('--snapshot')
    p.add_argument('--expected',type=int)
    p.add_argument('--reference',help='JSON array of verified normal steps')
    p.add_argument('--model-socket')
    p.add_argument('--budget',default=6,type=int)
    p.add_argument('--stall',default=30,type=float)
    args=p.parse_args()
    engine=Investigator(Local(args.model_socket) if args.model_socket else None)
    def emit(source,ref):
        print(json.dumps(engine.diagnose(source,reference=ref,stall=args.stall,
                                         budget=args.budget),ensure_ascii=False))
    if args.url:
        if not args.expected or args.expected<1:
            p.error('--expected is required for live MCP')
        ref=None
        if args.reference:
            with open(args.reference) as f:
                ref=json.load(f)
        with Live(args.url,args.expected) as source:
            emit(source,ref)
    else:
        if args.reference:
            p.error('snapshot uses its own reference')
        with open(args.snapshot) as f:
            ref=json.loads(next(f))['reference']
            for line in f:
                d=json.loads(line)
                emit(Snapshot(d['observations'],d['n'],d['at']),ref)

if __name__=='__main__':
    main()
