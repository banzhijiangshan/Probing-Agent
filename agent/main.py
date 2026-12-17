"""Public CLI. No local model or service is needed for the default rule policy."""
import argparse,json,os,sys
from .config import CONF,dump
from .agent import DiagnosisAgent
from .tools.probing import Probing
from .models.base import build
from .memory.episodic import Archive
from .reporter import report

def main():
    p=argparse.ArgumentParser(prog="python -m agent")
    p.add_argument("--url",default=os.getenv("PROBING_MCP_URL"))
    p.add_argument("--expected",type=int,default=CONF["expected"])
    p.add_argument("--diagnose",action="store_true",help="multi-fault training diagnosis over Probing MCP")
    p.add_argument("--snapshot",help="replay a Probing JSONL capture with --diagnose")
    p.add_argument("--window",type=int,default=1,help="one-based line in --snapshot")
    p.add_argument("--stall-seconds",type=float,default=30)
    p.add_argument("--table",help="optional two-rank timing table, schema.table")
    p.add_argument("--question",default="检查训练情况并报告有效证据")
    p.add_argument("--budget",type=int,default=CONF["default_budget"])
    p.add_argument("--seed",type=int,default=CONF["seed"])
    p.add_argument("--backend",choices=["rule","qwen","vllm","openai","local"],default="rule")
    p.add_argument("--device",choices=["cpu","npu"],default="cpu")
    p.add_argument("--model")
    p.add_argument("--model-url")
    p.add_argument("--mode",choices=["json","free","letter","baseline"],default="baseline")
    p.add_argument("--archive")
    p.add_argument("--format",choices=["json","md"],default="json")
    args=p.parse_args()
    if args.snapshot and (not args.diagnose or args.window<1):
        p.error("--snapshot requires --diagnose and a positive --window")
    if not args.url and not args.snapshot:
        p.error("set --url or PROBING_MCP_URL")
    try:
        if args.snapshot:
            from .tools.signals import Snapshot
            with open(args.snapshot) as f:
                row=next((json.loads(line) for i,line in enumerate(f,1) if i==args.window),None)
            if not isinstance(row,dict) or not isinstance(row.get("observations"),dict) or "at" not in row:
                p.error("invalid snapshot or missing window")
            source=Snapshot(row["observations"],args.expected,row["at"])
        else:
            source=Probing(args.url,args.expected,args.table)
        model=build(args.backend,args.model,args.model_url,args.device)
        if args.diagnose:
            if args.table:
                p.error("--diagnose uses automatic table selection")
            state=DiagnosisAgent(source,model).diagnose(question=args.question,budget=args.budget,stall=args.stall_seconds)
        else:
            state=DiagnosisAgent(source,model).investigate(budget=args.budget,question=args.question,
                        mode=args.mode if model else "rule",seed=args.seed)
        if args.snapshot:
            state["source"]="training_snapshot"
        if args.archive:
            print("case",Archive(args.archive).store(state),file=sys.stderr)
        print(dump(state) if args.format=="json" else report(state))
        if args.diagnose and state["result"]["verified"]=="abstain":
            return 3
        if state["result"]["reason"] in ("stale","incomplete_membership_or_samples"):
            return 3
        return 0
    except (ValueError,RuntimeError,OSError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    sys.exit(main())
