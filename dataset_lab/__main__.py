"""Local metadata commands. No file or image imports."""
import argparse
import json
from pathlib import Path
import sqlite3
from .store import Lab
from .rules import summary


def main():
    parser=argparse.ArgumentParser(prog="python -m dataset_lab")
    parser.add_argument("--home",type=Path,default=Path.home()/".jane-dataset-lab")
    sub=parser.add_subparsers(dest="cmd",required=True)
    for name in ("init","validate","export"):
        sub.add_parser(name)
    sub.add_parser("summary").add_argument("--dataset")
    sub.add_parser("inspect").add_argument("id")
    for name in ("dataset","asset","review"):
        action=sub.add_parser(name)
        action.add_argument("id")
        action.add_argument("--actor",required=True)
        if name=="dataset":
            action.add_argument("--name",required=True)
        if name=="review":
            action.add_argument("--state",required=True)
            action.add_argument("--reason",required=True)
    args=parser.parse_args()
    try:
        lab=Lab(args.home)
        if args.cmd=="init":
            result={"schema":lab.initialize()}
        elif args.cmd=="export":
            result=str(lab.export())
        elif args.cmd in ("dataset","asset","review"):
            if args.cmd=="dataset":
                data=dict(name=args.name,role="development")
            elif args.cmd=="asset":
                data=json.loads(input())
            else:
                data=dict(state=args.state,reason=args.reason)
            result={"head":lab.append(args.cmd,args.id,args.actor,data)}
        else:
            result=lab.manifest()
            rows=result.pop("records")
            if args.cmd=="inspect":
                result=next((r for r in rows if r["id"]==args.id),None)
                if result is None:raise ValueError("unknown record")
            elif args.cmd=="summary":
                if args.dataset:
                    if not any(r["kind"]=="dataset" and r["id"]==args.dataset for r in rows):
                        raise ValueError("unknown dataset")
                    rows=[r for r in rows if r["id"]==args.dataset or r["metadata"].get("dataset_id")==args.dataset]
                result=summary(rows)
        print(json.dumps(result,indent=2))
    except (ValueError,EOFError,OSError,sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
