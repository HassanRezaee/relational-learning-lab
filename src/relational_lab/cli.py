"""Command-line entry points for offline and real-data experiments."""
import argparse
import hashlib
from pathlib import Path
import pandas as pd
from .data import synthetic_events, load_f1, download_f1, f1_source_paths
from .experiment import read_config, run


def day(value):
    return int(pd.Timestamp(value).to_datetime64().astype("datetime64[D]").astype("int64"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="command",required=True)
    r = sp.add_parser("run",help="train and evaluate experiment grid")
    r.add_argument("--config",type=Path,default=Path("configs/reference.json"))
    r.add_argument("--dataset",choices=["synthetic","f1"],default="synthetic")
    r.add_argument("--data-dir",type=Path,default=Path("data/f1"))
    r.add_argument("--start",type=day,help="F1 lower date bound (inclusive)")
    r.add_argument("--end",type=day,help="F1 upper date bound (exclusive)")
    r.add_argument("--validation-date",type=day)
    r.add_argument("--test-date",type=day)
    r.add_argument("--lookback-days",type=int)
    r.add_argument("--out",type=Path,required=True)
    r.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    d = sp.add_parser("download-f1",help="fetch real source tables (network required)")
    d.add_argument("--out",type=Path,default=Path("data/f1"))
    d.add_argument("--revision",required=True,help="Hugging Face commit SHA, or main for exploration")
    rep = sp.add_parser("report",help="regenerate figures from stored predictions")
    rep.add_argument("--run",type=Path,required=True)
    args = p.parse_args(argv)
    if args.command == "download-f1":
        print(download_f1(args.out,args.revision)); return
    from .report import make_report
    if args.command == "report": make_report(args.run); return
    cfg = read_config(args.config)
    if args.lookback_days is not None: cfg["lookback_days"] = args.lookback_days
    if args.dataset == "synthetic":
        if any(v is not None for v in (args.start,args.end,args.validation_date,args.test_date)):
            p.error("Date flags apply only to real F1 data")
        events = synthetic_events(cfg["data_seed"],cfg["actors"],cfg["periods"],cfg["items"],cfg["contexts"])
        provenance = {"name":"synthetic relational panel","kind":"synthetic","task":"success conditional on participation"}
    else:
        events = load_f1(args.data_dir, args.start, args.end)
        paths = f1_source_paths(args.data_dir).values()
        provenance = {"name":"rel-f1 source tables","kind":"real","task":"top-three finish conditional on participation (custom; not official RelBench task)",
                      "source":"local Formula 1 tables (see input hashes); RelBench download supported","files":{str(p.relative_to(args.data_dir)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                      "start_day":args.start,"end_day":args.end}
    run(events,cfg,args.out,provenance,args.validation_date,args.test_date,args.device,progress=lambda s:print(s,flush=True))
    make_report(args.out)
    print(f"Report: {args.out / 'report.html'}")
