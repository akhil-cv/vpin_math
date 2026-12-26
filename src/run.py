"""CLI entry point (thin wrapper over pipeline.run_pipeline / run_for_symbols).

    python src/run.py --config config/nse_kdb.yaml
    python src/run.py --config config/nse_kdb.yaml --symbols RELIANCE --no-plots
    python src/run.py --symbols RELIANCE --start 03012022 --end 20012022 --out result/cli_run
"""
from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import EXAMPLE_CONFIG, load_run_config, run_for_symbols, run_pipeline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OU-Poisson QML pipeline (same code path as notebooks).")
    parser.add_argument("--config", type=Path, default=None, help="YAML/JSON run configuration")
    parser.add_argument("--symbols", type=str, default=None, help="Comma-separated NSE symbols (kdb)")
    parser.add_argument("--start", type=str, default=None, help="Start date ddmmyyyy or yyyy-mm-dd")
    parser.add_argument("--end", type=str, default=None, help="End date ddmmyyyy or yyyy-mm-dd")
    parser.add_argument("--out", type=str, default=None, help="Output root directory")
    parser.add_argument("--no-plots", action="store_true", help="Skip all figures")
    parser.add_argument("--no-intermediate", action="store_true", help="Do not save intermediate parquets")
    parser.add_argument("--no-csv-results", action="store_true",
                        help="Do not write CSV twins (filtered/rolling) even under --out batch root")
    args = parser.parse_args(argv)

    def _apply(cfg, ticker=None):
        if args.start:
            cfg.setdefault("data", {})["start"] = args.start
        if args.end:
            cfg.setdefault("data", {})["end"] = args.end
        out = cfg.setdefault("output", {})
        if args.out:
            # Batch root (e.g. results): always append the ticker -> results/<TICKER>/...
            out["root"] = str(Path(args.out) / ticker) if ticker else args.out
            if ticker and not args.no_csv_results:
                out["save_csv_results"] = True
        if args.no_plots:
            out["save_plots"] = False
        if args.no_intermediate:
            out["save_intermediate"] = False
        return cfg

    if args.config:
        configs = load_run_config(args.config)
        if args.symbols:
            wanted = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
            configs = [c for c in configs
                       if str((c.get("data", {}).get("symbols") or [""])[0]).upper() in wanted]
            if not configs:
                raise SystemExit(f"No configured symbols match --symbols {sorted(wanted)}")
        configs = [_apply(c, str((c.get("data", {}).get("symbols") or [None])[0])) for c in configs]
        _results, manifest = run_for_symbols(configs)
        print("manifest:", manifest)
        return 0

    config = deepcopy(EXAMPLE_CONFIG)
    if args.symbols:
        config["data"]["source"] = "kdb"
        config["data"]["symbols"] = [s.strip() for s in args.symbols.split(",") if s.strip()]
    config = _apply(config)
    results = run_pipeline(config)
    print("data:", results["data_summary"])
    print("series:", {k: len(v) for k, v in results["ou_poisson"].items()})
    print("marks:", results["marks"])
    print("run_summary:", results["summary_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
