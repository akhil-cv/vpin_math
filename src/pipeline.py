"""End-to-end orchestration: data -> clocks -> BVC -> marks/observation
-> rolling SOI/VPIN -> OU-Poisson QML calibration -> diagnostics/plots.

Same contract as VPIN_Latent: `run_pipeline(config) -> dict`, flat imports
(`sys.path` includes src/), CLI `run.py` and notebooks share this code path.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import pandas as pd

try:
    from .data import load_nse_trades_kdb, load_trades, validate_trades
    from .clocks import build_clocks, derive_bucket_params
    from .bvc import run_bvc
    from .observation import build_model_frame, estimate_mark_moments
    from .imbalance import add_rolling_outputs
    from .ou_poisson import OuPoissonConfig
    from .estimation import fit_ou_poisson_qml
    from .diagnostics import summarize_series
    from .forecasts import add_block_forecasts, add_deviation_breaches
    from .plots import plot_horizon_forecast, plot_rolling_soi_vpin, plot_state_price, plot_states
except ImportError:
    from data import load_nse_trades_kdb, load_trades, validate_trades
    from clocks import build_clocks, derive_bucket_params
    from bvc import run_bvc
    from observation import build_model_frame, estimate_mark_moments
    from imbalance import add_rolling_outputs
    from ou_poisson import OuPoissonConfig
    from estimation import fit_ou_poisson_qml
    from diagnostics import summarize_series
    from forecasts import add_block_forecasts, add_deviation_breaches
    from plots import plot_horizon_forecast, plot_rolling_soi_vpin, plot_state_price, plot_states


def _json_default(value: Any):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _save_frame(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def _ou_config_from_dict(settings: Mapping[str, Any], m1: float, m2: float) -> OuPoissonConfig:
    allowed = set(OuPoissonConfig.__dataclass_fields__)
    unknown = set(settings).difference(allowed)
    if unknown:
        raise ValueError(f"Unknown model settings: {sorted(unknown)}")
    cfg = OuPoissonConfig(**dict(settings))
    if cfg.m1 is None:
        cfg.m1 = float(m1)
    if cfg.m2 is None:
        cfg.m2 = float(m2)
    return cfg


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=5, cwd=Path(__file__).resolve().parent.parent)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _manifest(config, symbol: str, status: str, extra: dict) -> dict:
    cfg_json = json.dumps(config, sort_keys=True, default=_json_default)
    return {
        "git_commit": _git_commit(),
        "config_hash": hashlib.sha256(cfg_json.encode()).hexdigest()[:16],
        "random_seed": config.get("model", {}).get("seed", 42),
        "python": sys.version.split()[0],
        "platform": platform.system(),
        "symbol": symbol, "status": status,
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        **extra,
    }


def run_pipeline(config: Mapping[str, Any]) -> dict[str, Any]:
    """Run the full OU-Poisson workflow for ONE symbol config."""
    config = dict(config)
    for section in ("data", "model", "output"):
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")

    output_root = Path(config["output"]["root"]).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    symbol_label = str((config["data"].get("symbols") or ["unknown"])[0])

    # 1. Trades (kdb or file).
    ds = dict(config["data"])
    if ds.get("source") == "kdb":
        trades = load_nse_trades_kdb(
            symbols=ds.get("symbols") or ds.get("symbol"),
            start=ds["start"], end=ds["end"],
            host=ds.get("host", "localhost"), port=int(ds.get("port", 5002)),
            session_start=ds.get("session_start", "09:15:00"),
            session_end=ds.get("session_end", "15:30:00"),
            include_session_end=bool(ds.get("include_session_end", True)))
    else:
        trades = load_trades(path=ds["path"], exchange=ds["exchange"],
                             columns=ds.get("columns"),
                             session_start=ds.get("session_start"),
                             session_end=ds.get("session_end"),
                             include_session_end=bool(ds.get("include_session_end", False)))
    data_summary = validate_trades(trades)

    # 2. Clocks (all built; the model fits config["model"]["series"] only).
    cs = dict(config.get("clocks", {}))
    if cs.pop("derive_bucket_params", False):
        cs["derived_params"] = derive_bucket_params(
            trades, intervals=cs.get("intervals", ("1min", "5min", "15min")),
            session_minutes_per_day=cs.get("session_minutes_per_day", 375))
    clocks = build_clocks(trades, **cs)

    # 3. BVC.
    bvc_results = run_bvc(clocks, **dict(config.get("bvc", {})))

    # 4. Mark moments (fixed externally for the structural fit).
    ms = dict(config.get("marks", {}))
    if ms.get("m1") is not None and ms.get("m2") is not None:
        marks_summary = {"m1": float(ms["m1"]), "m2": float(ms["m2"]), "source": "config (fixed)"}
        marks_daily = pd.DataFrame()
    else:
        marks_summary, marks_daily = estimate_mark_moments(
            trades, trim_quantiles=ms.get("trim_quantiles"))
        marks_summary["source"] = "raw unsigned trade sizes ('vol')"
    m1, m2 = float(marks_summary["m1"]), float(marks_summary["m2"])

    # 5. Observation frames + rolling outputs, per modelled series.
    model_settings = dict(config["model"])
    _fc_cfg = model_settings.pop("forecasts", {}) or {}
    _fc_map = {"horizons": "forecast_steps", "y_col": "forecast_y_col", "dt_mode": "forecast_dt_mode",
               "breach_quantile": "breach_quantile", "breach_window": "breach_window",
               "breach_min_periods": "breach_min_periods"}
    for _k, _v in _fc_cfg.items():
        model_settings.setdefault(_fc_map.get(_k, _k), _v)
    series_list = list(model_settings.pop("series", ["volume_1min", "volume_5min", "volume_15min"]))
    time_unit = model_settings.get("time_unit", "minutes")
    rolling_cfg = dict(config.get("rolling", {}))
    windows = rolling_cfg.pop("windows", [50])
    model_frames, rolling_results = {}, {}
    for name in series_list:
        if name not in bvc_results:
            raise ValueError(f"model.series entry {name!r} not produced by clocks; have {sorted(bvc_results)}")
        frame = build_model_frame(bvc_results[name], time_unit=time_unit)
        model_frames[name] = frame
        rolling_results[name] = add_rolling_outputs(frame, windows=windows, **rolling_cfg)

    # 6. Calibration dates (days_first shortcut or explicit dates).
    days = sorted(pd.to_datetime(trades["day"]).dt.date.unique().tolist())
    if "calibration_days_first" in model_settings and "calibration_start_day" not in model_settings:
        n_first = int(model_settings.pop("calibration_days_first"))
        model_settings["calibration_start_day"] = str(days[0])
        model_settings["calibration_end_day"] = str(days[min(n_first - 1, len(days) - 1)])
    calib_end = pd.Timestamp(model_settings["calibration_end_day"]).date()
    val_days = int(model_settings.pop("validation_days", 0) or 0)
    test_days = int(model_settings.pop("test_days", 0) or 0)

    def _split(day) -> str:
        if day <= calib_end:
            return "calibration"
        later = [d for d in days if d > calib_end]
        idx = later.index(day)
        return "validation" if idx < val_days else ("test" if idx < val_days + test_days else "rest")

    ou_config = _ou_config_from_dict(model_settings, m1, m2)
    ou_results, ou_parameters, starts_all = {}, {}, {}
    for name in series_list:
        frame = model_frames[name]
        print(f"[{symbol_label}] fitting {name} ({len(frame)} rows, model={ou_config.model}, "
              f"filter={ou_config.filter_method}) ...", flush=True)
        result, params, starts = fit_ou_poisson_qml(frame, ou_config)
        result = add_block_forecasts(result, params, horizons=tuple(ou_config.forecast_steps),
                                     y_col=ou_config.forecast_y_col, dt_mode=ou_config.forecast_dt_mode)
        result = add_deviation_breaches(result, horizons=tuple(ou_config.forecast_steps),
                                        quantile=float(ou_config.breach_quantile),
                                        window=int(ou_config.breach_window),
                                        min_periods=int(ou_config.breach_min_periods))
        print(f"[{symbol_label}] {name} done: quasi-nll={params['calibration_nll']:.1f} "
              f"success={params['optimizer_success']}", flush=True)
        result["split"] = pd.to_datetime(result["day"]).dt.date.map(_split)
        result = add_rolling_outputs(result, windows=windows, **rolling_cfg)
        ou_results[name] = result
        ou_parameters[name] = params
        starts_all[name] = starts

    # 7. Persist.
    saved: dict[str, Any] = {"trades": None, "clocks": {}, "bvc": {}, "model_frame": {},
                             "rolling": {}, "ou_poisson_state": {}, "plots": {}}
    save_intermediate = bool(config["output"].get("save_intermediate", True))
    if save_intermediate:
        saved["trades"] = str(_save_frame(trades, output_root / "data" / "trades.parquet"))
    diag_rows = []
    acf_lags = int(config.get("diagnostics", {}).get("acf_lags", 10))
    for name in series_list:
        sdir = output_root / name
        if save_intermediate:
            saved["clocks"][name] = str(_save_frame(clocks[name], sdir / "buckets.parquet"))
            saved["bvc"][name] = str(_save_frame(bvc_results[name], sdir / "bvc.parquet"))
            saved["model_frame"][name] = str(_save_frame(model_frames[name], sdir / "model_frame.parquet"))
            saved["rolling"][name] = str(_save_frame(rolling_results[name], sdir / "rolling.parquet"))
        saved["ou_poisson_state"][name] = str(_save_frame(ou_results[name], sdir / "ou_poisson_state.parquet"))
        starts_path = sdir / "optimizer_starts.csv"
        starts_all[name].to_csv(starts_path, index=False)
        saved.setdefault("optimizer_starts", {})[name] = str(starts_path)
        diag_rows.append({"series": name, **summarize_series(
            ou_results[name], acf_lags=acf_lags,
            rolling_cols=[f"soi_{w}" for w in windows] + [f"vpin_style_{w}" for w in windows])})

    params_path = output_root / "ou_poisson_parameters.json"
    params_path.write_text(json.dumps(ou_parameters, indent=2, default=_json_default), encoding="utf-8")
    saved["ou_poisson_parameters"] = str(params_path)
    (output_root / "mark_moments.json").write_text(
        json.dumps(marks_summary, indent=2, default=_json_default), encoding="utf-8")
    saved["mark_moments"] = str(output_root / "mark_moments.json")
    if len(marks_daily):
        marks_daily.to_csv(output_root / "mark_moments_daily.csv", index=False)
    diag_path = output_root / "diagnostics_summary.csv"
    pd.DataFrame(diag_rows).to_csv(diag_path, index=False)
    saved["diagnostics_summary"] = str(diag_path)

    # 8. Plots (optional).
    if config["output"].get("save_plots", True):
        tz = config["output"].get("display_timezone")
        for name, res in ou_results.items():
            pdir = output_root / "plots" / name
            fig, _ = plot_state_price(res, output_path=pdir / f"{name}_state_price.png", timezone=tz)
            plt.close(fig)
            fig, _ = plot_states(res, output_path=pdir / f"{name}_states.png", timezone=tz)
            plt.close(fig)
            w0 = int(windows[0]) if windows else 50
            fig, _ = plot_rolling_soi_vpin(res, soi_col=f"soi_{w0}", vpin_col=f"vpin_style_{w0}",
                                           output_path=pdir / f"{name}_rolling.png", timezone=tz)
            plt.close(fig)
            if config["output"].get("save_horizon_plots", True):
                for _h in ou_parameters[name].get("forecast_steps", []):
                    fig, _ = plot_horizon_forecast(
                        res, horizon=int(_h),
                        output_path=pdir / f"{name}_h{int(_h)}_forecast.png", timezone=tz)
                    plt.close(fig)
            saved["plots"][name] = str(pdir)

    manifest = _manifest(config, symbol_label, "ok", {
        "data_period": f"{data_summary.get('start_utc')} .. {data_summary.get('end_utc')}",
        "symbols": config["data"].get("symbols"), "series": series_list,
        "n_model_frames": {k: int(len(v)) for k, v in model_frames.items()}})
    manifest_path = output_root / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8")

    summary = {"data_summary": data_summary, "marks": marks_summary,
               "series": series_list, "ou_poisson_parameters": ou_parameters,
               "manifest": manifest, "saved": saved}
    summary_path = output_root / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")

    return {"trades": trades, "clocks": clocks, "bvc": bvc_results,
            "model_frames": model_frames, "rolling": rolling_results,
            "ou_poisson": ou_results, "ou_poisson_parameters": ou_parameters,
            "optimizer_starts": starts_all, "marks": marks_summary,
            "marks_daily": marks_daily, "data_summary": data_summary,
            "saved": saved, "summary_path": summary_path, "manifest_path": manifest_path}


def _deep_merge(base: dict, override: Mapping[str, Any]) -> dict:
    out = dict(base)
    for key, value in dict(override).items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(dict(out[key]), value)
        else:
            out[key] = deepcopy(value)
    return out


def _parse_tickers_file(path: Path) -> list[dict[str, Any]]:
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.replace("\t", ",").split(",") if p.strip()]
        if not parts or parts[0].lower() in {"ticker", "tickers"}:
            continue
        entry: dict[str, Any] = {"ticker": parts[0].upper()}
        if len(parts) > 1:
            entry["start"] = parts[1]
        if len(parts) > 2:
            entry["end"] = parts[2]
        entries.append(entry)
    return entries


def load_run_config(path: str | Path) -> list[dict[str, Any]]:
    """Multi-stock YAML/JSON: shared `defaults:` deep-merged per symbol."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ValueError("YAML config requires PyYAML (pip install pyyaml); use JSON instead.") from exc
        raw = yaml.safe_load(text) or {}
    else:
        raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    defaults = deepcopy(raw.get("defaults") or {k: v for k, v in raw.items()
                                                 if k not in ("symbols", "tickers_file")})
    symbols = raw.get("symbols")
    if symbols is None and raw.get("tickers_file"):
        symbols = _parse_tickers_file(Path(raw["tickers_file"]))
    if not symbols:
        return [deepcopy(defaults)]
    configs = []
    for item in symbols:
        entry = {"ticker": item} if isinstance(item, str) else dict(item)
        ticker = str(entry.pop("ticker")).upper()
        cfg = _deep_merge(deepcopy(defaults), entry)
        cfg.setdefault("data", {})["symbols"] = [ticker]
        if len(symbols) > 1 and Path(str(cfg.setdefault("output", {}).get("root", "result"))).name != ticker:
            cfg["output"]["root"] = str(Path(cfg["output"]["root"]) / ticker)
        configs.append(cfg)
    return configs


def run_for_symbols(configs: list[dict[str, Any]], fail_fast: bool = False):
    """One independent pipeline per symbol; writes top-level manifest.json."""
    results, manifest = {}, []
    for cfg in configs:
        symbols = cfg.get("data", {}).get("symbols") or cfg.get("data", {}).get("symbol") or []
        symbol = str(symbols[0]) if symbols else "unknown"
        root = str(cfg.get("output", {}).get("root", "result"))
        try:
            res = run_pipeline(cfg)
        except Exception as exc:  # noqa: BLE001 - recorded, loop continues
            manifest.append({"symbol": symbol, "status": "error", "output_root": root,
                             "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{symbol}] ERROR {type(exc).__name__}: {exc}")
            if fail_fast:
                break
            continue
        results[symbol] = res
        manifest.append({"symbol": symbol, "status": "ok", "output_root": root,
                         "n_series": len(res["ou_poisson"]),
                         "run_summary": str(res["summary_path"])})
        print(f"[{symbol}] ok -> {root} ({len(res['ou_poisson'])} series)")
    if configs:
        first_root = Path(str(configs[0].get("output", {}).get("root", "result")))
        mdir = first_root.parent if len(configs) > 1 else first_root
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_json_default),
                                            encoding="utf-8")
    return results, manifest


EXAMPLE_CONFIG = {
    "data": {"source": "kdb", "symbols": ["RELIANCE"], "start": "03012022", "end": "07092022",
             "host": "localhost", "port": 5002,
             "session_start": "09:15:00", "session_end": "15:30:00", "include_session_end": True},
    "clocks": {"intervals": ("1min", "5min", "15min"), "derive_bucket_params": True,
               "session_minutes_per_day": 375, "multifractal_base_interval": "1min",
               "multifractal_scales": (1, 5, 15), "multifractal_proxy": "trade_count"},
    "bvc": {"cdf_method": "normal", "volatility_window": 50, "volatility_min_periods": 20,
            "student_t_df": 5.0},
    "marks": {"trim_quantiles": None},
    "model": {"series": ["volume_1min", "volume_5min", "volume_15min"],
              "calibration_days_first": 5, "validation_days": 5, "test_days": 5,
              "model": "M4", "filter_method": "ukf", "time_unit": "minutes",
              "r_d": 0.0, "r_delta_init": 0.1, "min_observations": 100,
              "maxiter": 200, "n_starts": 4, "seed": 42, "reset_daily": True,
              "forecasts": {"horizons": [1, 5, 15], "y_col": "signed_imbalance",
                            "dt_mode": "actual", "breach_quantile": 0.90,
                            "breach_window": 250, "breach_min_periods": 50},
              "progress": True, "progress_every": 10},
    "rolling": {"windows": [50], "min_periods": 50, "reset_daily": False},
    "diagnostics": {"acf_lags": 10},
    "output": {"root": "result", "save_intermediate": True, "save_plots": True,
               "display_timezone": "Asia/Kolkata"},
}
