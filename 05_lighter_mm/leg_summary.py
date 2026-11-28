"""Summarise live rotation legs from run_mm logs.

Per leg: start/end account equity (from consecutive 'live equity start' lines), delta,
approx fills (position deltas), approx traded notional (vol_base * mid), cut, remaining
position, and turnover per hour as a multiple of the leg's principal.

CLI: python 05_lighter_mm/leg_summary.py [--dir data/live] [--venue rh,mainnet]
"""
import argparse
import ast
import glob
import json
import os
import re
import urllib.request
from datetime import datetime

EQ = re.compile(r"live equity start ([\d.]+) USDC")
PNL = re.compile(r"\[pnl\] (\S+)\s+inv=([+-][\d.]+).*?cut=([\d.]+)%.*?tox=(\d+)/(\d+).*?stats=(\{.*\})")
MID = re.compile(r"mid=([\d.]+)")
START = re.compile(r"=== \S+ venue=(\w+) symbols=(\S+) minutes=(\d+)")


def account_equity(rest: str, idx: int) -> float | None:
    try:
        url = f"{rest}/api/v1/account?by=index&value={idx}"
        d = json.loads(urllib.request.urlopen(url, timeout=6).read())
        return float(d["accounts"][0]["collateral"])
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/live")
    ap.add_argument("--rh-rest", default="https://api.rh.lighter.xyz")
    ap.add_argument("--mainnet-rest", default="https://mainnet.zklighter.elliot.ai")
    ap.add_argument("--rh-account", type=int, default=int(os.environ.get("RH_ACCOUNT_INDEX", "0")))
    ap.add_argument("--mainnet-account", type=int, default=int(os.environ.get("MAINNET_ACCOUNT_INDEX", "0")))
    a = ap.parse_args()

    legs = []
    for path in sorted(glob.glob(os.path.join(a.dir, "*.log")), key=os.path.getmtime):
        name = os.path.basename(path)
        if not re.match(r"(rh|mainnet)_", name):
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        m_eq = EQ.search(text)
        if not m_eq:
            continue
        pnl = PNL.findall(text)
        last_mid = float(MID.findall(text)[-1]) if MID.findall(text) else 0.0
        stats = {}
        if pnl:
            try:
                # the log prints dict(stats) -> single quotes; json.loads rejects those
                stats = ast.literal_eval(pnl[-1][5])
            except Exception:
                stats = {}
        stamps = re.findall(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", text, re.M)
        hours = 10 / 60
        if len(stamps) >= 2:
            try:
                hours = (datetime.strptime(stamps[-1], "%Y-%m-%d %H:%M:%S")
                         - datetime.strptime(stamps[0], "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600
            except ValueError:
                pass
        legs.append({
            "hours": hours,
            "file": name,
            "venue": name.split("_")[0],
            "symbol": name.split("_")[1],
            "start_equity": float(m_eq.group(1)),
            "last_mid": last_mid,
            "cut": float(pnl[-1][2]) if pnl else None,
            "tox": (int(pnl[-1][3]), int(pnl[-1][4])) if pnl else None,
            "stats": stats,
            "vol_base": stats.get("vol_base", 0.0),
            "fill_events": stats.get("fill_events", 0),
            "place": (stats.get("place_buy", 0), stats.get("place_sell", 0)),
            "flatten": {k: v for k, v in stats.items() if k.startswith("flatten_")},
        })
    legs.sort(key=lambda r: os.path.getmtime(os.path.join(a.dir, r["file"])))

    rh_eq = account_equity(a.rh_rest, a.rh_account)
    mn_eq = account_equity(a.mainnet_rest, a.mainnet_account)
    for i, leg in enumerate(legs):
        nxt = next((x for x in legs[i + 1:] if x["venue"] == leg["venue"]), None)
        leg["end_equity"] = nxt["start_equity"] if nxt else (rh_eq if leg["venue"] == "rh" else mn_eq)
        leg["pnl"] = (leg["end_equity"] or 0) - leg["start_equity"]
        vol_usd = leg["vol_base"] * leg["last_mid"]
        leg["hours"] = leg.get("hours") or (10 / 60)
        leg["vol_usd"] = vol_usd
        leg["turnover_per_h"] = vol_usd / max(leg["hours"], 1e-6)
        leg["x_principal"] = leg["turnover_per_h"] / leg["start_equity"] if leg["start_equity"] else None

    print(f"{'leg':28s} {'start':>8s} {'end':>8s} {'pnl':>8s} {'fills':>5s} {'vol$':>9s} "
          f"{'turn/h$':>9s} {'x本金':>6s} {'cut%':>5s} {'flatten'}")
    for leg in legs:
        print(f"{leg['venue'] + ':' + leg['symbol']:28s} {leg['start_equity']:8.4f} "
              f"{(leg['end_equity'] or 0):8.4f} {leg['pnl']:+8.4f} {leg['fill_events']:5d} "
              f"{leg['vol_usd']:9.1f} {leg['turnover_per_h']:9.1f} "
              f"{(leg['x_principal'] or 0):6.2f} {(leg['cut'] or 0):5.1f} {leg['flatten']}")
    print(f"\naccount equity now: rh={rh_eq} mainnet={mn_eq}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
