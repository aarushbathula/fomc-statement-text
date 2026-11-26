"""Download the 1994-1999 FOMC statement texts listed in the FRASER manifest.

Only network step in the pipeline; run via `make fetch`. Files that already
exist are not fetched again. Downloaded text is treated as data only.
"""
from __future__ import annotations

import csv
import hashlib
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://fraser.stlouisfed.org/files/text/historical/FOMC/meetingdocuments/"
HERE = Path(__file__).resolve().parents[1] / "data" / "external" / "fraser"
UA = "Mozilla/5.0 (compatible; research-script)"


def main() -> int:
    out_dir = HERE / "statements"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(HERE / "meetings_1994_1999.csv", newline="")))
    log_path = HERE / "download_log.csv"
    log = {r["date"]: r for r in csv.DictReader(open(log_path, newline=""))} if log_path.exists() else {}
    failed = 0
    for r in rows:
        if not r["statement_file"]:
            continue
        dest = out_dir / f"{r['end_date']}.txt"
        url = BASE + r["statement_file"] + ".txt"
        if dest.exists() and r["end_date"] in log:
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as resp:
                status, body = resp.status, resp.read()
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"FAILED {url}: {e}", file=sys.stderr)
            failed += 1
            continue
        dest.write_bytes(body)
        log[r["end_date"]] = {"date": r["end_date"], "item_id": r["item_id"], "url": url, "status": status,
                              "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
                              "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        print(f"{status} {len(body):>6} B  {dest.name}")
        time.sleep(1)  # be polite
    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "item_id", "url", "status", "bytes", "sha256", "fetched_at"])
        w.writeheader()
        w.writerows(sorted(log.values(), key=lambda x: x["date"]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
