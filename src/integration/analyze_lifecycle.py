import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


def _load_events(path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    if not path.exists():
        print(f"Log file {path} does not exist")
        return events

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # В lifecycle.log каждая строка уже чистый JSON
            try:
                ev = json.loads(line)
                events.append(ev)
            except json.JSONDecodeError:
                continue
    return events


def analyze(path: Path) -> None:
    events = _load_events(path)
    if not events:
        print("No lifecycle events found.")
        return

    events.sort(key=lambda e: e.get("ts_ms", 0))
    t0 = events[0].get("ts_ms", 0)
    t1 = events[-1].get("ts_ms", 0)
    duration_s = max(1.0, (t1 - t0) / 1000.0)

    # FPS по событиям detected
    detected = [e for e in events if e.get("event") == "detected"]
    fps = len(detected) / duration_s

    # latency detected -> queued по cookie_id
    first_detect: Dict[int, int] = {}
    latencies: List[int] = []
    for e in events:
        if "cookie_id" not in e:
            continue
        cid = int(e["cookie_id"])
        if e["event"] == "detected":
            first_detect.setdefault(cid, e.get("ts_ms", 0))
        elif e["event"] == "queued" and cid in first_detect:
            dt = e.get("ts_ms", 0) - first_detect[cid]
            if dt >= 0:
                latencies.append(dt)

    # статистика по событиям
    by_event = Counter(e.get("event") for e in events)

    # браковка координат и ошибки команд
    invalid = by_event.get("invalid", 0)
    queued = by_event.get("queued", 0)
    failed = by_event.get("failed", 0) + by_event.get("timeout", 0)
    ack = by_event.get("ack", 0)

    print(f"Analyzed file: {path}")
    print(f"Duration:     {duration_s:.1f} s")
    print(f"Detected:     {len(detected)} events")
    print(f"FPS (CV->coords): {fps:.1f}")

    if latencies:
        avg = sum(latencies) / len(latencies)
        p95 = sorted(latencies)[int(0.95 * len(latencies)) - 1]
        print(f"Latency detected->queued: avg={avg:.1f} ms, p95={p95:.1f} ms")

    print(f"Queued cmds:  {queued}")
    print(f"ACK cmds:     {ack}")
    print(f"Failed/timeout cmds: {failed}")
    if queued:
        print(f"Fail ratio:   {failed / queued * 100:.1f} %")

    if detected:
        print(f"Invalid coords: {invalid} ({invalid / len(detected) * 100:.1f} %)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze lifecycle.log for FPS, latency and errors."
    )
    parser.add_argument(
        "logfile",
        nargs="?",
        default="lifecycle.log",
        help="Path to lifecycle log file (default: lifecycle.log)",
    )
    args = parser.parse_args()
    analyze(Path(args.logfile))


if __name__ == "__main__":
    main()

