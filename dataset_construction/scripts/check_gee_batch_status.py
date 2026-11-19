#!/usr/bin/env python3
"""
Quick status checker for the active Google Earth Engine export batch.
"""
import ee
from collections import Counter
from datetime import datetime, timezone

def main():
    ee.Initialize(project='hedgementation-513511')
    tasks = ee.data.getTaskList()
    # Batch 2 started at 2026-11-03 11:16:40 UTC
    batch2_tasks = [t for t in tasks if int(t.get('creation_timestamp_ms', 0)) >= 1793704600000]

    states = Counter(t['state'] for t in batch2_tasks)
    total = len(batch2_tasks)
    completed = states.get('COMPLETED', 0)
    failed = states.get('FAILED', 0)
    ready = states.get('READY', 0)
    running = states.get('RUNNING', 0)
    cancelled = states.get('CANCELLED', 0)

    print(f"--- BATCH 2 STATUS ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}) ---")
    print(f"Total tasks: {total}")
    print(f"Completed:   {completed} ({completed/total*100:.1f}%)" if total else "No tasks")
    print(f"Running:     {running}")
    print(f"Ready:       {ready}")
    print(f"Failed:      {failed}")
    if cancelled:
        print(f"Cancelled:   {cancelled}")

    if completed > 0 and total > completed:
        first_created = min(int(t['creation_timestamp_ms']) for t in batch2_tasks)
        now_ms = datetime.now(timezone.utc).timestamp() * 1000
        elapsed_sec = (now_ms - first_created) / 1000.0
        sec_per_task = elapsed_sec / completed
        remaining_tasks = ready + running
        est_remaining_sec = remaining_tasks * sec_per_task
        finish_est = datetime.fromtimestamp((now_ms + est_remaining_sec*1000) / 1000, tz=timezone.utc)
        print(f"Throughput:  ~{sec_per_task:.1f}s / task")
        print(f"Estimated Completion: {finish_est.strftime('%Y-%m-%d %H:%M:%S UTC')}")

if __name__ == '__main__':
    main()
