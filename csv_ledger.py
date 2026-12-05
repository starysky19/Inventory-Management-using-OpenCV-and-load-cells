"""
csv_ledger.py
=============
Reusable CSV inventory ledger for NEXUSTEKFUSION.

Responsibilities
----------------
- Create / append to a CSV transaction ledger
- Replay the ledger to reconstruct per-machine totals on startup
- Copy the ledger to a user-chosen path (download)

This module has ZERO Tkinter / app dependencies.
Edit anything here to change CSV behaviour — main.py just calls these functions.
"""

import os
import csv
import shutil
import time
from typing import Callable, Optional


# ---------- CSV schema ----------
CSV_HEADERS = [
    "timestamp", "machine", "item", "unit", "action",
    "qty_change", "weight_change_g", "unit_weight_g",
    "total_qty_after", "total_weight_g_after",
]


class CsvLedger:
    """
    Manages one CSV file that records every stock transaction.

    Usage
    -----
        ledger = CsvLedger("/path/to/inventory.csv", n_machines=4)
        ledger.ensure_file()
        ledger.append(machine_index=0, item="Bolt", unit="piece", action="ADD",
                      qty_change=50, weight_change=250.0, unit_weight=5.0,
                      total_qty_after=50, total_weight_after=250.0)
        totals_qty, totals_wt = ledger.load_totals()
    """

    def __init__(self, csv_path: str, n_machines: int = 4,
                 log_fn: Optional[Callable[[str], None]] = None):
        self.csv_path = csv_path
        self.n_machines = n_machines
        self.log = log_fn or (lambda msg: print(msg))

    # ------------------------------------------------------------------
    # File lifecycle
    # ------------------------------------------------------------------
    def ensure_file(self) -> None:
        """Create the CSV with header row if it doesn't already exist."""
        if not os.path.exists(self.csv_path):
            try:
                with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(CSV_HEADERS)
            except Exception as e:
                self.log(f"CSV create failed: {e}")

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------
    def append(self, machine_index: int, item: str, unit: str, action: str,
               qty_change: int, weight_change: float,
               unit_weight, total_qty_after: int,
               total_weight_after: float) -> None:
        """
        Append one transaction row.

        machine_index: 0-based (0..3 for 4 machines)
        action: "ADD" | "USE" | "RESET" | "RESET_ALL"
        qty_change / weight_change can be negative (for USE / RESET).
        """
        self.ensure_file()
        try:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    f"Machine {machine_index + 1}",
                    item,
                    unit,
                    action,
                    int(qty_change),
                    round(float(weight_change), 3),
                    str(unit_weight) if unit_weight not in (None, "") else "0",
                    int(total_qty_after),
                    round(float(total_weight_after), 3),
                ])
        except Exception as e:
            self.log(f"CSV write failed: {e}")

    # ------------------------------------------------------------------
    # Reading / replay
    # ------------------------------------------------------------------
    def load_totals(self):
        """
        Replay the ledger and return (totals_qty, totals_weight).

        totals_qty:    list[int]   length n_machines
        totals_weight: list[float] length n_machines

        Each row's qty_change / weight_change_g is summed per machine.
        Malformed rows are silently skipped.
        """
        self.ensure_file()
        totals_qty = [0] * self.n_machines
        totals_wt = [0.0] * self.n_machines

        if not os.path.exists(self.csv_path):
            return totals_qty, totals_wt

        try:
            with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        m = int(row["machine"].split()[-1]) - 1
                        if 0 <= m < self.n_machines:
                            totals_qty[m] += int(float(row["qty_change"]))
                            totals_wt[m]  += float(row["weight_change_g"])
                    except (KeyError, ValueError, IndexError):
                        continue
        except Exception as e:
            self.log(f"CSV load failed: {e}")
            return [0] * self.n_machines, [0.0] * self.n_machines

        # clamp negatives (shouldn't happen, but be safe)
        totals_qty = [max(0, q) for q in totals_qty]
        totals_wt  = [max(0.0, w) for w in totals_wt]
        return totals_qty, totals_wt

    # ------------------------------------------------------------------
    # Download / copy
    # ------------------------------------------------------------------
    def copy_to(self, dest_path: str) -> bool:
        """Copy the ledger to dest_path. Returns True on success."""
        self.ensure_file()
        if not os.path.exists(self.csv_path):
            self.log("CSV download failed: source file does not exist.")
            return False
        try:
            shutil.copy2(self.csv_path, dest_path)
            return True
        except Exception as e:
            self.log(f"CSV copy failed: {e}")
            return False

    # ------------------------------------------------------------------
    # Optional convenience
    # ------------------------------------------------------------------
    def suggested_download_name(self, prefix: str = "nexustekfusion_inventory") -> str:
        return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.csv"