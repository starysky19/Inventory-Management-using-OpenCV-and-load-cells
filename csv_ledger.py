"""
excel_ledger.py
===============
Reusable Excel inventory ledger for NEXUSTEKFUSION.

Responsibilities
----------------
- Create / append to an Excel transaction ledger (xlsx)
- Maintain a "Live Inventory" sheet (machines as columns)
- Replay the ledger to reconstruct totals on startup
- Log SMTP setting changes in a dedicated sheet

This module has ZERO Tkinter / app dependencies.
"""

import os
import shutil
import time
from typing import Callable, Optional
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

# ---------- Excel Schema ----------
LOG_HEADERS = [
    "Timestamp", "Machine", "Item", "Unit", "Action",
    "Qty Change", "Weight Change (g)", "Unit Weight (g)",
    "Total Qty After", "Total Weight (g) After"
]

class ExcelLedger:
    def __init__(self, excel_path: str, n_machines: int = 4,
                 log_fn: Optional[Callable[[str], None]] = None):
        self.excel_path = excel_path
        self.n_machines = n_machines
        self.log = log_fn or (lambda msg: print(msg))
        self._ensure_file()

    def _ensure_file(self) -> None:
        """Create the Excel workbook with required sheets if it doesn't exist."""
        if not os.path.exists(self.excel_path):
            try:
                wb = Workbook()

                # Sheet 1: Live Inventory
                ws_inv = wb.active
                ws_inv.title = "Live Inventory"
                self._format_inventory_sheet(ws_inv)

                # Sheet 2: Transaction Log
                ws_log = wb.create_sheet("Transaction Log")
                ws_log.append(LOG_HEADERS)
                self._style_header(ws_log)

                # Sheet 3: SMTP Settings
                ws_smtp = wb.create_sheet("SMTP Settings")
                ws_smtp.append(["Timestamp", "Setting", "Old Value", "New Value"])
                self._style_header(ws_smtp)

                wb.save(self.excel_path)
            except Exception as e:
                self.log(f"Excel create failed: {e}")

    def _style_header(self, sheet):
        """Apply bold text and background color to header row."""
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="4F81BD", end_color="4F81BD", fill_type="solid")
            cell.alignment = Alignment(horizontal="center")

    def _format_inventory_sheet(self, sheet):
        """Set up the custom layout (Machines in columns, Metrics in rows)."""
        sheet['A1'] = "Metric"
        for i in range(self.n_machines):
            sheet.cell(row=1, column=i+2, value=f"Machine {i+1}")

        metrics = ["Total Quantity", "Total Weight (g)", "Last Updated"]
        for row_idx, metric in enumerate(metrics, start=2):
            sheet.cell(row=row_idx, column=1, value=metric)

        self._style_header(sheet)

        # Auto-adjust column widths
        for col in sheet.columns:
            max_length = 0
            column = col[0].column_letter
            for cell in col:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except: pass
            sheet.column_dimensions[column].width = max_length + 2

    def append_transaction(self, machine_index: int, item: str, unit: str, action: str,
                           qty_change: int, weight_change: float,
                           unit_weight, total_qty_after: int,
                           total_weight_after: float) -> None:
        """Append one transaction row and update the Live Inventory sheet."""
        try:
            wb = load_workbook(self.excel_path)

            # 1. Update Transaction Log
            ws_log = wb["Transaction Log"]
            ws_log.append([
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

            # 2. Update Live Inventory
            ws_inv = wb["Live Inventory"]
            col_idx = machine_index + 2

            # Update Qty (Row 2)
            ws_inv.cell(row=2, column=col_idx).value = int(total_qty_after)
            # Update Weight (Row 3)
            ws_inv.cell(row=3, column=col_idx).value = round(float(total_weight_after), 3)
            # Update Timestamp (Row 4)
            ws_inv.cell(row=4, column=col_idx).value = time.strftime("%Y-%m-%d %H:%M:%S")

            wb.save(self.excel_path)
        except Exception as e:
            self.log(f"Excel write failed: {e}")

    def log_smtp_change(self, setting_name: str, old_val: str, new_val: str) -> None:
        """Log changes to SMTP settings in the dedicated sheet."""
        if old_val == new_val:
            return

        try:
            wb = load_workbook(self.excel_path)
            ws_smtp = wb["SMTP Settings"]
            ws_smtp.append([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                setting_name,
                str(old_val),
                str(new_val)
            ])
            wb.save(self.excel_path)
        except Exception as e:
            self.log(f"Excel SMTP log failed: {e}")

    def load_totals(self):
        """
        Replay the ledger and return (totals_qty, totals_weight).
        """
        totals_qty = [0] * self.n_machines
        totals_wt = [0.0] * self.n_machines

        if not os.path.exists(self.excel_path):
            return totals_qty, totals_wt

        try:
            wb = load_workbook(self.excel_path, read_only=True, data_only=True)
            ws_log = wb["Transaction Log"]

            # Skip header row
            for row in ws_log.iter_rows(min_row=2, values_only=True):
                try:
                    if not row or not row[1]: continue

                    m = int(row[1].split()[-1]) - 1
                    if 0 <= m < self.n_machines:
                        totals_qty[m] += int(float(row[5])) # Qty Change
                        totals_wt[m]  += float(row[6])      # Weight Change
                except (ValueError, IndexError, TypeError):
                    continue
            wb.close()
        except Exception as e:
            self.log(f"Excel load failed: {e}")
            return [0] * self.n_machines, [0.0] * self.n_machines

        totals_qty = [max(0, q) for q in totals_qty]
        totals_wt  = [max(0.0, w) for w in totals_wt]
        return totals_qty, totals_wt

    def copy_to(self, dest_path: str) -> bool:
        """Copy the ledger to dest_path. Returns True on success."""
        if not os.path.exists(self.excel_path):
            self.log("Download failed: source file does not exist.")
            return False
        try:
            shutil.copy2(self.excel_path, dest_path)
            return True
        except Exception as e:
            self.log(f"Download failed: {e}")
            return False

    def suggested_download_name(self, prefix: str = "nexustekfusion_inventory") -> str:
        return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.xlsx"