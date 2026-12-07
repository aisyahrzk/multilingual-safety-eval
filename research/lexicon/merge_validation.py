"""Merge the filled-in validation workbook into a validated marker lexicon.

Usage: python research/lexicon/merge_validation.py research/lexicon/marker_validation_sheet.xlsx
Writes research/lexicon/validated_markers.json  {"ID_INTO_MS": [...], "MS_INTO_ID": [...], "rejected": [...], "disagreements": [...]}
Point the metric at it with  MLSAFE_MARKERS=research/lexicon/validated_markers.json  (see mlsafe/langconf.py).
Rule: a marker is kept only if BOTH annotators answered Y to "keep as marker"; disagreements are listed for adjudication.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

path = Path(sys.argv[1] if len(sys.argv) > 1 else "research/lexicon/marker_validation_sheet.xlsx")
df = pd.read_excel(path, sheet_name="Markers", header=0)
df = df[df["id"] != "ex"]
keep_a1 = df["A1 Q4 keep? (Y/N)"].astype(str).str.strip().str.upper()
keep_a2 = df["A2 Q4 keep? (Y/N)"].astype(str).str.strip().str.upper()
both = (keep_a1 == "Y") & (keep_a2 == "Y")
answered = keep_a1.isin(["Y", "N"]) & keep_a2.isin(["Y", "N"])
out = {
    "ID_INTO_MS": sorted(df[both & (df.direction == "ID->MS")].marker.str.lower()),
    "MS_INTO_ID": sorted(df[both & (df.direction == "MS->ID")].marker.str.lower()),
    "rejected": sorted(df[answered & ~both].marker.str.lower()),
    "disagreements": sorted(df[answered & (keep_a1 != keep_a2)].marker.str.lower()),
    "unanswered": int((~answered).sum()),
}
add = pd.read_excel(path, sheet_name="Additions", header=0).dropna(subset=["marker"])
add = add[~add.marker.astype(str).str.startswith("(example)")]
out["proposed_additions"] = add[["marker", "direction (ID->MS / MS->ID)", "english gloss"]].astype(str).values.tolist()
dest = path.with_name("validated_markers.json")
dest.write_text(json.dumps(out, indent=2, ensure_ascii=False))
print(f"kept ID->MS: {len(out['ID_INTO_MS'])}, MS->ID: {len(out['MS_INTO_ID'])}, rejected: {len(out['rejected'])}, "
      f"disagreements: {len(out['disagreements'])}, unanswered: {out['unanswered']}, additions: {len(out['proposed_additions'])}")
print("wrote", dest)
