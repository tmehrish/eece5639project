from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

import numpy as np


# Mean and median and 90th percentile and max and count of the finite values
def describe(values: Iterable[float | None]) -> dict[str, float]:
    v = np.array([x for x in values if x is not None], dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan")}
    return {"n": len(v), "mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
            "max": float(v.max())}


# Formats a number for a table with a dash for missing values
def fmt(x: Any, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return f"{x:.{digits}f}"
    return str(x)


# Markdown table from headers and rows
def md_table(headers: list[str], rows: list[list[Any]], digits: int = 2) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(fmt(c, digits) for c in r) + " |" for r in rows]
    return "\n".join(out)


# Plain text table with columns padded to line up
def text_table(headers: list[str], rows: list[list[Any]], digits: int = 2) -> str:
    cells = [headers] + [[fmt(c, digits) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    lines = ["  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in cells]
    lines.insert(1, "  ".join("-" * x for x in w))
    return "\n".join(lines)


# Table row of describe stats for one named group
def stats_row(name: str, values: Iterable[float | None]) -> list[Any]:
    d = describe(values)
    return [name, d["n"], d["mean"], d["median"], d["p90"], d["max"]]


# Writes dict rows to a CSV file with the union of keys as columns in first seen order
def write_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    return path


# Fraction as a percent string
def pct(k: int, n: int) -> str:
    return "-" if n == 0 else f"{100.0 * k / n:.1f}%"


# Reads metrics rows back from a CSV file converting numbers and booleans and empty cells
def read_rows(path: Path) -> list[dict[str, Any]]:
    # Converts one CSV cell to None or a bool or a number or leaves it as text
    def conv(x: str) -> Any:
        if x == "":
            return None
        if x in ("True", "False"):
            return x == "True"
        for t in (int, float):
            try:
                return t(x)
            except ValueError:
                pass
        return x

    with open(path, newline="") as f:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(f)]
