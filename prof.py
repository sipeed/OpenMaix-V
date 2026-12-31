#!/usr/bin/env python3
"""MaixStation (Maix-V) standalone profiler & SVG visualizer (stdlib only).

Supports evidence-separated profiling workflows without conflating origins or units:
1. `trace`: simulator step traces (`time_unit: "model_cycle"`) or Chrome/npu_perf
   complete-event traces (`ph: "X"`). Computes span, union coverage, per-lane
   utilization, exclusive DDR swap time, idle gaps, optional slot hazards, and
   renders a standalone SVG Gantt chart.
2. `board`: aggregates sanitized `data/timing/*.json` board per-call logs using
   the same `lab.py` median and ceil(0.95n) P95 definitions, computes multi-core
   speedups across NPU1/NPU2/NPU4, and optionally renders an SVG comparison chart.
3. `inspect`: inspects one per-call timing JSON (warmup vs. timed calls, failure
   indices, quantiles) and optionally renders a per-call SVG latency plot.
4. `diff`: compares two same-origin, same-unit traces or board timing logs.
5. `profile`: parses `/proc/ax_proc/npu/top_detail` captures (file, stdin `-`, or
   live procfs on-board), flags non-COMPLETED/negative-duration anomalies, and
   aggregates per-model and per-queue running/prepare/waiting statistics.
6. `isa`: decodes OpenMaix `.om` (`OpenMaix.line.1`), `.ctrl`, dispatcher assembly,
   64-bit hex word lists, or `.bin` streams into opcode/EU/category summaries.
7. `correlate`: correlates a `top_detail` capture with a program's ISA mix and
   optional `--bytes` transfer size (derived effective GB/s).
8. `svg`: renders a standalone SVG breakdown chart directly from `top_detail`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from html import escape
from pathlib import Path
from typing import Any

MAX_TRACE_BYTES = 8 * 1024 * 1024
MAX_EVENTS = 100_000
DEFAULT_TOP_DETAIL_PATH = Path("/proc/ax_proc/npu/top_detail")
VALID_ORIGINS = {"sim", "mvf1_sim", "control_sim", "synthetic", "compiler_estimate", "board_sample"}
VALID_PROCFS_ORIGINS = {"board_procfs", "example_procfs", "synthetic"}
BAD_TOP_STATUS_RE = re.compile(r"(CANCEL|ERROR|TIMEOUT|FAIL)", re.I)
HEX64_RE = re.compile(r"^(?:0x)?([0-9a-fA-F]{16})$")
SWAP_CNAMES = {"DDR_SWAP_OUT", "DDR_SWAP_IN", "SWAP_OUT", "SWAP_IN", "DDR_SWAP"}

ISA_CATEGORY_MAP = {
    "LDI": "config_issue",
    "MV": "config_issue",
    "LDM": "memory_reg",
    "STM": "memory_reg",
    "ADD": "alu_ctrl",
    "JUMP": "alu_ctrl",
    "BRANCH_Z": "alu_ctrl",
    "WAIT": "sync_wait",
    "WAIT_AUTH": "sync_wait",
    "BARRIER": "sync_wait",
    "SYNC": "sync_wait",
    "SEMAPHORE": "sync_wait",
    "SLEEP": "sync_wait",
    "INTERRUPT": "sync_wait",
    "NOP": "nop_exit",
    "EXIT": "nop_exit",
}

CATEGORY_COLORS = {
    "CONV": "#116856",
    "COMPUTE": "#116856",
    "TENG": "#193d59",
    "SDMA": "#3c7a9e",
    "DMA": "#3c7a9e",
    "LOAD": "#3c7a9e",
    "STORE": "#2b5c7a",
    "DAU": "#5a6b8c",
    "SYNC": "#c27c2c",
    "WAIT": "#c27c2c",
    "STALL": "#d48a2c",
    "MEMORY": "#3c7a9e",
    "CONTROL": "#193d59",
    "SWAP": "#c25934",
    "OTHER": "#6c7f91",
}


class ProfError(ValueError):
    """Raised on input or schema validation errors (exits with code 2)."""


def _num(val: Any, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ProfError(f"field '{field}' must be a finite number")
    out = float(val)
    if not math.isfinite(out):
        raise ProfError(f"field '{field}' must be finite")
    return out


def _union_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            if end > prev_e:
                merged[-1] = (prev_s, end)
        else:
            merged.append((start, end))
    return merged


def _interval_length(intervals: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in intervals)


def _overlap_length(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            total += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _classify_color(unit: str, cname: str) -> str:
    upper_c = cname.upper()
    upper_u = unit.upper()
    if "SWAP" in upper_c or "DDR_SWAP" in upper_c:
        return CATEGORY_COLORS["SWAP"]
    for key in ("STALL", "CONV", "TENG", "SDMA", "DAU", "SYNC", "WAIT", "MEMORY", "CONTROL", "COMPUTE", "DMA", "LOAD", "STORE"):
        if key in upper_u or key in upper_c:
            return CATEGORY_COLORS[key]
    return CATEGORY_COLORS["OTHER"]


def _is_swap(cname: str) -> bool:
    u = cname.upper()
    return u in SWAP_CNAMES or "SWAP" in u


def _is_stall(unit: str, cname: str) -> bool:
    return "STALL" in unit.upper() or "STALL" in cname.upper()


def load_trace(path: Path, origin_override: str | None = None) -> tuple[str, str, list[dict[str, Any]], int]:
    if not path.is_file():
        raise ProfError(f"trace file not found: {path}")
    size = path.stat().st_size
    if size > MAX_TRACE_BYTES:
        raise ProfError(f"trace file exceeds {MAX_TRACE_BYTES} bytes: {size}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProfError(f"invalid JSON in {path}: {exc}") from exc

    origin = origin_override
    time_unit = "ticks"
    raw_events: Any = None

    if isinstance(raw, list):
        raw_events = raw
        origin = origin or "synthetic"
    elif isinstance(raw, dict):
        if "events" in raw:
            raw_events = raw["events"]
            origin = origin or str(raw.get("origin", "sim"))
            time_unit = str(raw.get("time_unit", "model_cycle"))
        elif "traceEvents" in raw:
            raw_events = raw["traceEvents"]
            origin = origin or str(raw.get("origin", "synthetic"))
            time_unit = str(raw.get("time_unit", raw.get("displayTimeUnit", "ticks")))
        else:
            raise ProfError("trace object must contain 'events' or 'traceEvents'")
    else:
        raise ProfError("trace root must be a JSON array or object")

    if origin not in VALID_ORIGINS:
        raise ProfError(f"origin must be one of {sorted(VALID_ORIGINS)}, got {origin!r}")
    if not isinstance(raw_events, list):
        raise ProfError("trace events field must be a list")
    if len(raw_events) > MAX_EVENTS:
        raise ProfError(f"trace exceeds {MAX_EVENTS} events")

    parsed: list[dict[str, Any]] = []
    ignored = 0
    for idx, ev in enumerate(raw_events):
        if not isinstance(ev, dict):
            raise ProfError(f"event[{idx}] must be an object")
        if "ph" in ev and ev["ph"] != "X":
            ignored += 1
            continue
        if "ts" not in ev or "dur" not in ev:
            raise ProfError(f"event[{idx}] missing required 'ts' or 'dur'")
        ts = _num(ev["ts"], f"event[{idx}].ts")
        dur = _num(ev["dur"], f"event[{idx}].dur")
        if dur <= 0:
            raise ProfError(f"event[{idx}].dur must be positive, got {dur}")
        args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
        cname = str(ev.get("cname") or args.get("cname") or "UNCLASSIFIED")
        unit = str(ev.get("unit") or ev.get("tid") or cname)
        core = ev.get("core")
        if core is None and "pid" in ev:
            core = ev["pid"]
        lane = f"core{core}:{unit}" if core is not None and str(core) != "" else unit
        name = str(ev.get("name") or cname)
        slot = ev.get("slot")
        rw = ev.get("rw")
        pc = ev.get("pc")
        parsed.append(
            {
                "index": idx,
                "name": name,
                "unit": unit,
                "core": core,
                "lane": lane,
                "cname": cname,
                "ts": ts,
                "dur": dur,
                "end": ts + dur,
                "slot": None if slot is None else str(slot),
                "rw": None if rw is None else str(rw).lower(),
                "pc": pc,
            }
        )
    return origin, time_unit, parsed, ignored


def analyze_trace(origin: str, time_unit: str, events: list[dict[str, Any]], ignored: int) -> dict[str, Any]:
    if not events:
        raise ProfError("trace contains zero complete events")

    all_iv = [(e["ts"], e["end"]) for e in events]
    merged_all = _union_intervals(all_iv)
    min_ts = merged_all[0][0]
    max_end = merged_all[-1][1]
    span = max_end - min_ts
    active_union = _interval_length(merged_all)
    idle_gaps: list[dict[str, float]] = []
    for (s1, e1), (s2, e2) in zip(merged_all, merged_all[1:]):
        if s2 > e1:
            idle_gaps.append({"start": round(e1, 6), "end": round(s2, 6), "dur": round(s2 - e1, 6)})
    idle_total = sum(g["dur"] for g in idle_gaps)

    swap_iv = _union_intervals([(e["ts"], e["end"]) for e in events if _is_swap(e["cname"])])
    non_swap_iv = _union_intervals([(e["ts"], e["end"]) for e in events if not _is_swap(e["cname"])])
    swap_union = _interval_length(swap_iv)
    swap_overlapped = _overlap_length(swap_iv, non_swap_iv)
    swap_exclusive = swap_union - swap_overlapped

    stall_iv = _union_intervals([(e["ts"], e["end"]) for e in events if _is_stall(e["unit"], e["cname"])])
    work_iv = _union_intervals([(e["ts"], e["end"]) for e in events if not _is_stall(e["unit"], e["cname"])])
    stall_union = _interval_length(stall_iv)
    work_union = _interval_length(work_iv)
    stall_only = stall_union - _overlap_length(stall_iv, work_iv)

    lanes: dict[str, list[dict[str, Any]]] = {}
    for e in events:
        lanes.setdefault(e["lane"], []).append(e)
    per_lane = []
    for lane in sorted(lanes):
        le = lanes[lane]
        lu = _union_intervals([(x["ts"], x["end"]) for x in le])
        u_dur = _interval_length(lu)
        s_dur = sum(x["dur"] for x in le)
        per_lane.append(
            {
                "lane": lane,
                "count": len(le),
                "sum_dur": round(s_dur, 6),
                "union_dur": round(u_dur, 6),
                "utilization_pct": round((100.0 * u_dur / span) if span > 0 else 0.0, 2),
            }
        )

    # Detect read/write or write/write slot hazards when slot + rw annotations are present
    hazards: list[dict[str, Any]] = []
    by_slot: dict[str, list[dict[str, Any]]] = {}
    for e in events:
        if e["slot"] is not None and e["rw"] in {"read", "write"}:
            by_slot.setdefault(e["slot"], []).append(e)
    for slot, se in sorted(by_slot.items()):
        se_sorted = sorted(se, key=lambda x: (x["ts"], x["end"]))
        for i in range(len(se_sorted)):
            for j in range(i + 1, len(se_sorted)):
                a, b = se_sorted[i], se_sorted[j]
                if b["ts"] >= a["end"]:
                    break
                if a["rw"] == "write" or b["rw"] == "write":
                    ov_s = max(a["ts"], b["ts"])
                    ov_e = min(a["end"], b["end"])
                    if ov_e > ov_s:
                        hazards.append(
                            {
                                "slot": slot,
                                "interval": [round(ov_s, 6), round(ov_e, 6)],
                                "tasks": [a["name"], b["name"]],
                                "ops": [a["rw"], b["rw"]],
                            }
                        )

    top_gaps = sorted(idle_gaps, key=lambda g: -g["dur"])[:5]
    return {
        "origin": origin,
        "time_unit": time_unit,
        "event_count": len(events),
        "ignored_count": ignored,
        "start": round(min_ts, 6),
        "end": round(max_end, 6),
        "span": round(span, 6),
        "sum_dur": round(sum(e["dur"] for e in events), 6),
        "active_union": round(active_union, 6),
        "event_coverage_pct": round((100.0 * active_union / span) if span > 0 else 0.0, 2),
        "work_union": round(work_union, 6),
        "work_coverage_pct": round((100.0 * work_union / span) if span > 0 else 0.0, 2),
        "stall_union": round(stall_union, 6),
        "stall_only_union": round(stall_only, 6),
        "stall_pct": round((100.0 * stall_union / span) if span > 0 else 0.0, 2),
        "idle_total": round(idle_total, 6),
        "utilization_pct": round((100.0 * work_union / span) if span > 0 else 0.0, 2),
        "swap_summary": {
            "ddr_swap_union": round(swap_union, 6),
            "ddr_swap_overlapped": round(swap_overlapped, 6),
            "ddr_swap_exclusive": round(swap_exclusive, 6),
        },
        "per_lane": per_lane,
        "top_gaps": top_gaps,
        "hazards": hazards,
    }


def render_gantt_svg(
    summary: dict[str, Any],
    events: list[dict[str, Any]],
    lang: str = "zh",
    title: str | None = None,
) -> str:
    lanes = [row["lane"] for row in summary["per_lane"]]
    width = 920
    left_margin = 165
    right_margin = 35
    plot_w = width - left_margin - right_margin
    top_y = 66
    row_h = 34
    bar_h = 20
    height = top_y + len(lanes) * row_h + 78

    start = summary["start"]
    span = summary["span"] if summary["span"] > 0 else 1.0
    unit = summary["time_unit"]
    origin = summary["origin"]

    if title is None:
        if lang == "en":
            title = f"Execution Timeline Gantt ({origin} · unit: {unit})"
        else:
            title = f"任务执行时间线甘特图（来源：{origin} · 单位：{unit}）"

    font = (
        '"DejaVu Sans","Liberation Sans",Arial,sans-serif'
        if lang == "en"
        else '"Noto Sans CJK SC","Microsoft Yahei",sans-serif'
    )

    desc_text = f"Gantt timeline for {origin} trace in {unit}; span={summary['span']}, active={summary['active_union']}."
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc_text)}</desc>',
        "<style>",
        f'text{{font:12px {font};fill:#142e43}}',
        ".h{font-weight:700;font-size:15px;text-anchor:middle}",
        ".s{font-size:11px;fill:#425c72}.l{font-weight:600;text-anchor:end}",
        ".btxt{font-size:10.5px;fill:#ffffff;text-anchor:middle;font-weight:600}",
        ".grid{stroke:#d8e4ed;stroke-width:1}.axis{stroke:#8fa8bc;stroke-width:1.5}",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="14" fill="#f5f8fa"/>',
        f'<text x="{width / 2:.0f}" y="28" class="h">{escape(title)}</text>',
    ]

    # Plot card
    card_h = len(lanes) * row_h + 20
    parts.append(f'<rect x="20" y="44" width="{width - 40}" height="{card_h}" rx="10" fill="#ffffff" stroke="#bccfda" stroke-width="1.5"/>')

    # Vertical grid lines (5 ticks)
    ticks = 5
    for t_i in range(ticks + 1):
        frac = t_i / ticks
        gx = left_margin + frac * plot_w
        val = start + frac * span
        parts.append(f'<line class="grid" x1="{gx:.1f}" y1="{top_y - 10}" x2="{gx:.1f}" y2="{top_y + len(lanes) * row_h}"/>')
        parts.append(f'<text x="{gx:.1f}" y="{top_y - 14}" class="s" text-anchor="middle">{val:.1f}</text>')

    lane_index = {lane: idx for idx, lane in enumerate(lanes)}
    for idx, lane in enumerate(lanes):
        cy = top_y + idx * row_h + row_h / 2
        if idx % 2 == 1:
            parts.append(f'<rect x="24" y="{top_y + idx * row_h}" width="{width - 48}" height="{row_h}" fill="#f8fbfd"/>')
        short_lane = lane if len(lane) <= 20 else lane[:18] + ".."
        parts.append(f'<text x="{left_margin - 10}" y="{cy + 4:.1f}" class="l">{escape(short_lane)}</text>')

    for ev in events:
        idx = lane_index[ev["lane"]]
        x = left_margin + ((ev["ts"] - start) / span) * plot_w
        w = max(2.0, (ev["dur"] / span) * plot_w)
        y = top_y + idx * row_h + (row_h - bar_h) / 2
        fill = _classify_color(ev["unit"], ev["cname"])
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{bar_h}" rx="4" fill="{fill}" opacity="0.92"/>')
        if w >= 42:
            label = ev["name"] if len(ev["name"]) <= int(w // 7) else ev["name"][: max(2, int(w // 7) - 1)] + "."
            parts.append(f'<text x="{x + w / 2:.1f}" y="{y + 14:.1f}" class="btxt">{escape(label)}</text>')

    # Footer summary
    fy = top_y + len(lanes) * row_h + 38
    swap = summary["swap_summary"]
    if lang == "en":
        f1 = (
            f"Origin: {origin} (unit: {unit}) | Span: {summary['span']} | Work: {summary['work_union']} "
            f"({summary['work_coverage_pct']}%) | Stall: {summary['stall_union']} | DDR swap excl.: {swap['ddr_swap_exclusive']} | Hazards: {len(summary['hazards'])}"
        )
        f2 = "Origin and time_unit are preserved verbatim; stall events are tracked separately from active work."
    else:
        f1 = (
            f"来源：{origin}（单位：{unit}）| 总跨度：{summary['span']} | 非停滞覆盖：{summary['work_union']} "
            f"（{summary['work_coverage_pct']}%）| 停滞：{summary['stall_union']} | 独占 DDR 换入换出：{swap['ddr_swap_exclusive']} | 冲突：{len(summary['hazards'])}"
        )
        f2 = "严格保留原始来源与时间单位，停滞（stall）与非停滞工作分开统计；model_cycle 绝不冒充实板毫秒。"
    parts.append(f'<text x="{width / 2:.0f}" y="{fy}" class="s" text-anchor="middle">{escape(f1)}</text>')
    parts.append(f'<text x="{width / 2:.0f}" y="{fy + 18}" class="s" text-anchor="middle">{escape(f2)}</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


def _compute_timing_stats(doc: dict[str, Any], path: Path) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise ProfError(f"{path}: root must be JSON object")
    origin = doc.get("origin")
    region = doc.get("region")
    warmup = doc.get("warmup")
    samples = doc.get("samples_ms")
    if not isinstance(origin, str) or not origin:
        raise ProfError(f"{path}: missing origin")
    if not isinstance(region, str) or not region:
        raise ProfError(f"{path}: missing region")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ProfError(f"{path}: warmup must be non-negative int")
    if not isinstance(samples, list) or len(samples) <= warmup:
        raise ProfError(f"{path}: samples_ms must have more entries than warmup")

    warm_slice = samples[:warmup]
    timed_slice = samples[warmup:]
    warm_errors = sum(1 for x in warm_slice if x is None)
    good: list[float] = []
    errors = 0
    for idx, val in enumerate(timed_slice):
        if val is None:
            errors += 1
        else:
            v = _num(val, f"{path}.samples_ms[{warmup + idx}]")
            if v <= 0:
                raise ProfError(f"{path}: latency must be positive")
            good.append(v)

    good_sorted = sorted(good)
    n = len(good_sorted)
    if n == 0:
        med = p95 = mn = mx = None
    else:
        mid = n // 2
        med = good_sorted[mid] if n % 2 == 1 else (good_sorted[mid - 1] + good_sorted[mid]) / 2.0
        p95 = good_sorted[math.ceil(0.95 * n) - 1]
        mn = good_sorted[0]
        mx = good_sorted[-1]

    return {
        "file": path.name,
        "stem": path.stem,
        "origin": origin,
        "region": region,
        "board": doc.get("board"),
        "mode": doc.get("mode"),
        "shape": doc.get("shape"),
        "dtype": doc.get("dtype"),
        "warmup": warmup,
        "warmup_errors": warm_errors,
        "attempts": len(timed_slice),
        "success": n,
        "errors": errors,
        "small_sample": n < 20,
        "min_ms": None if mn is None else round(mn, 6),
        "median_ms": None if med is None else round(med, 6),
        "p95_ms": None if p95 is None else round(p95, 6),
        "max_ms": None if mx is None else round(mx, 6),
    }


def analyze_board_timings(paths: list[Path]) -> dict[str, Any]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.glob("*.json")))
        elif p.is_file():
            files.append(p)
        else:
            raise ProfError(f"path not found: {p}")
    if not files:
        raise ProfError("no timing JSON files found")

    records = []
    for fp in files:
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ProfError(f"invalid JSON in {fp}: {exc}") from exc
        records.append(_compute_timing_stats(doc, fp))

    groups: dict[str, dict[str, dict[str, Any]]] = {}
    pat = re.compile(r"^(.+)_(npu[124])$", re.I)
    for rec in records:
        m = pat.match(rec["stem"])
        if m:
            groups.setdefault(m.group(1), {})[m.group(2).upper()] = rec

    scaling = []
    for name in sorted(groups):
        g = groups[name]
        base = g.get("NPU1", {}).get("median_ms")
        entry: dict[str, Any] = {"workload": name}
        for mode in ("NPU1", "NPU2", "NPU4"):
            if mode in g:
                entry[f"{mode.lower()}_median_ms"] = g[mode]["median_ms"]
                entry[f"{mode.lower()}_p95_ms"] = g[mode]["p95_ms"]
        if base and base > 0:
            if "NPU2" in g and g["NPU2"]["median_ms"]:
                entry["npu2_speedup"] = round(base / g["NPU2"]["median_ms"], 2)
            if "NPU4" in g and g["NPU4"]["median_ms"]:
                entry["npu4_speedup"] = round(base / g["NPU4"]["median_ms"], 2)
        scaling.append(entry)

    return {"file_count": len(records), "records": records, "scaling": scaling}


def render_board_svg(summary: dict[str, Any], lang: str = "zh", title: str | None = None) -> str:
    rows = [r for r in summary["scaling"] if r.get("npu1_median_ms") and r.get("npu4_median_ms")]
    if not rows:
        raise ProfError("no NPU1+NPU4 paired workloads available for scaling SVG")
    rows.sort(key=lambda r: -float(r["npu1_median_ms"]))
    max_ms = max(float(r.get(k) or 0.0) for r in rows for k in ("npu1_median_ms", "npu2_median_ms", "npu4_median_ms"))
    max_ms = max(max_ms, 0.001)

    width = 880
    row_h = 52
    top_y = 74
    height = top_y + len(rows) * row_h + 62
    font = (
        '"DejaVu Sans","Liberation Sans",Arial,sans-serif'
        if lang == "en"
        else '"Noto Sans CJK SC","Microsoft Yahei",sans-serif'
    )
    if title is None:
        title = (
            "Maix-V Board Multi-Core Scaling (recomputed from timing JSONs)"
            if lang == "en"
            else "Maix-V 实板多核延迟与加速比（由脱敏计时 JSON 自动生成）"
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(f"Board median sync_call scaling across {len(rows)} workloads.")}</desc>',
        "<style>",
        f'text{{font:12.5px {font};fill:#142e43}}',
        ".h{font-weight:700;font-size:15px;text-anchor:middle}.t{font-weight:700;font-size:13px}",
        ".r{text-anchor:end;font-weight:700}.s{font-size:11px;fill:#425c72;text-anchor:middle}",
        ".bg{fill:#e6eef4}.b1{fill:#7b9cb8}.b2{fill:#193d59}.b4{fill:#116856}",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="14" fill="#f5f8fa"/>',
        f'<text x="{width / 2:.0f}" y="28" class="h">{escape(title)}</text>',
        '<rect class="b1" x="260" y="40" width="14" height="10" rx="2"/><text x="280" y="49" style="font-size:11px;fill:#425c72">NPU1</text>',
        '<rect class="b2" x="385" y="40" width="14" height="10" rx="2"/><text x="405" y="49" style="font-size:11px;fill:#425c72">NPU2</text>',
        '<rect class="b4" x="510" y="40" width="14" height="10" rx="2"/><text x="530" y="49" style="font-size:11px;fill:#425c72">NPU4</text>',
        f'<rect x="28" y="60" width="{width - 56}" height="{len(rows) * row_h + 16}" rx="10" fill="#ffffff" stroke="#bccfda" stroke-width="1.5"/>',
    ]

    track_x = 46
    track_w = 786.0
    for idx, r in enumerate(rows):
        y0 = top_y + idx * row_h
        m1 = float(r["npu1_median_ms"])
        m2 = float(r.get("npu2_median_ms") or 0.0)
        m4 = float(r["npu4_median_ms"])
        sp = r.get("npu4_speedup", 1.0)
        label = f"NPU4 {sp:.2f}× ({m1:.3f} / {m2:.3f} / {m4:.3f} ms)" if lang == "en" else f"四核 {sp:.2f}×（{m1:.3f} / {m2:.3f} / {m4:.3f} ms）"
        color = "#0f5c4c" if sp >= 1.5 else "#142e43"
        parts.append(f'<text x="{track_x}" y="{y0 + 12}" class="t">{escape(r["workload"])}</text>')
        parts.append(f'<text x="832" y="{y0 + 12}" class="r" style="fill:{color}">{escape(label)}</text>')
        parts.append(f'<rect class="bg" x="{track_x}" y="{y0 + 19}" width="{track_w:.0f}" height="18" rx="4"/>')
        parts.append(f'<rect class="b1" x="{track_x}" y="{y0 + 19}" width="{max(4.0, track_w * m1 / max_ms):.1f}" height="5" rx="2"/>')
        if m2 > 0:
            parts.append(f'<rect class="b2" x="{track_x}" y="{y0 + 25}" width="{max(4.0, track_w * m2 / max_ms):.1f}" height="5" rx="2"/>')
        parts.append(f'<rect class="b4" x="{track_x}" y="{y0 + 31}" width="{max(4.0, track_w * m4 / max_ms):.1f}" height="5" rx="2"/>')

    fy = top_y + len(rows) * row_h + 38
    foot = (
        "All numbers recomputed directly from sanitized board timing JSONs (median & lab.py ceil(0.95n) P95)."
        if lang == "en"
        else "全部数据由脱敏板测计时 JSON 现场复算（中位数与 lab.py 第 ⌈0.95n⌉ 项 P95 口径）。"
    )
    parts.append(f'<text x="{width / 2:.0f}" y="{fy}" class="s">{escape(foot)}</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


def render_inspect_svg(doc: dict[str, Any], stats: dict[str, Any], lang: str = "zh") -> str:
    samples = doc["samples_ms"]
    warmup = stats["warmup"]
    valid = [float(x) for x in samples if x is not None]
    if not valid:
        raise ProfError("no positive latency samples to plot")
    max_y = max(valid) * 1.1
    width, height = 880, 280
    left, right, top, bottom = 64, 30, 48, 54
    plot_w = width - left - right
    plot_h = height - top - bottom
    n = len(samples)

    title = (
        f"Per-Call Latency Series: {stats['stem']} ({stats['origin']} · {stats['region']})"
        if lang == "en"
        else f"逐次调用耗时序列：{stats['stem']}（{stats['origin']} · {stats['region']}）"
    )
    font = (
        '"DejaVu Sans","Liberation Sans",Arial,sans-serif'
        if lang == "en"
        else '"Noto Sans CJK SC","Microsoft Yahei",sans-serif'
    )
    desc_text = f"Per-call latency samples for {stats['stem']}; median={stats['median_ms']} ms, P95={stats['p95_ms']} ms."
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc_text)}</desc>',
        "<style>",
        f'text{{font:12px {font};fill:#142e43}}',
        ".h{font-weight:700;font-size:14.5px;text-anchor:middle}.s{font-size:11px;fill:#425c72}",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="14" fill="#f5f8fa"/>',
        f'<text x="{width / 2:.0f}" y="28" class="h">{escape(title)}</text>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#ffffff" stroke="#bccfda" stroke-width="1.5"/>',
    ]

    bar_w = max(1.5, plot_w / max(1, n))
    for i, val in enumerate(samples):
        x = left + i * (plot_w / max(1, n))
        if val is None:
            parts.append(f'<rect x="{x:.1f}" y="{top}" width="{max(2.0, bar_w):.1f}" height="{plot_h}" fill="#c25934" opacity="0.35"/>')
            continue
        h = (float(val) / max_y) * plot_h
        color = "#c27c2c" if i < warmup else "#116856"
        parts.append(f'<rect x="{x:.1f}" y="{top + plot_h - h:.1f}" width="{max(1.2, bar_w - 0.5):.1f}" height="{h:.1f}" fill="{color}" opacity="0.85"/>')

    if stats["median_ms"] is not None:
        my = top + plot_h - (stats["median_ms"] / max_y) * plot_h
        parts.append(f'<line x1="{left}" y1="{my:.1f}" x2="{left + plot_w}" y2="{my:.1f}" stroke="#193d59" stroke-width="1.5" stroke-dasharray="5 3"/>')
    if stats["p95_ms"] is not None:
        py = top + plot_h - (stats["p95_ms"] / max_y) * plot_h
        parts.append(f'<line x1="{left}" y1="{py:.1f}" x2="{left + plot_w}" y2="{py:.1f}" stroke="#c25934" stroke-width="1.5" stroke-dasharray="3 3"/>')

    foot = (
        f"Warmup: {warmup} (orange) | Timed: {stats['success']}/{stats['attempts']} (teal) | Median: {stats['median_ms']} ms | P95: {stats['p95_ms']} ms"
        if lang == "en"
        else f"预热：{warmup} 次（橙）| 正式：{stats['success']}/{stats['attempts']} 次（青）| 中位：{stats['median_ms']} ms | P95：{stats['p95_ms']} ms"
    )
    parts.append(f'<text x="{width / 2:.0f}" y="{height - 16}" class="s" text-anchor="middle">{escape(foot)}</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


def parse_events_dict(raw: dict[str, Any], origin_override: str | None = None) -> tuple[str, str, list[dict[str, Any]], int]:
    """Parse an in-memory simulator result dict (e.g. tools.flowsim.run(...)) directly."""
    if not isinstance(raw, dict) or "events" not in raw:
        raise ProfError("sim result must be a dict containing 'events'")
    origin = origin_override or str(raw.get("origin", "sim"))
    if origin not in VALID_ORIGINS:
        raise ProfError(f"origin must be one of {sorted(VALID_ORIGINS)}, got {origin!r}")
    time_unit = str(raw.get("time_unit", "model_cycle"))
    raw_events = raw["events"]
    if not isinstance(raw_events, list):
        raise ProfError("events must be a list")
    parsed: list[dict[str, Any]] = []
    ignored = 0
    for idx, ev in enumerate(raw_events):
        if not isinstance(ev, dict):
            raise ProfError(f"event[{idx}] must be an object")
        if "ph" in ev and ev["ph"] != "X":
            ignored += 1
            continue
        if "ts" not in ev or "dur" not in ev:
            raise ProfError(f"event[{idx}] missing required 'ts' or 'dur'")
        ts = _num(ev["ts"], f"event[{idx}].ts")
        dur = _num(ev["dur"], f"event[{idx}].dur")
        if dur <= 0:
            raise ProfError(f"event[{idx}].dur must be positive, got {dur}")
        args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
        cname = str(ev.get("cname") or args.get("cname") or "UNCLASSIFIED")
        unit = str(ev.get("unit") or ev.get("tid") or cname)
        core = ev.get("core")
        if core is None and "pid" in ev:
            core = ev["pid"]
        lane = f"core{core}:{unit}" if core is not None and str(core) != "" else unit
        parsed.append(
            {
                "index": idx,
                "name": str(ev.get("name") or cname),
                "unit": unit,
                "core": core,
                "lane": lane,
                "cname": cname,
                "ts": ts,
                "dur": dur,
                "end": ts + dur,
                "slot": None if ev.get("slot") is None else str(ev.get("slot")),
                "rw": None if ev.get("rw") is None else str(ev.get("rw")).lower(),
                "pc": ev.get("pc"),
            }
        )
    return origin, time_unit, parsed, ignored


def analyze_sim_result(sim_result: dict[str, Any], svg_path: Path | None = None, lang: str = "zh") -> dict[str, Any]:
    """Analyze a tools.flowsim.run(...) result dict and optionally write an SVG Gantt."""
    origin, unit, events, ignored = parse_events_dict(sim_result)
    summary = analyze_trace(origin, unit, events, ignored)
    if "cycles" in sim_result:
        summary["sim_cycles"] = sim_result["cycles"]
    if svg_path is not None:
        svg = render_gantt_svg(summary, events, lang=lang)
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.write_text(svg, encoding="utf-8")
        summary["svg_written"] = str(svg_path)
    return summary


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise ProfError(f"file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProfError(f"failed to read JSON from {path}: {exc}") from exc


def diff_board_timings(before_path: Path, after_path: Path) -> dict[str, Any]:
    b_doc = _read_json(before_path)
    a_doc = _read_json(after_path)
    b = _compute_timing_stats(b_doc, before_path)
    a = _compute_timing_stats(a_doc, after_path)
    if b["origin"] != a["origin"] or b["region"] != a["region"]:
        raise ProfError(
            f"cannot diff mismatched origin/region: ({b['origin']}, {b['region']}) vs ({a['origin']}, {a['region']})"
        )
    if b["median_ms"] is None or a["median_ms"] is None:
        raise ProfError("cannot diff timing logs with zero valid runs")
    med_delta = round(a["median_ms"] - b["median_ms"], 6)
    med_pct = round(100.0 * med_delta / b["median_ms"], 2)
    speedup = round(b["median_ms"] / a["median_ms"], 3)
    p95_delta = round(a["p95_ms"] - b["p95_ms"], 6) if (b["p95_ms"] and a["p95_ms"]) else None
    return {
        "kind": "board_timing_diff",
        "origin": b["origin"],
        "region": b["region"],
        "before": b["file"],
        "after": a["file"],
        "before_median_ms": b["median_ms"],
        "after_median_ms": a["median_ms"],
        "median_delta_ms": med_delta,
        "median_delta_pct": med_pct,
        "speedup_x": speedup,
        "before_p95_ms": b["p95_ms"],
        "after_p95_ms": a["p95_ms"],
        "p95_delta_ms": p95_delta,
    }


def diff_traces(before_path: Path, after_path: Path) -> dict[str, Any]:
    bo, bu, be, bi = load_trace(before_path)
    ao, au, ae, ai = load_trace(after_path)
    if bo != ao or bu != au:
        raise ProfError(f"cannot diff mismatched trace origin/unit: ({bo}, {bu}) vs ({ao}, {au})")
    bs = analyze_trace(bo, bu, be, bi)
    as_ = analyze_trace(ao, au, ae, ai)
    span_delta = round(as_["span"] - bs["span"], 6)
    span_pct = round(100.0 * span_delta / bs["span"], 2) if bs["span"] > 0 else 0.0
    return {
        "kind": "trace_diff",
        "origin": bo,
        "time_unit": bu,
        "before_span": bs["span"],
        "after_span": as_["span"],
        "span_delta": span_delta,
        "span_delta_pct": span_pct,
        "speedup_x": round(bs["span"] / as_["span"], 3) if as_["span"] > 0 else None,
        "before_swap_excl": bs["swap_summary"]["ddr_swap_exclusive"],
        "after_swap_excl": as_["swap_summary"]["ddr_swap_exclusive"],
        "before_hazards": len(bs["hazards"]),
        "after_hazards": len(as_["hazards"]),
    }


def _quantiles_us(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"min": None, "median": None, "p95": None, "max": None, "mean": None, "total": 0.0}
    s = sorted(values)
    n = len(s)
    mid = n // 2
    med = s[mid] if n % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0
    p95 = s[math.ceil(0.95 * n) - 1]
    total = sum(s)
    return {
        "min": round(s[0], 3),
        "median": round(med, 3),
        "p95": round(p95, 3),
        "max": round(s[-1], 3),
        "mean": round(total / n, 3),
        "total": round(total, 3),
    }


def _read_text_or_stdin(path_arg: str | Path | None, default_path: Path | None = None) -> tuple[str, str]:
    if path_arg is None or str(path_arg) == "":
        if default_path is None:
            raise ProfError("input path is required (or pass '-' for stdin)")
        target = default_path
        if not target.is_file():
            raise ProfError(
                f"default procfs path not found: {target}; pass a saved top_detail file or '-' for stdin"
            )
        raw = target.read_bytes()
        if len(raw) > MAX_TRACE_BYTES:
            raise ProfError(f"input exceeds {MAX_TRACE_BYTES} bytes: {len(raw)}")
        return str(target), raw.decode("utf-8", errors="replace")

    s = str(path_arg)
    if s == "-":
        raw = sys.stdin.buffer.read(MAX_TRACE_BYTES + 1)
        if len(raw) > MAX_TRACE_BYTES:
            raise ProfError(f"stdin input exceeds {MAX_TRACE_BYTES} bytes")
        return "<stdin>", raw.decode("utf-8", errors="replace")

    target = Path(s)
    if not target.is_file():
        raise ProfError(f"file not found: {target}")
    size = target.stat().st_size
    if size > MAX_TRACE_BYTES:
        raise ProfError(f"file exceeds {MAX_TRACE_BYTES} bytes: {size}")
    return str(target), target.read_text(encoding="utf-8", errors="replace")


def parse_top_detail_text(
    text: str,
    origin_override: str | None = None,
    model_filter: str | None = None,
) -> tuple[str, list[dict[str, Any]], int]:
    """Parse MaixStation `/proc/ax_proc/npu/top_detail` whitespace-delimited lines.

    Expected data row columns (matching `/proc/ax_proc/npu/top_detail`):
      task_id  start  waiting  prepare_ns  running_ns  queue  name  status  [pid]  [extra]
    Header lines, separator rules, blank lines, and `#` comments are skipped.
    """
    detected_origin: str | None = None
    records: list[dict[str, Any]] = []
    skipped = 0

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = re.match(r"^#\s*origin\s*:\s*([A-Za-z0-9_.-]+)\s*$", line, re.I)
            if m and detected_origin is None:
                detected_origin = m.group(1)
            continue
        if set(line) <= set("-=_|+ \t"):
            skipped += 1
            continue

        parts = line.split()
        if len(parts) < 8:
            skipped += 1
            continue
        try:
            task_id = int(parts[0])
            start = int(parts[1])
            waiting = int(parts[2])
            prepare_ns = int(parts[3])
            running_ns = int(parts[4])
            queue = int(parts[5])
        except ValueError:
            skipped += 1
            continue

        name = parts[6]
        status = parts[7]
        if model_filter and model_filter not in name:
            continue
        if len(records) >= MAX_EVENTS:
            raise ProfError(f"top_detail exceeds {MAX_EVENTS} records")

        model_base = re.split(r"[/]", name, maxsplit=1)[0]
        is_bad = bool(BAD_TOP_STATUS_RE.search(status)) or running_ns <= 0
        is_completed = status.upper() == "COMPLETED" and running_ns > 0
        extra: list[str] = parts[8:] if len(parts) > 8 else []
        records.append(
            {
                "line": lineno,
                "task_id": task_id,
                "start": start,
                "waiting": waiting,
                "prepare_ns": prepare_ns,
                "prepare_us": round(prepare_ns / 1000.0, 3),
                "running_ns": running_ns,
                "running_us": round(running_ns / 1000.0, 3),
                "queue": queue,
                "name": name,
                "model_base": model_base,
                "status": status,
                "completed": is_completed,
                "anomaly": is_bad,
                "extra": extra,
            }
        )

    origin = origin_override or detected_origin or "board_procfs"
    if origin not in VALID_PROCFS_ORIGINS:
        raise ProfError(f"procfs origin must be one of {sorted(VALID_PROCFS_ORIGINS)}, got {origin!r}")
    if not records:
        if model_filter:
            raise ProfError(f"no top_detail records matched model filter {model_filter!r}")
        raise ProfError("no valid /proc/ax_proc/npu/top_detail records found")
    return origin, records, skipped


def analyze_top_detail(origin: str, records: list[dict[str, Any]], source: str, skipped: int = 0) -> dict[str, Any]:
    completed = [r for r in records if r["completed"]]
    anomalies = [
        {
            "line": r["line"],
            "task_id": r["task_id"],
            "name": r["name"],
            "queue": r["queue"],
            "status": r["status"],
            "running_ns": r["running_ns"],
        }
        for r in records
        if r["anomaly"]
    ]

    status_counts: dict[str, int] = {}
    for r in records:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

    run_us = [r["running_ns"] / 1000.0 for r in completed]
    prep_us = [r["prepare_ns"] / 1000.0 for r in completed if r["prepare_ns"] >= 0]
    wait_vals = [float(r["waiting"]) for r in completed if r["waiting"] >= 0]

    run_q = _quantiles_us(run_us)
    prep_q = _quantiles_us(prep_us)
    wait_q = _quantiles_us(wait_vals)
    total_run_us = sum(run_us)
    total_prep_us = sum(prep_us)
    prep_share = round(100.0 * total_prep_us / (total_prep_us + total_run_us), 2) if (total_prep_us + total_run_us) > 0 else 0.0

    # Window span from `start` timestamps (microseconds on MaixStation top_detail)
    window_span_us: float | None = None
    busy_pct: float | None = None
    if completed:
        starts = [r["start"] for r in completed]
        ends = [r["start"] + (r["running_ns"] / 1000.0) for r in completed]
        span = max(ends) - min(starts)
        if span > 0:
            window_span_us = round(span, 3)
            iv = _union_intervals([(float(r["start"]), float(r["start"]) + r["running_ns"] / 1000.0) for r in completed])
            busy_pct = round(100.0 * _interval_length(iv) / span, 2)

    by_model: dict[str, list[dict[str, Any]]] = {}
    by_queue: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        by_model.setdefault(r["name"], []).append(r)
        by_queue.setdefault(r["queue"], []).append(r)

    per_model = []
    for name in sorted(by_model):
        mr = by_model[name]
        mc = [x for x in mr if x["completed"]]
        m_run = [x["running_ns"] / 1000.0 for x in mc]
        m_prep = [x["prepare_ns"] / 1000.0 for x in mc if x["prepare_ns"] >= 0]
        m_run_total = sum(m_run)
        m_prep_total = sum(m_prep)
        per_model.append(
            {
                "name": name,
                "model_base": mr[0]["model_base"],
                "count": len(mr),
                "completed": len(mc),
                "errors": sum(1 for x in mr if x["anomaly"]),
                "queues": sorted({x["queue"] for x in mr}),
                "running_us": _quantiles_us(m_run),
                "prepare_us": _quantiles_us(m_prep),
                "prepare_share_pct": round(100.0 * m_prep_total / (m_prep_total + m_run_total), 2)
                if (m_prep_total + m_run_total) > 0
                else 0.0,
            }
        )

    per_queue = []
    for q in sorted(by_queue):
        qr = by_queue[q]
        qc = [x for x in qr if x["completed"]]
        q_run = [x["running_ns"] / 1000.0 for x in qc]
        q_stats = _quantiles_us(q_run)
        per_queue.append(
            {
                "queue": q,
                "count": len(qr),
                "completed": len(qc),
                "errors": sum(1 for x in qr if x["anomaly"]),
                "running_total_us": q_stats["total"],
                "running_median_us": q_stats["median"],
                "running_p95_us": q_stats["p95"],
            }
        )

    return {
        "kind": "top_detail_profile",
        "origin": origin,
        "time_unit": "us",
        "source": source,
        "record_count": len(records),
        "completed_count": len(completed),
        "error_count": len(anomalies),
        "skipped_lines": skipped,
        "status_counts": status_counts,
        "running_us": run_q,
        "prepare_us": prep_q,
        "waiting": wait_q,
        "prepare_share_pct": prep_share,
        "window_span_us": window_span_us,
        "busy_pct": busy_pct,
        "per_model": per_model,
        "per_queue": per_queue,
        "anomalies": anomalies,
    }


def format_top_detail_text(summary: dict[str, Any]) -> str:
    lines = [
        f"OpenMaix top_detail profile ({summary['origin']} · unit: {summary['time_unit']})",
        f"Source: {summary['source']} | Records: {summary['record_count']} "
        f"(completed={summary['completed_count']}, errors={summary['error_count']})",
    ]
    rq = summary["running_us"]
    pq = summary["prepare_us"]
    if rq["median"] is not None:
        lines.append(
            f"Overall running (us): min={rq['min']}  median={rq['median']}  P95={rq['p95']}  "
            f"max={rq['max']}  total={rq['total']}  (prepare share={summary['prepare_share_pct']}%)"
        )
    if pq["median"] is not None:
        lines.append(f"Overall prepare (us): min={pq['min']}  median={pq['median']}  P95={pq['p95']}  max={pq['max']}")
    if summary["window_span_us"] is not None:
        lines.append(f"Window span: {summary['window_span_us']} us | Active busy union: {summary['busy_pct']}%")
    lines.append("")
    lines.append(f"{'Model':<26} {'OK/Tot':>7} {'Med us':>9} {'P95 us':>9} {'Prep us':>9} {'Prep%':>6}")
    lines.append("-" * 72)
    for m in summary["per_model"]:
        rm = m["running_us"]["median"]
        rp = m["running_us"]["p95"]
        pm = m["prepare_us"]["median"]
        lines.append(
            f"{m['name'][:26]:<26} {m['completed']:>3}/{m['count']:<3} "
            f"{('-' if rm is None else f'{rm:.3f}'):>9} "
            f"{('-' if rp is None else f'{rp:.3f}'):>9} "
            f"{('-' if pm is None else f'{pm:.3f}'):>9} "
            f"{m['prepare_share_pct']:>5.1f}%"
        )
    if summary["anomalies"]:
        lines.append("")
        lines.append(f"WARNING: {len(summary['anomalies'])} non-COMPLETED or non-positive record(s) detected:")
        for a in summary["anomalies"][:10]:
            lines.append(
                f"  line {a['line']}: task_id={a['task_id']} name={a['name']} "
                f"queue={a['queue']} status={a['status']} running_ns={a['running_ns']}"
            )
    return "\n".join(lines)


def render_top_detail_svg(
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    lang: str = "zh",
    title: str | None = None,
) -> str:
    width = 920
    height = 360
    left, right, top, bottom = 72, 32, 66, 74
    plot_w = width - left - right
    plot_h = height - top - bottom

    totals_us = [
        (max(0, r["prepare_ns"]) + max(0, r["running_ns"])) / 1000.0
        for r in records
    ]
    max_y = max(totals_us) * 1.15 if totals_us and max(totals_us) > 0 else 1.0

    font = (
        '"DejaVu Sans","Liberation Sans",Arial,sans-serif'
        if lang == "en"
        else '"Noto Sans CJK SC","Microsoft Yahei",sans-serif'
    )
    if title is None:
        title = (
            f"Maix-V top_detail Per-Task Profile ({summary['origin']} · us)"
            if lang == "en"
            else f"Maix-V top_detail 逐任务耗时拆解（{summary['origin']} · 微秒）"
        )
    desc_text = (
        f"Stacked prepare and running durations from top_detail ({summary['origin']}); "
        f"records={summary['record_count']}, median={summary['running_us']['median']} us."
    )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc_text)}</desc>',
        "<style>",
        f'text{{font:12px {font};fill:#142e43}}',
        ".h{font-weight:700;font-size:15px;text-anchor:middle}.s{font-size:11px;fill:#425c72}",
        ".grid{stroke:#dce6ee;stroke-width:1}",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="14" fill="#f5f8fa"/>',
        f'<text x="{width / 2:.0f}" y="28" class="h">{escape(title)}</text>',
        '<rect x="260" y="40" width="12" height="10" rx="2" fill="#116856"/><text x="278" y="49" class="s">running (us)</text>',
        '<rect x="380" y="40" width="12" height="10" rx="2" fill="#c27c2c"/><text x="398" y="49" class="s">prepare (us)</text>',
        '<rect x="500" y="40" width="12" height="10" rx="2" fill="#c25934"/><text x="518" y="49" class="s">anomaly</text>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#ffffff" stroke="#bccfda" stroke-width="1.5"/>',
    ]

    for tick in range(5):
        frac = tick / 4.0
        gy = top + plot_h - frac * plot_h
        val = frac * max_y
        parts.append(f'<line class="grid" x1="{left}" y1="{gy:.1f}" x2="{left + plot_w}" y2="{gy:.1f}"/>')
        parts.append(f'<text x="{left - 8}" y="{gy + 4:.1f}" class="s" text-anchor="end">{val:.1f}</text>')

    n = len(records)
    slot_w = plot_w / max(1, n)
    bar_w = max(2.0, slot_w * 0.72)
    for i, r in enumerate(records):
        x = left + i * slot_w + (slot_w - bar_w) / 2.0
        if r["anomaly"]:
            parts.append(f'<rect x="{x:.1f}" y="{top}" width="{bar_w:.1f}" height="{plot_h}" fill="#c25934" opacity="0.45"/>')
            continue
        run_h = (max(0, r["running_ns"]) / 1000.0 / max_y) * plot_h
        prep_h = (max(0, r["prepare_ns"]) / 1000.0 / max_y) * plot_h
        y_run = top + plot_h - run_h
        y_prep = y_run - prep_h
        parts.append(f'<rect x="{x:.1f}" y="{y_run:.1f}" width="{bar_w:.1f}" height="{max(1.0, run_h):.1f}" fill="#116856" opacity="0.9"/>')
        if prep_h >= 0.8:
            parts.append(f'<rect x="{x:.1f}" y="{y_prep:.1f}" width="{bar_w:.1f}" height="{prep_h:.1f}" fill="#c27c2c" opacity="0.9"/>')

    rq = summary["running_us"]
    if rq["median"] is not None:
        my = top + plot_h - (rq["median"] / max_y) * plot_h
        parts.append(f'<line x1="{left}" y1="{my:.1f}" x2="{left + plot_w}" y2="{my:.1f}" stroke="#193d59" stroke-width="1.5" stroke-dasharray="5 3"/>')
    if rq["p95"] is not None:
        py = top + plot_h - (rq["p95"] / max_y) * plot_h
        parts.append(f'<line x1="{left}" y1="{py:.1f}" x2="{left + plot_w}" y2="{py:.1f}" stroke="#c25934" stroke-width="1.5" stroke-dasharray="3 3"/>')

    if lang == "en":
        f1 = (
            f"Origin: {summary['origin']} | Records: {summary['completed_count']}/{summary['record_count']} OK "
            f"(errors={summary['error_count']}) | Run Med: {rq['median']} us | P95: {rq['p95']} us | Prep share: {summary['prepare_share_pct']}%"
        )
        f2 = "Values parsed directly from top_detail prepare_ns and running_ns columns (converted to us); ceil(0.95n) P95 rule."
    else:
        f1 = (
            f"来源：{summary['origin']} | 记录：{summary['completed_count']}/{summary['record_count']} 成功"
            f"（异常 {summary['error_count']}）| 运行中位：{rq['median']} us | P95：{rq['p95']} us | 准备占比：{summary['prepare_share_pct']}%"
        )
        f2 = "数值直接由 top_detail 的 prepare_ns / running_ns 列换算为微秒；P95 采用第 ⌈0.95n⌉ 项口径。"
    parts.append(f'<text x="{width / 2:.0f}" y="{height - 34}" class="s" text-anchor="middle">{escape(f1)}</text>')
    parts.append(f'<text x="{width / 2:.0f}" y="{height - 15}" class="s" text-anchor="middle">{escape(f2)}</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


def load_program_words(path: Path) -> tuple[str, list[list[int]]]:
    """Load 64-bit dispatcher instruction words from `.om`, `.ctrl`, `.bin`, assembly, or hex list."""
    if not path.is_file():
        raise ProfError(f"program file not found: {path}")
    size = path.stat().st_size
    if size == 0:
        raise ProfError(f"program file is empty: {path}")
    if size > MAX_TRACE_BYTES:
        raise ProfError(f"program file exceeds {MAX_TRACE_BYTES} bytes: {size}")

    suffix = path.suffix.lower()
    if suffix == ".bin":
        raw = path.read_bytes()
        if len(raw) % 8 != 0:
            raise ProfError(f"binary word stream size must be a multiple of 8 bytes, got {len(raw)}")
        count = len(raw) // 8
        if count > MAX_EVENTS:
            raise ProfError(f"program exceeds {MAX_EVENTS} words")
        return "binary_u64_le", [list(struct.unpack(f"<{count}Q", raw))]

    text = path.read_text(encoding="utf-8")
    stripped = text.strip()

    # 1. OpenMaix.line.1 JSON (`.om` or JSON object with `lanes`)
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ProfError(f"invalid JSON in {path}: {exc}") from exc
        if isinstance(obj, dict) and obj.get("format") == "OpenMaix.line.1":
            raw_lanes = obj.get("lanes")
            if not isinstance(raw_lanes, list) or not raw_lanes:
                raise ProfError("OpenMaix.line.1 image has no lanes")
            lanes: list[list[int]] = []
            for li, lane in enumerate(raw_lanes):
                if not isinstance(lane, list) or not lane:
                    raise ProfError(f"lane[{li}] must be a non-empty list of 16-hex-char words")
                words: list[int] = []
                for wi, token in enumerate(lane):
                    if not isinstance(token, str) or not HEX64_RE.match(token.strip()):
                        raise ProfError(f"lane[{li}][{wi}] is not a 64-bit hex word: {token!r}")
                    words.append(int(token.strip(), 16))
                lanes.append(words)
            return "OpenMaix.line.1", lanes
        raise ProfError("unsupported JSON program format (expected format='OpenMaix.line.1')")

    # 2. Bounded `.ctrl` source (AST-only, never executed)
    if suffix == ".ctrl":
        from tools.controlc import compile_source

        try:
            _, words, _ = compile_source(text)
        except (ValueError, SyntaxError, RecursionError) as exc:
            raise ProfError(f"failed to compile {path}: {exc}") from exc
        return "controlc_source", [list(words)]

    # 3. Try raw 64-bit hex word list (ignoring `#` comments)
    hex_tokens: list[int] = []
    non_hex_found = False
    for raw_line in text.splitlines():
        clean = raw_line.split("#", 1)[0].strip()
        if not clean:
            continue
        for tok in re.split(r"[\s,]+", clean):
            if not tok:
                continue
            m = HEX64_RE.match(tok)
            if m:
                hex_tokens.append(int(m.group(1), 16))
            else:
                non_hex_found = True
                break
        if non_hex_found:
            break
    if hex_tokens and not non_hex_found:
        return "hex_words", [hex_tokens]

    # 4. Dispatcher assembly text (via tools.dispatch.assemble)
    from tools.dispatch import assemble

    try:
        words = assemble(text)
    except ValueError as exc:
        raise ProfError(f"unable to parse {path} as OpenMaix.line.1, hex words, or dispatcher assembly: {exc}") from exc
    if not words:
        raise ProfError(f"program produced zero instruction words: {path}")
    return "dispatch_asm", [list(words)]


def analyze_isa(path: Path) -> dict[str, Any]:
    from tools.control import eu_name, unpack

    input_kind, lanes = load_program_words(path)
    opcode_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {
        "config_issue": 0,
        "memory_reg": 0,
        "alu_ctrl": 0,
        "sync_wait": 0,
        "nop_exit": 0,
    }
    eu_targets: dict[str, int] = {}
    wait_auth_units: dict[str, int] = {}
    unassigned_words = 0
    per_lane: list[dict[str, Any]] = []
    total_words = 0

    for li, words in enumerate(lanes):
        lane_ops: dict[str, int] = {}
        lane_eus: dict[str, int] = {}
        lane_unassigned = 0
        for wi, word in enumerate(words):
            try:
                rec = unpack(word)
            except ValueError as exc:
                raise ProfError(f"lane[{li}][{wi}] word 0x{word:016x}: {exc}") from exc
            op = rec["op"]
            vals = rec["values"]
            total_words += 1
            opcode_counts[op] = opcode_counts.get(op, 0) + 1
            lane_ops[op] = lane_ops.get(op, 0) + 1
            cat = ISA_CATEGORY_MAP.get(op, "other")
            category_counts[cat] = category_counts.get(cat, 0) + 1
            if rec["other"]:
                unassigned_words += 1
                lane_unassigned += 1
            if "eu" in vals:
                eu_id = vals["eu"]
                ename = eu_name(eu_id) if eu_id <= 15 else f"EU{eu_id}"
                eu_targets[ename] = eu_targets.get(ename, 0) + 1
                lane_eus[ename] = lane_eus.get(ename, 0) + 1
            if op == "WAIT_AUTH":
                mask = vals["units"]
                for bit in range(16):
                    if mask & (1 << bit):
                        uid = bit + 1
                        uname = eu_name(uid) if uid <= 15 else f"EU{uid}"
                        wait_auth_units[uname] = wait_auth_units.get(uname, 0) + 1
        per_lane.append(
            {
                "lane": li,
                "word_count": len(words),
                "opcode_counts": dict(sorted(lane_ops.items())),
                "eu_targets": dict(sorted(lane_eus.items())),
                "unassigned_bit_words": lane_unassigned,
            }
        )

    sync_ratio = round(100.0 * category_counts["sync_wait"] / total_words, 2) if total_words else 0.0
    nop_ratio = round(100.0 * opcode_counts.get("NOP", 0) / total_words, 2) if total_words else 0.0
    return {
        "kind": "isa_summary",
        "file": str(path),
        "input_kind": input_kind,
        "lane_count": len(lanes),
        "word_count": total_words,
        "opcode_counts": dict(sorted(opcode_counts.items())),
        "category_counts": category_counts,
        "eu_targets": dict(sorted(eu_targets.items())),
        "wait_auth_units": dict(sorted(wait_auth_units.items())),
        "unassigned_bit_words": unassigned_words,
        "sync_ratio_pct": sync_ratio,
        "nop_ratio_pct": nop_ratio,
        "per_lane": per_lane,
    }


def format_isa_text(summary: dict[str, Any]) -> str:
    lines = [
        f"OpenMaix ISA summary: {summary['file']} ({summary['input_kind']})",
        f"Lanes: {summary['lane_count']} | Total 64-bit words: {summary['word_count']} | "
        f"Sync/Wait: {summary['sync_ratio_pct']}% | NOP: {summary['nop_ratio_pct']}% | "
        f"Unassigned-bit words: {summary['unassigned_bit_words']}",
        "",
        "Categories: " + ", ".join(f"{k}={v}" for k, v in summary["category_counts"].items()),
        "Opcodes:    " + ", ".join(f"{k}={v}" for k, v in summary["opcode_counts"].items()),
    ]
    if summary["eu_targets"]:
        lines.append("EU targets: " + ", ".join(f"{k}={v}" for k, v in summary["eu_targets"].items()))
    if summary["wait_auth_units"]:
        lines.append("WAIT_AUTH:  " + ", ".join(f"{k}={v}" for k, v in summary["wait_auth_units"].items()))
    return "\n".join(lines)


def correlate_profile_and_isa(
    profile_summary: dict[str, Any],
    isa_summary: dict[str, Any],
    transfer_bytes: int | None = None,
) -> dict[str, Any]:
    if transfer_bytes is not None and transfer_bytes <= 0:
        raise ProfError("--bytes must be a positive integer")
    rq = profile_summary["running_us"]
    med_us = rq["median"]
    p95_us = rq["p95"]
    if med_us is None or med_us <= 0:
        raise ProfError("cannot correlate: top_detail has zero COMPLETED records with positive duration")

    words = isa_summary["word_count"]
    derived: dict[str, Any] = {
        "words_per_us_median": round(words / med_us, 4),
        "ns_per_word_median": round((med_us * 1000.0) / words, 2) if words > 0 else None,
        "note": "Derived ratios from static ISA word count and top_detail running_ns; not hardware cycle or DRAM counters.",
    }
    if transfer_bytes is not None:
        # Decimal GB/s = bytes / (us * 1e-6) / 1e9 = bytes / (us * 1000)
        derived["bytes"] = transfer_bytes
        derived["effective_gb_s_median"] = round(transfer_bytes / (med_us * 1000.0), 4)
        if p95_us and p95_us > 0:
            derived["effective_gb_s_p95"] = round(transfer_bytes / (p95_us * 1000.0), 4)
        derived["bandwidth_note"] = "Effective GB/s = --bytes / top_detail running time (10^9 B/s); not a raw DRAM counter."

    return {
        "kind": "profile_isa_correlation",
        "origin": profile_summary["origin"],
        "procfs": {
            "source": profile_summary["source"],
            "completed_count": profile_summary["completed_count"],
            "error_count": profile_summary["error_count"],
            "running_us": profile_summary["running_us"],
            "prepare_us": profile_summary["prepare_us"],
            "prepare_share_pct": profile_summary["prepare_share_pct"],
        },
        "isa": {
            "file": isa_summary["file"],
            "input_kind": isa_summary["input_kind"],
            "lane_count": isa_summary["lane_count"],
            "word_count": isa_summary["word_count"],
            "category_counts": isa_summary["category_counts"],
            "eu_targets": isa_summary["eu_targets"],
            "wait_auth_units": isa_summary["wait_auth_units"],
            "sync_ratio_pct": isa_summary["sync_ratio_pct"],
            "nop_ratio_pct": isa_summary["nop_ratio_pct"],
        },
        "derived": derived,
    }


def format_correlate_text(corr: dict[str, Any]) -> str:
    p = corr["procfs"]
    i = corr["isa"]
    d = corr["derived"]
    lines = [
        f"OpenMaix profile-ISA correlation ({corr['origin']})",
        f"Procfs: {p['source']} | OK={p['completed_count']} errors={p['error_count']} | "
        f"run med={p['running_us']['median']} us (P95={p['running_us']['p95']} us) | prep share={p['prepare_share_pct']}%",
        f"ISA:    {i['file']} ({i['input_kind']}) | lanes={i['lane_count']} words={i['word_count']} | "
        f"sync={i['sync_ratio_pct']}% nop={i['nop_ratio_pct']}%",
        f"Derived: {d['words_per_us_median']} words/us ({d['ns_per_word_median']} ns/word)",
    ]
    if "effective_gb_s_median" in d:
        lines.append(
            f"Derived effective bandwidth ({d['bytes']} B): "
            f"median={d['effective_gb_s_median']} GB/s"
            + (f", P95={d['effective_gb_s_p95']} GB/s" if "effective_gb_s_p95" in d else "")
        )
    lines.append(f"Note: {d['note']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MaixStation profiler & standalone SVG visualizer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_trace = sub.add_parser("trace", help="Analyze simulator or npu_perf trace JSON and optionally emit SVG Gantt")
    p_trace.add_argument("path", type=Path)
    p_trace.add_argument("--origin", choices=sorted(VALID_ORIGINS), default=None)
    p_trace.add_argument("--svg", type=Path, default=None)
    p_trace.add_argument("--lang", choices=("zh", "en"), default="zh")
    p_trace.add_argument("--title", default=None)

    p_board = sub.add_parser("board", help="Aggregate board data/timing/*.json logs and optionally emit scaling SVG")
    p_board.add_argument("paths", type=Path, nargs="+")
    p_board.add_argument("--svg", type=Path, default=None)
    p_board.add_argument("--lang", choices=("zh", "en"), default="zh")
    p_board.add_argument("--title", default=None)

    p_insp = sub.add_parser("inspect", help="Inspect one timing JSON per-call series and optionally emit SVG")
    p_insp.add_argument("path", type=Path)
    p_insp.add_argument("--svg", type=Path, default=None)
    p_insp.add_argument("--lang", choices=("zh", "en"), default="zh")

    p_diff = sub.add_parser("diff", help="Compare before/after board timing JSONs or trace JSONs")
    p_diff.add_argument("before", type=Path)
    p_diff.add_argument("after", type=Path)
    p_diff.add_argument("--mode", choices=("auto", "board", "trace"), default="auto")
    p_diff.add_argument("--max-regress-pct", type=float, default=None)

    p_prof = sub.add_parser(
        "profile",
        help="Parse /proc/ax_proc/npu/top_detail (file, '-', or live procfs) and aggregate per-model/per-queue stats",
    )
    p_prof.add_argument("path", nargs="?", default=None, help="top_detail file path, '-' for stdin, or omit on-board")
    p_prof.add_argument("--model", default=None, help="Optional substring filter on model/subgraph name")
    p_prof.add_argument("--origin", choices=sorted(VALID_PROCFS_ORIGINS), default=None)
    p_prof.add_argument("--format", choices=("json", "text"), default="json")
    p_prof.add_argument("--svg", type=Path, default=None)
    p_prof.add_argument("--lang", choices=("zh", "en"), default="zh")
    p_prof.add_argument("--title", default=None)

    p_isa = sub.add_parser("isa", help="Decode OpenMaix.line.1 (.om), .ctrl, assembly, hex words, or .bin ISA mix")
    p_isa.add_argument("program", type=Path)
    p_isa.add_argument("--format", choices=("json", "text"), default="json")

    p_corr = sub.add_parser("correlate", help="Correlate top_detail profile with program ISA summary and optional --bytes")
    p_corr.add_argument("top_detail", help="top_detail file path or '-' for stdin")
    p_corr.add_argument("program", type=Path)
    p_corr.add_argument("--bytes", dest="transfer_bytes", type=int, default=None)
    p_corr.add_argument("--model", default=None, help="Optional substring filter on top_detail model name")
    p_corr.add_argument("--origin", choices=sorted(VALID_PROCFS_ORIGINS), default=None)
    p_corr.add_argument("--format", choices=("json", "text"), default="json")

    p_svg = sub.add_parser("svg", help="Render standalone SVG breakdown directly from a top_detail capture")
    p_svg.add_argument("top_detail", help="top_detail file path or '-' for stdin")
    p_svg.add_argument("out_svg", type=Path)
    p_svg.add_argument("--model", default=None, help="Optional substring filter on top_detail model name")
    p_svg.add_argument("--origin", choices=sorted(VALID_PROCFS_ORIGINS), default=None)
    p_svg.add_argument("--lang", choices=("zh", "en"), default="zh")
    p_svg.add_argument("--title", default=None)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "trace":
            origin, unit, events, ignored = load_trace(args.path, args.origin)
            summary = analyze_trace(origin, unit, events, ignored)
            if args.svg is not None:
                svg = render_gantt_svg(summary, events, lang=args.lang, title=args.title)
                args.svg.parent.mkdir(parents=True, exist_ok=True)
                args.svg.write_text(svg, encoding="utf-8")
                summary["svg_written"] = str(args.svg)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        elif args.cmd == "board":
            summary = analyze_board_timings(args.paths)
            if args.svg is not None:
                svg = render_board_svg(summary, lang=args.lang, title=args.title)
                args.svg.parent.mkdir(parents=True, exist_ok=True)
                args.svg.write_text(svg, encoding="utf-8")
                summary["svg_written"] = str(args.svg)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        elif args.cmd == "inspect":
            doc = _read_json(args.path)
            stats = _compute_timing_stats(doc, args.path)
            if args.svg is not None:
                svg = render_inspect_svg(doc, stats, lang=args.lang)
                args.svg.parent.mkdir(parents=True, exist_ok=True)
                args.svg.write_text(svg, encoding="utf-8")
                stats["svg_written"] = str(args.svg)
            print(json.dumps(stats, ensure_ascii=False, indent=2))
        elif args.cmd == "diff":
            mode = args.mode
            if mode == "auto":
                probe = _read_json(args.before)
                mode = "board" if isinstance(probe, dict) and "samples_ms" in probe else "trace"
            out = diff_board_timings(args.before, args.after) if mode == "board" else diff_traces(args.before, args.after)
            print(json.dumps(out, ensure_ascii=False, indent=2))
            if args.max_regress_pct is not None:
                pct = out.get("median_delta_pct", out.get("span_delta_pct", 0.0))
                if pct > args.max_regress_pct:
                    return 3
        elif args.cmd == "profile":
            src, text = _read_text_or_stdin(args.path, DEFAULT_TOP_DETAIL_PATH)
            origin, records, skipped = parse_top_detail_text(text, args.origin, args.model)
            summary = analyze_top_detail(origin, records, src, skipped)
            if args.svg is not None:
                svg = render_top_detail_svg(summary, records, lang=args.lang, title=args.title)
                args.svg.parent.mkdir(parents=True, exist_ok=True)
                args.svg.write_text(svg, encoding="utf-8")
                summary["svg_written"] = str(args.svg)
            if args.format == "text":
                print(format_top_detail_text(summary))
            else:
                print(json.dumps(summary, ensure_ascii=False, indent=2))
        elif args.cmd == "isa":
            summary = analyze_isa(args.program)
            if args.format == "text":
                print(format_isa_text(summary))
            else:
                print(json.dumps(summary, ensure_ascii=False, indent=2))
        elif args.cmd == "correlate":
            src, text = _read_text_or_stdin(args.top_detail)
            origin, records, skipped = parse_top_detail_text(text, args.origin, args.model)
            prof_sum = analyze_top_detail(origin, records, src, skipped)
            isa_sum = analyze_isa(args.program)
            corr = correlate_profile_and_isa(prof_sum, isa_sum, args.transfer_bytes)
            if args.format == "text":
                print(format_correlate_text(corr))
            else:
                print(json.dumps(corr, ensure_ascii=False, indent=2))
        elif args.cmd == "svg":
            src, text = _read_text_or_stdin(args.top_detail)
            origin, records, skipped = parse_top_detail_text(text, args.origin, args.model)
            prof_sum = analyze_top_detail(origin, records, src, skipped)
            svg = render_top_detail_svg(prof_sum, records, lang=args.lang, title=args.title)
            args.out_svg.parent.mkdir(parents=True, exist_ok=True)
            args.out_svg.write_text(svg, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "svg_written": str(args.out_svg),
                        "origin": origin,
                        "record_count": prof_sum["record_count"],
                        "completed_count": prof_sum["completed_count"],
                        "error_count": prof_sum["error_count"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        return 0
    except (ProfError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
