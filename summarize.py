#!/usr/bin/env python3
"""Print leaderboard + breakdowns from scored.csv, optionally as an HTML report."""
import argparse
import html
from datetime import date, datetime
from pathlib import Path

import pandas as pd

TESTS_DIR = Path(__file__).parent
DEFAULT_SCORED = TESTS_DIR / "outputs" / "scored.csv"
DIMENSIONS = ["factual_accuracy", "completeness", "french_quality", "format_adherence"]


def drop_errored(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where the runner recorded an error (response empty, error set).

    These rows have zero-valued latency/eval/score fields that would skew medians and means.
    """
    if "error" not in df.columns:
        return df
    errored = df["error"].fillna("").astype(str).str.len() > 0
    return df[~errored]


def leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    table = (
        df.groupby("model")["overall"]
        .mean()
        .sort_values(ascending=False)
        .round(2)
        .to_frame(name="mean_overall")
    )
    table["n"] = df.groupby("model").size()
    return table


def category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.pivot_table(index="model", columns="category", values="overall", aggfunc="mean")
        .round(2)
    )


def dimension_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("model")[DIMENSIONS + ["overall"]].mean().round(2)


def latency_table(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("model")
        .agg(
            median_latency_ms=("latency_ms", "median"),
            median_tps=("eval_tokens_per_s", "median"),
        )
        .round(1)
    )


# --- HTML rendering -----------------------------------------------------------

_CSS = """
:root {
  --bg: #f6f7fb;
  --surface: #ffffff;
  --ink: #0f172a;
  --muted: #64748b;
  --line: #e6e8ef;
  --line-strong: #cbd5e1;
  --accent: #2563eb;
  --accent-soft: #e0e9ff;
  --good: #047857;
  --good-soft: #d1fae5;
  --gold: #b8860b;
  --gold-soft: #fef3c7;
  --silver: #4b5563;
  --silver-soft: #e5e7eb;
  --bronze: #9a3412;
  --bronze-soft: #fde6d3;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink); }
body {
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto,
               "Helvetica Neue", Arial, sans-serif;
  font-size: 14px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}
.container { max-width: 1180px; margin: 0 auto; padding: 40px 28px 64px; }
header.report-header {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 16px;
  padding-bottom: 20px;
  border-bottom: 1px solid var(--line);
  margin-bottom: 28px;
}
.title-block h1 {
  font-size: 26px;
  font-weight: 700;
  letter-spacing: -0.01em;
  margin: 0 0 6px;
}
.title-block .subtitle {
  color: var(--muted);
  font-size: 13px;
}
.meta-block {
  display: flex;
  gap: 22px;
  flex-wrap: wrap;
  font-size: 12px;
  color: var(--muted);
}
.meta-block .meta-item { display: flex; flex-direction: column; }
.meta-block .meta-label {
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-size: 10.5px;
  color: #94a3b8;
  margin-bottom: 2px;
}
.meta-block .meta-value {
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  font-weight: 500;
}
section.card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 10px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
  margin-bottom: 22px;
  overflow: hidden;
}
section.card > .card-head {
  padding: 16px 20px 12px;
  border-bottom: 1px solid var(--line);
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
}
section.card .card-title {
  font-size: 15px;
  font-weight: 600;
  letter-spacing: 0.005em;
}
section.card .card-caption {
  font-size: 12px;
  color: var(--muted);
}
.table-wrap { overflow-x: auto; }
table {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
}
thead th {
  text-align: left;
  font-weight: 600;
  font-size: 11.5px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
  padding: 12px 16px;
  border-bottom: 1px solid var(--line);
  background: #fafbfd;
  white-space: nowrap;
}
thead th.num, tbody td.num { text-align: right; }
tbody td {
  padding: 11px 16px;
  border-bottom: 1px solid var(--line);
  font-size: 13.5px;
}
tbody tr:last-child td { border-bottom: none; }
tbody tr:hover td { background: #f8fafc; }
td.model-name { font-weight: 500; color: var(--ink); }
td.rank { width: 1%; padding-right: 8px; }
.pill {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 26px;
  height: 22px;
  padding: 0 8px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  color: var(--muted);
  background: #f1f5f9;
  border: 1px solid var(--line-strong);
}
.pill.rank-1 { color: var(--gold);   background: var(--gold-soft);   border-color: #f1d180; }
.pill.rank-2 { color: var(--silver); background: var(--silver-soft); border-color: #cbd2dc; }
.pill.rank-3 { color: var(--bronze); background: var(--bronze-soft); border-color: #f1bf94; }
td.best {
  background: var(--accent-soft);
  font-weight: 600;
  color: #1e3a8a;
  position: relative;
}
tbody tr.leader td { background: #fffaeb; }
tbody tr.leader:hover td { background: #fff4d6; }
tbody tr.leader td.model-name { font-weight: 600; }
footer.report-footer {
  margin-top: 32px;
  padding-top: 18px;
  border-top: 1px solid var(--line);
  font-size: 11.5px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}
@media (max-width: 640px) {
  .container { padding: 24px 16px 40px; }
  header.report-header { flex-direction: column; align-items: flex-start; }
}
"""


def _fmt_cell(value, fmt: str) -> str:
    if pd.isna(value):
        return '<span style="color:#cbd5e1">—</span>'
    if fmt == "int":
        return f"{int(value):,}"
    if fmt == "f1":
        return f"{value:,.1f}"
    if fmt == "f2":
        return f"{value:,.2f}"
    return html.escape(str(value))


def _render_table(
    df: pd.DataFrame,
    *,
    index_label: str,
    index_header_class: str = "",
    column_formats: dict | None = None,
    highlight: dict | None = None,
    show_rank: bool = False,
    leader_index=None,
) -> str:
    """Render a DataFrame to an HTML <table>.

    column_formats: maps column name -> 'int' | 'f1' | 'f2'
    highlight:      maps column name -> 'max' | 'min'  (highlights best cell per column)
    show_rank:      prepend a rank pill column
    leader_index:   index value whose row should get the leader treatment
    """
    column_formats = column_formats or {}
    highlight = highlight or {}

    # Best index per highlighted column (skip NaN)
    best_idx = {}
    for col, direction in highlight.items():
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        best_idx[col] = series.idxmax() if direction == "max" else series.idxmin()

    parts: list[str] = ['<div class="table-wrap"><table>']

    # <thead>
    parts.append("<thead><tr>")
    if show_rank:
        parts.append('<th class="num">#</th>')
    parts.append(f'<th class="{index_header_class}">{html.escape(index_label)}</th>')
    for col in df.columns:
        parts.append(f'<th class="num">{html.escape(str(col))}</th>')
    parts.append("</tr></thead>")

    # <tbody>
    parts.append("<tbody>")
    for rank, (idx, row) in enumerate(df.iterrows(), start=1):
        row_classes = []
        if leader_index is not None and idx == leader_index:
            row_classes.append("leader")
        tr_open = f'<tr class="{" ".join(row_classes)}">' if row_classes else "<tr>"
        parts.append(tr_open)

        if show_rank:
            pill_cls = f"pill rank-{rank}" if rank <= 3 else "pill"
            parts.append(f'<td class="rank"><span class="{pill_cls}">{rank}</span></td>')

        parts.append(f'<td class="model-name">{html.escape(str(idx))}</td>')

        for col in df.columns:
            fmt = column_formats.get(col, "f2")
            cell = _fmt_cell(row[col], fmt)
            cls = "num"
            if col in best_idx and idx == best_idx[col]:
                cls += " best"
            parts.append(f'<td class="{cls}">{cell}</td>')
        parts.append("</tr>")
    parts.append("</tbody></table></div>")

    return "".join(parts)


def _section(title: str, caption: str, table_html: str) -> str:
    return (
        '<section class="card">'
        '<div class="card-head">'
        f'<div class="card-title">{html.escape(title)}</div>'
        f'<div class="card-caption">{html.escape(caption)}</div>'
        "</div>"
        f"{table_html}"
        "</section>"
    )


def render_html(
    df: pd.DataFrame,
    *,
    source: Path,
    dropped: int,
    raw_n: int,
    generated_at: datetime | None = None,
) -> str:
    """Build the full HTML report as a single self-contained string."""
    generated_at = generated_at or datetime.now()

    lb = leaderboard(df)
    cat = category_breakdown(df)
    dim = dimension_breakdown(df)
    lat = latency_table(df)

    leader = lb.index[0] if len(lb) else None
    n_models = len(lb)
    n_rows_used = len(df)

    lb_html = _render_table(
        lb,
        index_label="Model",
        column_formats={"mean_overall": "f2", "n": "int"},
        highlight={"mean_overall": "max"},
        show_rank=True,
        leader_index=leader,
    )
    cat_html = _render_table(
        cat,
        index_label="Model",
        column_formats={c: "f2" for c in cat.columns},
        highlight={c: "max" for c in cat.columns},
        leader_index=leader,
    )
    dim_html = _render_table(
        dim,
        index_label="Model",
        column_formats={c: "f2" for c in dim.columns},
        highlight={c: "max" for c in dim.columns},
        leader_index=leader,
    )
    lat_html = _render_table(
        lat,
        index_label="Model",
        column_formats={"median_latency_ms": "f1", "median_tps": "f1"},
        highlight={"median_latency_ms": "min", "median_tps": "max"},
        leader_index=leader,
    )

    title = "Model Comparison"
    subtitle = (
        f"{n_models} model{'s' if n_models != 1 else ''} • "
        f"{n_rows_used:,} scored response{'s' if n_rows_used != 1 else ''}"
    )
    if dropped:
        subtitle += f" • {dropped} errored row{'s' if dropped != 1 else ''} dropped"

    meta_items = [
        ("Generated",    generated_at.strftime("%Y-%m-%d %H:%M")),
        ("Source",       source.name),
        ("Rows (raw)",   f"{raw_n:,}"),
        ("Rows (used)",  f"{n_rows_used:,}"),
    ]
    meta_html = "".join(
        f'<div class="meta-item">'
        f'<span class="meta-label">{html.escape(label)}</span>'
        f'<span class="meta-value">{html.escape(value)}</span>'
        f"</div>"
        for label, value in meta_items
    )

    return (
        "<!DOCTYPE html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)} — {generated_at.strftime('%Y-%m-%d')}</title>"
        f"<style>{_CSS}</style>"
        "</head>"
        "<body>"
        '<div class="container">'
        '<header class="report-header">'
        '<div class="title-block">'
        f"<h1>{html.escape(title)}</h1>"
        f'<div class="subtitle">{html.escape(subtitle)}</div>'
        "</div>"
        f'<div class="meta-block">{meta_html}</div>'
        "</header>"
        + _section(
            "Leaderboard",
            "Mean overall score per model (0–5, higher is better)",
            lb_html,
        )
        + _section(
            "Per-category mean overall",
            "Mean overall score broken down by question category (higher is better)",
            cat_html,
        )
        + _section(
            "Per-dimension mean",
            "Mean score on each judge dimension and overall (higher is better)",
            dim_html,
        )
        + _section(
            "Latency",
            "Median latency (lower is better) and median throughput (higher is better)",
            lat_html,
        )
        + '<footer class="report-footer">'
        f"<span>Source: {html.escape(str(source))}</span>"
        f"<span>Generated by summarize.py at {generated_at.strftime('%Y-%m-%d %H:%M:%S')}</span>"
        "</footer>"
        "</div>"
        "</body></html>"
    )


# --- CLI ----------------------------------------------------------------------

def _resolve_html_path(html_arg) -> Path:
    """Map the --html argument to an output path.

    - True (flag with no value) → ``model-comparison_YYYY-MM-DD.html`` in cwd
    - str                       → that path verbatim
    """
    if html_arg is True:
        return Path(f"model-comparison_{date.today().isoformat()}.html")
    return Path(html_arg)


def main():
    parser = argparse.ArgumentParser(description="Summarize scored benchmark results")
    parser.add_argument("--scored", type=Path, default=DEFAULT_SCORED,
                        help="Scored CSV path")
    parser.add_argument(
        "--html", nargs="?", const=True, default=None, metavar="FILE",
        help="Write an HTML report. With no value, defaults to "
             "model-comparison_YYYY-MM-DD.html in the current directory.",
    )
    args = parser.parse_args()

    if not args.scored.exists():
        raise SystemExit(f"Scored CSV not found at {args.scored}")

    df = pd.read_csv(args.scored)

    raw_n = len(df)
    df = drop_errored(df)
    dropped = raw_n - len(df)
    if dropped:
        print(f"NOTE: dropped {dropped} errored row(s) from analysis\n")

    print("=== LEADERBOARD (mean overall, 0-5) ===")
    print(leaderboard(df).to_string())
    print("\n=== PER-CATEGORY MEAN OVERALL ===")
    print(category_breakdown(df).to_string())
    print("\n=== PER-DIMENSION MEAN ===")
    print(dimension_breakdown(df).to_string())
    print("\n=== LATENCY ===")
    print(latency_table(df).to_string())

    if args.html is not None:
        html_path = _resolve_html_path(args.html)
        report = render_html(df, source=args.scored, dropped=dropped, raw_n=raw_n)
        html_path.write_text(report, encoding="utf-8")
        print(f"\nHTML report written to {html_path}")


if __name__ == "__main__":
    main()
