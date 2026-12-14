# -*- coding: utf-8 -*-
"""Plot a bump chart from the existing annual TF-IDF Top-10 Excel ranking.

Requirements: matplotlib, numpy, openpyxl
Run: python plot_yearly_tfidf_bump.py
Optional: --input FILE.xlsx --sheet SHEET --output-dir DIR --dpi 300

Ranks are read from Excel, never recalculated. A term outside a period's Top10
has no observed rank: leave its point blank. Consecutive periods use solid
curves; re-entries after one or more missing periods use dashed curves.
2026 is already included in the source workbook's 2025 group.
Terms observed only in middle periods are labeled beside their first point.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import openpyxl


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_INPUT = (
    PROJECT_ROOT / "outputs/yearly_tfidf_20261126"
    / "全体文献_五时期TFIDF前10词_2026并入2025.xlsx"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/yearly_tfidf_bump_20261126"
PERIODS = ["2021及以前", "2022", "2023", "2024", "2025"]
PERIOD_LABELS = ["2021 and earlier", "2022", "2023", "2024", "2025"]

# Font sizes in points. Keep the main title at its original size.
FONT_SIZES = {
    "title": 24,
    "base": 16,
    "subtitle": 18,
    "year": 22,
    "rank": 20,
    "axis_label": 21,
    "keyword": 20,
    "middle_keyword": 17,
}

# Display labels only: raw phrases remain unchanged in the rank matrix/audit.
# The source phrase "transfromers" is a spelling variant in the model's data.
DISPLAY_LABELS = {
    "pretrained language model": "PLM",
    "bidirectional encoder representations from transformers": "BERT",
    "bidirectional encoder representations from transfromers": "BERT",
    "name entity recognition": "NER",
    "named entity recognition": "NER",
    "knowledge graph completion": "KG completion",
    "knowledge graph construction": "KG construction",
    "knowledge graph embed": "KG embedding",
    "retrieval augmented generation": "RAG",
    "graph retrieval augmented generation": "GraphRAG",
    "natural language process": "NLP",
    "question answer": "Question answering",
    "commonsense question answer": "Commonsense QA",
    "gpt": "GPT",
    "ernie": "ERNIE",
    "wikidata": "Wikidata",
    "f1 score": "F1 score",
    "conditional random field": "CRF",
    "knowledge graph": "KG",
    "large language model": "LLM"
}
LEGEND_LABELS = {
    "pretrained language model": "PLM: Pretrained language model",
    "bidirectional encoder representations from transformers": "BERT",
    "bidirectional encoder representations from transfromers": "BERT",
    "name entity recognition": "NER: Named entity recognition",
    "named entity recognition": "NER: Named entity recognition",
    "natural language process": "NLP: Natural language processing",
    "retrieval augmented generation": "RAG: Retrieval-augmented generation",
    "graph retrieval augmented generation": "GraphRAG",
}
PALETTE = [
    "#457B9D", "#2A9D8F", "#264653", "#B58500", "#4C7CDB",
    "#CC3983", "#6A4C93", "#0097A7", "#ED6A5A", "#7B8C26",
    "#EC994B", "#5C735D", "#A34B12", "#009E73", "#B04646",
    "#1678A5", "#8147CF", "#756457", "#B32879", "#687FBB",
    "#8C740C", "#268B86", "#C15A85", "#704E31", "#6A7A30",
]


def load_rankings(input_path: Path, sheet_name: str):
    """Validate exactly 10 distinct ranks/terms per period and preserve ranks."""
    workbook = openpyxl.load_workbook(input_path, read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            raise ValueError(f"Sheet {sheet_name!r} not found: {workbook.sheetnames}")
        rows = workbook[sheet_name].iter_rows(values_only=True)
        headers = list(next(rows))
        required = ["时期", "排名", "关键词短语", "平均\nTF-IDF", "时期\n文档数"]
        missing = [name for name in required if name not in headers]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        columns = {name: headers.index(name) for name in required}
        by_period = {period: {} for period in PERIODS}
        counts = {}
        records = []
        for excel_row, row in enumerate(rows, 2):
            period = row[columns["时期"]]
            if period is None:
                continue
            # Accept the source's merged-period name when only its display
            # name has been shortened in PERIODS; no observations are changed.
            if period not in by_period:
                period = {"2025（含2026）": "2025", "2025": "2025（含2026）"}.get(period, period)
            if period not in by_period:
                raise ValueError(f"Unknown period at Excel row {excel_row}: {period}")
            rank = row[columns["排名"]]
            term = str(row[columns["关键词短语"]] or "").strip()
            score = row[columns["平均\nTF-IDF"]]
            count = row[columns["时期\n文档数"]]
            if (isinstance(rank, bool) or not isinstance(rank, (int, float))
                    or not math.isfinite(rank) or int(rank) != rank or not 1 <= rank <= 10):
                raise ValueError(f"Invalid rank at Excel row {excel_row}: {rank}")
            rank = int(rank)
            if not term or rank in by_period[period] or term in by_period[period].values():
                raise ValueError(f"Empty/duplicate term or rank at Excel row {excel_row}")
            if not isinstance(score, (int, float)) or not math.isfinite(score) or score < 0:
                raise ValueError(f"Invalid/cached TF-IDF value at Excel row {excel_row}")
            if not isinstance(count, (int, float)) or int(count) != count or count < 1:
                raise ValueError(f"Invalid document count at Excel row {excel_row}")
            if period in counts and counts[period] != count:
                raise ValueError(f"Inconsistent document counts in {period}")
            counts[period] = int(count)
            by_period[period][rank] = term
            records.append({"period": period, "rank": rank, "term": term,
                            "mean_tfidf": score, "documents": int(count)})
        for period, ranks in by_period.items():
            if set(ranks) != set(range(1, 11)):
                raise ValueError(f"{period}: expected ranks 1--10, got {sorted(ranks)}")
            scores = {r["rank"]: r["mean_tfidf"] for r in records if r["period"] == period}
            if any(scores[r] < scores[r + 1] - 1e-12 for r in range(1, 10)):
                raise ValueError(f"TF-IDF values disagree with ranks in {period}")
        terms = list(dict.fromkeys(by_period[p][r] for p in PERIODS for r in range(1, 11)))
        matrix = np.full((len(terms), len(PERIODS)), np.nan)
        term_index = {term: i for i, term in enumerate(terms)}
        for x, period in enumerate(PERIODS):
            for rank, term in by_period[period].items():
                matrix[term_index[term], x] = rank
        assert int(np.isfinite(matrix).sum()) == len(records) == 50
        return terms, matrix, counts, records
    finally:
        workbook.close()


def label_for(term: str, full_labels: bool = False) -> str:
    return term if full_labels else DISPLAY_LABELS.get(term, term[:1].upper() + term[1:])


def add_curve(ax, x0: int, y0: float, y1: float, color: str,
              x1: int | None = None, dashed: bool = False):
    """Cubic Bezier: horizontal tangents, monotone ranks, no spline overshoot."""
    x1 = x0 + 1 if x1 is None else x1
    width = x1 - x0
    if width <= 0:
        raise ValueError("Curve endpoints must be in increasing period order")
    path = MplPath([(x0, y0), (x0 + .45 * width, y0),
                    (x1 - .45 * width, y1), (x1, y1)],
                   [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    patch = PathPatch(path, facecolor="none", edgecolor=color,
                      linewidth=2.5, alpha=.88, zorder=2,
                      linestyle=(0, (5, 3)) if dashed else "solid")
    ax.add_patch(patch)
    return patch


def make_chart(terms, matrix, counts, output_dir: Path, dpi: int, full_labels: bool):
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
                 if f in available), "DejaVu Serif")
    plt.rcParams.update({"font.family": font, "font.size": FONT_SIZES["base"],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(25, 14), facecolor="white")
    # Reuse the former legend area and reduce the top/bottom margins.
    ax = fig.add_axes([.045, .03, .945, .84])
    ax.set_xlim(-1.1, 5.1)
    ax.set_ylim(10.3, .7)
    ax.set_axisbelow(True)
    ax.set_xticks(range(len(PERIODS)), PERIOD_LABELS, fontsize=FONT_SIZES["year"], fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=14)
    ax.set_yticks(range(1, 11), [f"#{r}" for r in range(1, 11)], fontsize=FONT_SIZES["rank"])
    ax.tick_params(axis="y", length=0, pad=9)
    ax.set_ylabel("Rank", fontsize=FONT_SIZES["axis_label"], labelpad=16, color="#555555")
    ax.grid(axis="y", color="#E8E8E8", linewidth=.8)
    for x in range(5):
        ax.axvline(x, color="#DDDDDD", linewidth=.75, zorder=0)
    for side in ["top", "right", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    colors_by_label = {}
    segments = 0
    gap_connections = []
    # Use stable, distinct colors; extend with tab20 if another input adds terms.
    colors = PALETTE + [matplotlib.colors.to_hex(c) for c in plt.get_cmap("tab20").colors]
    for i, term in enumerate(terms):
        ranks = matrix[i]
        color_label = LEGEND_LABELS.get(term, label_for(term, full_labels))
        # Aliases can give distinct original phrases the same displayed name.
        # Preserve shared colors without drawing a separate legend.
        color_key = " ".join(color_label.split()).casefold()
        if color_key not in colors_by_label:
            colors_by_label[color_key] = colors[len(colors_by_label) % len(colors)]
        color = colors_by_label[color_key]
        xs = np.flatnonzero(np.isfinite(ranks))
        # Join successive observations of the same original keyword. A jump
        # spans any number of missing periods, but never adds a rank or marker.
        for first, last in zip(xs, xs[1:]):
            first, last = int(first), int(last)
            gap = last - first > 1
            curve = add_curve(ax, first, ranks[first], ranks[last], color,
                              x1=last, dashed=gap)
            if gap:
                curve.set_gid(f"gap_curve_{i}_{first}_{last}")
                gap_connections.append({"term": term, "from_period": PERIODS[first],
                                        "to_period": PERIODS[last],
                                        "from_rank": int(ranks[first]),
                                        "to_rank": int(ranks[last]),
                                        "missing_periods": PERIODS[first + 1:last]})
            else:
                segments += 1
        ax.scatter(xs, ranks[xs], s=110, color=color, edgecolors="white",
                   linewidths=1.5, zorder=4)
        if np.isfinite(ranks[0]):
            ax.text(-.08, ranks[0], label_for(term, full_labels), color=color,
                    ha="right", va="center", fontsize=FONT_SIZES["keyword"], fontweight="bold")
        if np.isfinite(ranks[-1]):
            ax.text(4.08, ranks[-1], label_for(term, full_labels), color=color,
                    ha="left", va="center", fontsize=FONT_SIZES["keyword"], fontweight="bold")
        # Such series have no endpoint label above. Add their name at a true
        # observed point so middle-period keywords remain identifiable.
        if not np.isfinite(ranks[0]) and not np.isfinite(ranks[-1]):
            first_x = int(xs[0])
            text = ax.annotate(
                label_for(term, full_labels), xy=(first_x, ranks[first_x]),
                xytext=(11, 11), textcoords="offset points", ha="left", va="bottom",
                color=color, fontsize=FONT_SIZES["middle_keyword"], fontweight="bold", zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 1},
                arrowprops={"arrowstyle": "-", "color": color, "linewidth": .7})
            text.set_gid(f"middle_keyword_label_{i}")
    fig.text(.045, .97, "Annual TF-IDF Term Ranking Changes (Bump Chart)",
             fontsize=FONT_SIZES["title"], fontweight="bold", ha="left")
    fig.text(.045, .93, "Top 10 terms per period, ranked by mean document TF-IDF",
             fontsize=FONT_SIZES["subtitle"], color="#555555", ha="left")
    # Check visible text stays within the canvas before writing publication files.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in [*ax.texts, *fig.texts, *ax.get_xticklabels()]:
        box = text.get_window_extent(renderer)
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
            plt.close(fig)
            raise ValueError(f"Label exceeds canvas: {text.get_text()!r}; use shorter display labels")
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "svg", "pdf"]:
        fig.savefig(output_dir / f"annual_tfidf_bump_chart.{suffix}", dpi=dpi,
                    facecolor="white", bbox_inches="tight", pad_inches=.02)
    fig.savefig(output_dir / "preview.png", dpi=110, facecolor="white",
                bbox_inches="tight", pad_inches=.02)
    plt.close(fig)
    return segments, font, gap_connections


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Annual TF-IDF ranking workbook")
    parser.add_argument("--sheet", default="排名明细与方法")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--full-labels", action="store_true", help="Use original phrases instead of display abbreviations")
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    input_path = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    terms, matrix, counts, records = load_rankings(input_path, args.sheet)
    segments, font, gap_connections = make_chart(terms, matrix, counts, output_dir, args.dpi, args.full_labels)
    with (output_dir / "annual_tfidf_rank_matrix.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Original term", "Display label", *PERIODS])
        for term, row in zip(terms, matrix):
            writer.writerow([term, label_for(term, args.full_labels),
                             *[int(v) if np.isfinite(v) else "" for v in row]])
    audit = {"input": str(input_path), "sheet": args.sheet,
             "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
             "period_labels": dict(zip(PERIODS, PERIOD_LABELS)), "documents": counts,
             "terms": len(terms), "points": len(records), "adjacent_segments": segments,
             "gap_segments": len(gap_connections), "gap_connections": gap_connections,
             "font": font, "font_sizes": FONT_SIZES,
             "missing_rank": "blank; dashed re-entry links only, no imputed ranks or markers",
             "middle_only_terms": [term for term, row in zip(terms, matrix)
                                   if not np.isfinite(row[0]) and not np.isfinite(row[-1])],
             "source_ranks": records}
    (output_dir / "chart_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "terms": len(terms), "points": len(records),
                      "adjacent_segments": segments, "gap_segments": len(gap_connections),
                      "documents": counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
