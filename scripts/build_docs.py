"""Build docs/index.html and docs/measured.json from the recorded runs.

--check rebuilds into memory and fails if the published page has drifted from the data.

WHAT IS DELIBERATELY NOT PUBLISHED: nothing about the other work sharing the card. The contention
figures are published as NUMBERS (how much energy the estimators disagreed by, how many attempts
began contended) because they bound what the results mean, but nothing identifies what else was
running. That is somebody else's business and it is not needed to read the table.
"""
from __future__ import annotations

import html
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from joulebox import analyse, tasks

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import measure as measure_mod

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

CSS = """
:root{--bg:#fbfbf9;--fg:#1b1b18;--dim:#6b6b62;--line:#e0e0d8;--good:#2f6b3f;--warn:#8a5a12}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--fg);font:16px/1.55 -apple-system,BlinkMacSystemFont,
"Segoe UI",Roboto,sans-serif;margin:0;padding:2.5rem 1.25rem 5rem}
main{max-width:62rem;margin:0 auto}
h1{font-size:1.85rem;margin:0 0 .35rem;letter-spacing:-.02em}
h2{font-size:1.15rem;margin:2.75rem 0 .6rem}
p.lede{color:var(--dim);margin:0 0 2rem;max-width:46rem}
p{max-width:46rem}
table{border-collapse:collapse;width:100%;font-size:.9rem;margin:.5rem 0 1rem}
th,td{text-align:right;padding:.42rem .55rem;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--dim);font-weight:600;font-size:.78rem;text-transform:uppercase;letter-spacing:.04em}
td{font-variant-numeric:tabular-nums}
tr.best td{font-weight:700;color:var(--good)}
.bar{display:inline-block;height:.55rem;background:var(--good);border-radius:1px;
vertical-align:middle}
.note{color:var(--dim);font-size:.85rem;max-width:46rem}
code{background:#efefe8;padding:.1rem .3rem;border-radius:3px;font-size:.86em}
.wrap{overflow-x:auto}
@media (prefers-color-scheme:dark){
:root{--bg:#16160f;--fg:#e8e8de;--dim:#9a9a8c;--line:#33332a;--good:#7fc08d;--warn:#d8a94a}
code{background:#26261d}
}
"""


def measured() -> dict:
    runs = analyse.load_runs()
    board = analyse.leaderboard(runs)
    sizes = measure_mod.sizes()
    return {
        "leaderboard": board["ranked"],
        "undefined": board["undefined"],
        "key": board["key"],
        "question": analyse.biggest_model_question(runs, sizes),
        "sizes": sizes,
        "conditions": {
            run["model"]: {
                "attempts": len(run["attempts"]),
                "contended_starts": sum(1 for a in run["attempts"]
                                        if not a.get("quiet_start", True)),
                "thin_windows": sum(1 for a in run["attempts"] if a.get("thin")),
                "idle_watts": round(analyse.idle_watts(run), 2),
                "power_percentiles": run.get("power_percentiles", {}),
                "sensor_period_ms": run.get("sensor", {}).get("period_ms"),
            } for run in runs
        },
        "tasks": len(tasks.TASKS),
        "categories": {name: len(group) for name, group in tasks.by_category().items()},
    }


def page(data: dict) -> str:
    board = data["leaderboard"]
    question = data["question"]
    best = board[0]["joules_per_correct_net"] if board else 1

    rows = []
    for row in board:
        cls = " class=\"best\"" if row is board[0] else ""
        width = round((best / row["joules_per_correct_net"]) * 150) if row["joules_per_correct_net"] else 0
        rows.append(
            f"<tr{cls}><td>{html.escape(row['model'])}</td>"
            f"<td>{data['sizes'].get(row['model'], 0) / 1e9:.1f} GB</td>"
            f"<td>{row['correct']}/{row['tasks']}</td>"
            f"<td>{row['accuracy']:.0%}</td>"
            f"<td>{row['net_joules']:,.0f}</td>"
            f"<td>{row['gross_joules']:,.0f}</td>"
            f"<td><b>{row['joules_per_correct_net']:,.1f}</b></td>"
            f"<td><span class=\"bar\" style=\"width:{width}px\"></span></td></tr>")

    verdict = (f"The biggest model here is <code>{html.escape(question['biggest'])}</code> and the "
               f"most efficient per correct answer is "
               f"<code>{html.escape(question['most_efficient'])}</code>.") if question.get(
        "answerable") else "Not enough models produced a defined figure to answer the question."
    if question.get("answerable") and not question["biggest_is_most_efficient"]:
        verdict += (f" The biggest costs <b>{question['ratio_biggest_to_best']}&times;</b> as many "
                    f"joules per problem solved.")
    elif question.get("answerable"):
        verdict += " The biggest model is also the most efficient, which is the less expected result."

    conditions = "".join(
        f"<tr><td>{html.escape(model)}</td><td>{c['attempts']}</td>"
        f"<td>{c['contended_starts']}</td><td>{c['thin_windows']}</td>"
        f"<td>{c['idle_watts']:.1f} W</td>"
        f"<td>{c['power_percentiles'].get('p5', 0):.1f} W</td>"
        f"<td>{c['power_percentiles'].get('p100', 0):.0f} W</td></tr>"
        for model, c in sorted(data["conditions"].items()))

    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>joulebox</title><style>", CSS, "</style></head><body><main>",
        "<h1>joules per correct answer</h1>",
        '<p class="lede">What it costs in energy for a local model to solve a problem, rather than '
        'how fast it answers. Power sampled at 100&nbsp;ms and integrated over the device\'s own '
        f'timestamps, across {data["tasks"]} mechanically graded tasks.</p>',
        f"<p>{verdict}</p>",
        '<div class="wrap"><table><thead><tr><th>model</th><th>size</th><th>correct</th>'
        '<th>accuracy</th><th>net J</th><th>gross J</th><th>J / correct</th><th></th></tr>'
        "</thead><tbody>", "".join(rows), "</tbody></table></div>",
        '<p class="note">NET subtracts the measured idle draw over the same span, so it is what '
        'the work cost. GROSS is the whole integral, which is what the socket paid. The ranking '
        'uses net.</p>',
    ]
    if data["undefined"]:
        parts.append('<p class="note">Undefined, and left out of the ranking rather than placed '
                     'last: ' + ", ".join(f"<code>{html.escape(r['model'])}</code>"
                                          for r in data["undefined"])
                     + " answered nothing correctly, so joules per correct answer has no value.</p>")

    parts += [
        "<h2>The conditions these were taken in</h2>",
        "<p>The card was shared with other work throughout. Interference can only ADD power to a "
        "window, so each task is scored on its minimum across repeats and the gap to the mean is "
        "published as contention. These are the numbers that bound what the table above means.</p>",
        '<div class="wrap"><table><thead><tr><th>model</th><th>attempts</th>'
        '<th>began contended</th><th>thin windows</th><th>idle floor</th><th>p5</th>'
        "<th>peak</th></tr></thead><tbody>", conditions, "</tbody></table></div>",
        '<p class="note">A thin window is one integrated over fewer than six samples. At 100 ms '
        'and a sensor that updates every 89 ms, an answer that takes a fifth of a second is '
        'measured over a window up to two sampling periods longer than it took, which overstates '
        'the energy of fast answers. That biases against small models, so a small model winning '
        'is a conservative result.</p>',
        '<p class="note"><a href="measured.json">measured.json</a> &middot; '
        '<a href="https://github.com/JesseRWeigel/joulebox">source</a></p>',
        "</main></body></html>",
    ]
    return "".join(parts)


def main() -> int:
    data = measured()
    page_text = page(data)
    json_text = json.dumps(data, indent=1, sort_keys=True, default=str)
    if "--check" in sys.argv:
        problems = []
        for name, wanted in (("index.html", page_text), ("measured.json", json_text)):
            path = DOCS / name
            if not path.exists():
                problems.append(f"{name} does not exist")
            elif path.read_text() != wanted:
                problems.append(f"{name} does not match the recorded runs")
        for line in problems:
            print(f"FAIL {line}")
        if problems:
            return 1
        print(f"   the page matches the recorded runs exactly "
              f"({len(data['leaderboard'])} ranked, {len(data['undefined'])} undefined)")
        return 0
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(page_text)
    (DOCS / "measured.json").write_text(json_text)
    print(f"wrote docs/index.html ({len(page_text)} chars) and docs/measured.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
