"""Build the leaderboard from scores/results.json and write it into README.md.

    python scoring/leaderboard.py

Each person's LATEST scored submission for each model counts.
Points = model points x (best RMSE / your RMSE).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fb27eval  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
START, END = "<!-- LEADERBOARD:START -->", "<!-- LEADERBOARD:END -->"


def load_results():
    path = os.path.join(ROOT, "scores", "results.json")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def standings(results, comp):
    """{model: [row, ...] sorted best first}, {user: total points}"""
    latest = {}
    for r in results:  # results are appended in time order
        if r.get("reference"):
            continue  # reference rows (e.g. the starter baseline) are shown but never ranked
        latest[(r["user"], r["model"])] = r
    tables, totals, names = {}, {}, {}
    for model, mcfg in sorted(comp["models"].items()):
        rows = [r for (u, m), r in latest.items() if m == model]
        if rows:
            best = min(r["rmse"] for r in rows)
            rows = [dict(r, points=mcfg["points"] * best / r["rmse"]) for r in rows]
        rows.sort(key=lambda r: r["rmse"])
        tables[model] = rows
        for r in rows:
            totals[r["user"]] = totals.get(r["user"], 0.0) + r["points"]
            if r.get("name"):
                names[r["user"]] = r["name"]
    return tables, totals, names


def who(user, names):
    n = names.get(user)
    return f"{n} (@{user})" if n and n != user else f"@{user}"


def render(results, comp):
    tables, totals, names = standings(results, comp)
    refs = {}
    for r in results:
        if r.get("reference"):
            refs.setdefault(r["model"], []).append(r)
    max_pts = sum(m["points"] for m in comp["models"].values())
    out = []
    out.append(f"### Overall model points (out of {max_pts}; the presentation is scored separately)\n")
    if totals:
        out.append("| Rank | Competitor | " + " | ".join(f"Model {m}" for m in sorted(tables)) + " | Total |")
        out.append("|---:|---|" + "---:|" * len(tables) + "---:|")
        by_user = {m: {r["user"]: r["points"] for r in rows} for m, rows in tables.items()}
        for i, (u, tot) in enumerate(sorted(totals.items(), key=lambda kv: -kv[1]), 1):
            cells = [f"{by_user[m][u]:.2f}" if u in by_user[m] else "–" for m in sorted(tables)]
            out.append(f"| {i} | {who(u, names)} | " + " | ".join(cells) + f" | **{tot:.2f}** |")
    else:
        out.append("_No submissions scored yet._")
    for model, rows in sorted(tables.items()):
        mcfg = comp["models"][model]
        out.append(f"\n### Model {model} ({mcfg['points']} points, closes {mcfg['deadline'][:10]})\n")
        if not rows and not refs.get(model):
            out.append("_No submissions scored yet._")
            continue
        out.append("| Rank | Competitor | RMSE (deg) | Points | Parameters | Window | Submitted |")
        out.append("|---:|---|---:|---:|---:|---:|---|")
        for r in refs.get(model, []):
            out.append(f"| – | *{r['name']}* (bar to beat) | {r['rmse']:.3f} | – | {r['params']:,} | {r['window']} | – |")
        for i, r in enumerate(rows, 1):
            out.append(f"| {i} | {who(r['user'], names)} | {r['rmse']:.3f} | {r['points']:.2f} | "
                       f"{r['params']:,} | {r['window']} | {r['time'][:16].replace('T', ' ')} |")
    return "\n".join(out)


def write_readme(results, comp):
    path = os.path.join(ROOT, "README.md")
    with open(path) as f:
        text = f.read()
    a, b = text.index(START) + len(START), text.index(END)
    new = text[:a] + "\n" + render(results, comp) + "\n" + text[b:]
    with open(path, "w") as f:
        f.write(new)


if __name__ == "__main__":
    comp = fb27eval.load_config(os.path.join(ROOT, "competition.yaml"))
    write_readme(load_results(), comp)
    print("README leaderboard updated")
