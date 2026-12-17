"""Evaluate an ONNX model on the validation runs and write an HTML report with plots.

    pip install --user matplotlib -r scoring/requirements.txt
    python tools/evaluate_model.py --onnx starter/model1.onnx --model 1 --window 10

Use the same --model / --window / --layout / --channels you will pass to submit.
It runs the model exactly the way the scoring bot does (same code, same rules) on every
data/validationdata_*.csv file, then writes reports/<onnx name>/report.html.
Open that file in a web browser.

The report shows:
  * RMSE per validation run, and overall (what the bot would compute on these runs)
  * predicted vs true beta over time for every run, with the error underneath
  * RMSE broken down by lateral acceleration, speed, steering rate and true |beta|,
    so you can see WHERE the model is weak (e.g. only at the limit, or only at low speed)
  * predicted vs true scatter
"""
import argparse
import base64
import datetime as dt
import glob
import html
import io
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scoring"))
import fb27eval  # noqa: E402

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("This script needs matplotlib: pip install --user matplotlib")

HZ = 500.0
TRUE_C, PRED_C, ERR_C = "#222222", "#1f6fd1", "#d1491f"


def fig_to_img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def wrap(e):
    return (e + 180.0) % 360.0 - 180.0


def binned_rmse(x, err, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        out.append((lo, hi, int(m.sum()), float(np.sqrt(np.mean(err[m] ** 2))) if m.sum() >= 50 else np.nan))
    return out


def bar_panel(ax, bins, xlabel, overall):
    centers = [(lo + hi) / 2 for lo, hi, _, _ in bins]
    widths = [(hi - lo) * 0.85 for lo, hi, _, _ in bins]
    vals = [r for *_, r in bins]
    ax.bar(centers, [0 if np.isnan(v) else v for v in vals], width=widths, color=PRED_C)
    for c, (_, _, n, r) in zip(centers, bins):
        if np.isnan(r):
            ax.text(c, 0, "few\nsamples", ha="center", va="bottom", fontsize=7, color="#888")
    ax.axhline(overall, color=ERR_C, lw=1, ls="--", label=f"overall {overall:.2f}°")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("RMSE (deg)")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    comp = fb27eval.load_config(os.path.join(ROOT, "competition.yaml"))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True)
    p.add_argument("--model", type=int, default=1, choices=sorted(comp["models"]))
    p.add_argument("--channels", nargs="+", help="input channels in model order (default: the Model 1 channels)")
    p.add_argument("--window", type=int, default=1)
    p.add_argument("--layout", default="flat", choices=list(fb27eval.LAYOUTS))
    p.add_argument("--data", default=os.path.join(ROOT, "data", "validation*.csv"),
                   help="glob of runs to evaluate (default: data/validation*.csv)")
    p.add_argument("--out", help="output folder (default: reports/<onnx name>)")
    a = p.parse_args()

    cfg = {"model": a.model, "channels": a.channels or comp["models"][1]["channels"],
           "window": a.window, "layout": a.layout}
    with open(a.onnx, "rb") as f:
        onnx_bytes = f.read()
    try:
        sub = fb27eval.check_submission_config(cfg, comp, a.model)
        params = fb27eval.check_model(onnx_bytes, comp)
        runner = fb27eval.Runner(onnx_bytes, sub)
    except fb27eval.SubmissionError as exc:
        sys.exit(f"NOT VALID (the bot would reject this): {exc}")

    paths = sorted(glob.glob(a.data))
    if not paths:
        sys.exit(f"No files match {a.data} (if you cloned with git, run: git lfs pull)")
    need = sorted(set(sub["channels"]) | {"Time", "Beta", "Vx", "Ay", "Steer_SW"})

    runs = []
    for path in paths:
        name = os.path.basename(path).replace("validationdata_", "").replace(".csv", "")
        print(f"running {name} ...")
        r = fb27eval.read_run_csv(path, need)
        X = np.nan_to_num(np.stack([r[c] for c in sub["channels"]], axis=1))
        pred = runner.predict(X)
        err = wrap(pred - r["Beta"])
        mask = np.isfinite(r["Beta"]) & (r["Vx"] >= comp["min_speed"])
        runs.append(dict(name=name, t=r["Time"], beta=r["Beta"], pred=pred, err=err, mask=mask,
                         ay=r["Ay"], vx=r["Vx"], steer_rate=np.gradient(r["Steer_SW"]) * HZ))

    allerr = np.concatenate([r["err"][r["mask"]] for r in runs])
    overall = float(np.sqrt(np.mean(allerr ** 2)))
    for r in runs:
        e = r["err"][r["mask"]]
        r["rmse"] = float(np.sqrt(np.mean(e ** 2)))
        r["mae"] = float(np.mean(np.abs(e)))
        r["max"] = float(np.max(np.abs(e)))
        r["bias"] = float(np.mean(e))
        r["n"] = int(r["mask"].sum())
        r["share"] = float(np.sum(e ** 2) / np.sum(allerr ** 2))

    out = a.out or os.path.join(ROOT, "reports", os.path.splitext(os.path.basename(a.onnx))[0])
    os.makedirs(out, exist_ok=True)
    parts = []

    # ---- summary table
    rows = "".join(
        f"<tr><td>{html.escape(r['name'])}</td><td>{r['rmse']:.3f}</td><td>{r['mae']:.3f}</td>"
        f"<td>{r['bias']:+.3f}</td><td>{r['max']:.2f}</td><td>{100 * r['share']:.0f}%</td><td>{r['n']:,}</td></tr>"
        for r in sorted(runs, key=lambda r: -r["rmse"]))
    parts.append(f"""
<h2>Summary</h2>
<p><b>Overall RMSE on the validation runs: {overall:.3f}°</b> &nbsp;·&nbsp; {params:,} parameters
(limit {comp['max_parameters']:,}) &nbsp;·&nbsp; window {sub['window']} samples ({sub['window'] / HZ * 1000:.0f} ms)
&nbsp;·&nbsp; inputs: {html.escape(', '.join(sub['channels']))}</p>
<p class="note">Only samples with Vx ≥ {comp['min_speed']} km/h count, and errors are wrapped to ±180°, exactly like the
scoring bot. The hidden test run is a different track, so your leaderboard number will differ.</p>
<table><tr><th>Run (worst first)</th><th>RMSE (°)</th><th>Mean |error| (°)</th><th>Bias (°)</th>
<th>Max |error| (°)</th><th>Share of total squared error</th><th>Samples</th></tr>{rows}</table>
<p class="note"><b>Bias</b> = average of (predicted − true). A large bias means the model is consistently
off in one direction on that run. <b>Share</b> shows which runs dominate your overall error.</p>""")

    # ---- where is the model weak
    ay = np.abs(np.concatenate([r["ay"][r["mask"]] for r in runs]))
    vx = np.concatenate([r["vx"][r["mask"]] for r in runs])
    sr = np.abs(np.concatenate([r["steer_rate"][r["mask"]] for r in runs]))
    tb = np.abs(np.concatenate([r["beta"][r["mask"]] for r in runs]))
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    bar_panel(axs[0, 0], binned_rmse(ay, allerr, np.array([0, .25, .5, .75, 1, 1.25, 1.5, 2.0])),
              "|lateral accel| (g)", overall)
    bar_panel(axs[0, 1], binned_rmse(vx, allerr, np.array([comp["min_speed"], 30, 50, 70, 90, 110, 140])),
              "speed Vx (km/h)", overall)
    bar_panel(axs[1, 0], binned_rmse(sr, allerr, np.array([0, 20, 50, 100, 200, 400, 1000, 5000])),
              "|steering wheel rate| (deg/s)", overall)
    axs[1, 0].set_xscale("symlog", linthresh=50)
    bar_panel(axs[1, 1], binned_rmse(tb, allerr, np.array([0, 1, 2, 4, 6, 10, 20, 45, 180])),
              "true |β| (deg)", overall)
    axs[1, 1].set_xscale("symlog", linthresh=5)
    fig.suptitle("RMSE by driving condition (all validation runs together)", y=1.0)
    fig.tight_layout()
    parts.append("<h2>Where is the model weak?</h2>"
                 "<p class='note'>Each bar is the RMSE of only the samples in that range. Bars well above the dashed "
                 "line show conditions your model handles badly, e.g. high lateral g (near the grip limit), fast "
                 "steering (transients), or large slip angles.</p>" + fig_to_img(fig))

    # ---- scatter
    tball = np.concatenate([r["beta"][r["mask"]] for r in runs])
    pball = tball + allerr
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    step = max(1, len(tball) // 20000)
    ax.scatter(tball[::step], pball[::step], s=2, alpha=0.3, color=PRED_C, rasterized=True)
    lim = np.percentile(np.abs(np.concatenate([tball, pball])), 99.5) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color=TRUE_C, lw=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("true β (deg)"); ax.set_ylabel("predicted β (deg)")
    ax.set_title("Predicted vs true (perfect = on the line)")
    ax.spines[["top", "right"]].set_visible(False)
    parts.append("<h2>Predicted vs true</h2><p class='note'>Points below the line at large |β| mean the model "
                 "underestimates big slip angles (common: it rarely saw them in training).</p>" + fig_to_img(fig))

    # ---- time histories
    parts.append("<h2>Every run over time</h2><p class='note'>Grey shading = Vx below the scoring threshold "
                 "(not scored).</p>")
    for r in sorted(runs, key=lambda r: -r["rmse"]):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        a1.plot(r["t"], r["beta"], color=TRUE_C, lw=1.2, label="true β")
        a1.plot(r["t"], r["pred"], color=PRED_C, lw=1, label="predicted β")
        a2.plot(r["t"], r["err"], color=ERR_C, lw=0.8)
        a2.axhline(0, color="#999", lw=0.6)
        for ax in (a1, a2):
            slow = ~r["mask"]
            if slow.any():
                ax.fill_between(r["t"], 0, 1, where=slow, transform=ax.get_xaxis_transform(), color="#ddd", lw=0)
            ax.spines[["top", "right"]].set_visible(False)
        a1.set_ylabel("β (deg)"); a1.legend(fontsize=8, frameon=False, loc="upper right")
        a1.set_title(f"{r['name']}: RMSE {r['rmse']:.2f}°")
        a2.set_ylabel("error (deg)"); a2.set_xlabel("time (s)")
        fig.tight_layout()
        parts.append(fig_to_img(fig))

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Model report: {html.escape(os.path.basename(a.onnx))}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1150px;margin:24px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #ccc;padding:4px 10px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}th{{background:#f3f3f3}}.note{{color:#555;font-size:14px}}
img{{max-width:100%;margin:8px 0}}</style></head><body>
<h1>Model report: {html.escape(os.path.basename(a.onnx))}</h1>
<p class="note">Generated {dt.datetime.now():%Y-%m-%d %H:%M} by tools/evaluate_model.py</p>
{''.join(parts)}</body></html>"""
    path = os.path.join(out, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"\nOverall RMSE on validation runs: {overall:.3f} deg")
    for r in sorted(runs, key=lambda r: -r["rmse"]):
        print(f"  {r['name']:35s} RMSE {r['rmse']:7.3f}  bias {r['bias']:+7.3f}  max {r['max']:7.2f}")
    print(f"\nReport: {path}  (open it in a web browser)")


if __name__ == "__main__":
    main()
