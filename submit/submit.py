"""Check, package and encrypt an ONNX model for the competition.

    pip install -r scoring/requirements.txt
    python submit/submit.py --user YOUR_GITHUB_USERNAME --model 1 --onnx model.onnx --window 10
    python submit/submit.py --user YOUR_GITHUB_USERNAME --model 2 --onnx m2.onnx --window 20 \
        --layout BTC --channels Ay AVz Ax AVy_L2 AVy_R2 --name "Team Skid"

It first runs the same checks as the scorer (parameter count, input shape,
allowed channels) and prints your RMSE on the data/validationdata_*.csv runs, then writes
submissions/<user>/model<N>.sub. Commit that file to your fork and open a PR.

Use --check-only to run the checks without writing a submission.
"""
import argparse
import glob
import io
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scoring"))
import fb27crypto  # noqa: E402
import fb27eval  # noqa: E402


def main():
    comp = fb27eval.load_config(os.path.join(ROOT, "competition.yaml"))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user", required=True, help="your GitHub username")
    p.add_argument("--model", type=int, required=True, choices=sorted(comp["models"]))
    p.add_argument("--onnx", required=True)
    p.add_argument("--channels", nargs="+", help="input channels in model order (default: all Model 1 channels)")
    p.add_argument("--window", type=int, default=1)
    p.add_argument("--layout", default="flat", choices=list(fb27eval.LAYOUTS))
    p.add_argument("--name", default="")
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()

    channels = a.channels or comp["models"][1]["channels"]
    cfg = {"model": a.model, "channels": channels, "window": a.window, "layout": a.layout, "name": a.name}
    with open(a.onnx, "rb") as f:
        onnx_bytes = f.read()
    try:
        sub = fb27eval.check_submission_config(cfg, comp, a.model)
        params = fb27eval.check_model(onnx_bytes, comp)
        need = sub["channels"] + [comp["truth_column"], comp["speed_column"]]
        runs = [fb27eval.read_run_csv(p, need) for p in sorted(glob.glob(os.path.join(ROOT, "data", "validation*.csv")))]
        if not runs:
            sys.exit("No data/validation*.csv files found (if you cloned with git, run: git lfs pull)")
        rmse, n = fb27eval.evaluate(onnx_bytes, sub, runs, comp)
    except fb27eval.SubmissionError as exc:
        sys.exit(f"NOT VALID: {exc}")
    print(f"OK: {params:,} parameters (limit {comp['max_parameters']:,})")
    print(f"RMSE on the validation runs: {rmse:.3f} deg over {n:,} samples "
          "(the hidden test run is a lap of a different track, so expect a different number)")
    if a.check_only:
        return

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("model.onnx", onnx_bytes)
        zf.writestr("config.json", json.dumps(cfg))
    with open(os.path.join(ROOT, "submit", "public_key.pem"), "rb") as f:
        blob = fb27crypto.encrypt(buf.getvalue(), f.read())
    out_dir = os.path.join(ROOT, "submissions", a.user)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"model{a.model}.sub")
    with open(out, "wb") as f:
        f.write(blob)
    print(f"Wrote {os.path.relpath(out, ROOT)}. Commit it to your fork and open a pull request.")


if __name__ == "__main__":
    main()
