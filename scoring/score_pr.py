"""Score a submission pull request (run by .github/workflows/score.yml).

    python scoring/score_pr.py pr <number>     score one PR
    python scoring/score_pr.py sha <head-sha>  score the open PR whose head is this commit
    python scoring/score_pr.py rescore         re-score every submission on main
                                               (use after replacing the hidden data)

This runs trusted code from main only. It never checks out or runs code from the
pull request: it downloads the encrypted submission file through the GitHub API,
decrypts it, and runs the ONNX model with onnxruntime. Only the RMSE is reported.

Environment: GITHUB_TOKEN, GITHUB_REPOSITORY, SCORING_PRIVATE_KEY
"""
import datetime as dt
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fb27crypto  # noqa: E402
import fb27eval  # noqa: E402
import leaderboard  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://api.github.com"
REPO = os.environ.get("GITHUB_REPOSITORY", "")
FOOTER = "\n\n---\n_Scored automatically by the competition bot._"


# ---------------------------------------------------------------- GitHub helpers

def gh(method, path, body=None, raw=False):
    req = urllib.request.Request(API + path, method=method)
    req.add_header("Authorization", f"Bearer {os.environ['GITHUB_TOKEN']}")
    req.add_header("Accept", "application/vnd.github.raw" if raw else "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data, timeout=60) as resp:
        payload = resp.read()
    if raw:
        return payload
    return json.loads(payload) if payload else None


def comment(pr, text):
    gh("POST", f"/repos/{REPO}/issues/{pr}/comments", {"body": text + FOOTER})


def pr_files(pr):
    files, page = [], 1
    while True:
        batch = gh("GET", f"/repos/{REPO}/pulls/{pr}/files?per_page=100&page={page}")
        files += batch
        if len(batch) < 100:
            return files
        page += 1


# ---------------------------------------------------------------- shared

class KeySetupError(Exception):
    """The organizers' key setup is broken (not the competitor's fault)."""


def private_key():
    """Load the secret and check it is the partner of submit/public_key.pem.
    Only public information (key fingerprints) is ever printed."""
    from cryptography.hazmat.primitives import hashes, serialization

    key = os.environ.get("SCORING_PRIVATE_KEY", "").strip()
    if not key:
        raise KeySetupError("the SCORING_PRIVATE_KEY secret is not set")
    key = key.replace("\r\n", "\n")
    if "-----BEGIN" not in key:  # pasted without the BEGIN/END lines: add them back
        key = "-----BEGIN PRIVATE KEY-----\n" + key + "\n-----END PRIVATE KEY-----\n"
    key = key.encode()
    try:
        priv = serialization.load_pem_private_key(key, password=None)
    except Exception as exc:
        raise KeySetupError(f"the SCORING_PRIVATE_KEY secret is not a valid PEM private key "
                            f"({type(exc).__name__}; {len(key)} bytes; has BEGIN line: "
                            f"{key.startswith(b'-----BEGIN')}; has END line: "
                            f"{key.rstrip().endswith(b'-----')})") from None

    def fp(pub):
        der = pub.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        h = hashes.Hash(hashes.SHA256()); h.update(der)
        return h.finalize().hex()[:16]

    with open(os.path.join(ROOT, "submit", "public_key.pem"), "rb") as f:
        repo_pub = serialization.load_pem_public_key(f.read())
    if fp(priv.public_key()) != fp(repo_pub):
        raise KeySetupError(f"SCORING_PRIVATE_KEY (fingerprint {fp(priv.public_key())}) does not match "
                            f"submit/public_key.pem (fingerprint {fp(repo_pub)})")
    print(f"scoring key OK (fingerprint {fp(repo_pub)})")
    return key


class HiddenRuns:
    """Hidden runs per model: scoring/hidden/model<N>/*.enc, or, if that folder is
    empty, the shared scoring/hidden/*.enc. Decrypted lazily, once per model."""

    def __init__(self, priv):
        self.priv, self.cache = priv, {}

    def paths(self, model):
        base = os.path.join(ROOT, "scoring", "hidden")
        return (sorted(glob.glob(os.path.join(base, f"model{model}", "*.enc")))
                or sorted(glob.glob(os.path.join(base, "*.enc"))))

    def __getitem__(self, model):
        if model not in self.cache:
            paths = self.paths(model)
            if not paths:
                raise RuntimeError(f"no hidden test runs for model {model}")
            runs = []
            for p in paths:
                with open(p, "rb") as f:
                    runs.append(fb27eval.read_run_csv(fb27crypto.decrypt(f.read(), self.priv)))
            self.cache[model] = runs
        return self.cache[model]


def load_hidden_runs(priv):
    return HiddenRuns(priv)


def score_blob(blob, expected_model, comp, priv, runs):
    """Decrypt, validate and score one .sub file. Raises SubmissionError for competitor problems."""
    try:
        zip_bytes = fb27crypto.decrypt(blob, priv)
    except fb27crypto.DecryptError as exc:
        raise fb27eval.SubmissionError(str(exc))
    onnx_bytes, raw_cfg = fb27eval.unpack_bundle(zip_bytes, comp["max_file_mb"] * 2**20)
    sub = fb27eval.check_submission_config(raw_cfg, comp, expected_model)
    params = fb27eval.check_model(onnx_bytes, comp)
    rmse, n = fb27eval.evaluate(onnx_bytes, sub, runs[expected_model], comp)
    return sub, params, rmse


def results_path():
    return os.path.join(ROOT, "scores", "results.json")


def save_results(results):
    with open(results_path(), "w") as f:
        json.dump(results, f, indent=1)
        f.write("\n")


def git_commit_push(paths, message):
    subprocess.run(["git", "config", "user.name", "github-actions[bot]"], check=True, cwd=ROOT)
    subprocess.run(["git", "config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com"],
                   check=True, cwd=ROOT)
    subprocess.run(["git", "add", "--"] + paths, check=True, cwd=ROOT)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode == 0:
        return
    subprocess.run(["git", "commit", "-q", "-m", message], check=True, cwd=ROOT)
    subprocess.run(["git", "push", "-q", "origin", "HEAD:main"], check=True, cwd=ROOT)


# ---------------------------------------------------------------- score one PR

def score_pr(number):
    comp = fb27eval.load_config(os.path.join(ROOT, "competition.yaml"))
    tz = ZoneInfo(comp["timezone"])
    now = dt.datetime.now(tz)
    pr = gh("GET", f"/repos/{REPO}/pulls/{number}")
    if pr["state"] != "open":
        print("PR is not open; nothing to do")
        return 0
    user = pr["user"]["login"]
    head_repo = (pr["head"].get("repo") or {}).get("full_name")
    head_sha = pr["head"]["sha"]

    # 1. The PR may only add/modify submissions/<author>/model<N>.sub
    pattern = re.compile(r"^submissions/([^/]+)/model(\d)\.sub$")
    problems, subs = [], []
    for f in pr_files(number):
        m = pattern.match(f["filename"])
        if not m:
            problems.append(f"`{f['filename']}`: a submission PR may only contain "
                            f"`submissions/{user}/model1.sub` and/or `submissions/{user}/model2.sub`")
        elif m.group(1).lower() != user.lower():
            problems.append(f"`{f['filename']}`: you can only submit into your own folder, `submissions/{user}/`")
        elif int(m.group(2)) not in comp["models"]:
            problems.append(f"`{f['filename']}`: there is no model {m.group(2)}")
        elif f["status"] not in ("added", "modified"):
            problems.append(f"`{f['filename']}`: file was {f['status']}; only adding or replacing a file is allowed")
        else:
            subs.append((f["filename"], int(m.group(2))))
    if problems or not subs:
        comment(number, "### ❌ Submission not scored\n\n" + "\n".join(f"- {p}" for p in problems or
                ["no submission file found"]) + "\n\nFix the PR and push again; it will be re-checked.")
        return 1
    if not head_repo:
        comment(number, "### ❌ Submission not scored\n\nThe fork this PR came from was deleted.")
        return 1

    results = leaderboard.load_results()
    try:
        priv = private_key()
    except KeySetupError as exc:
        print(f"KEY SETUP PROBLEM: {exc}")
        comment(number, "### ⚠️ Submission not scored yet\n\nThe scoring bot's key setup has a problem on the "
                        "organizers' side. This did not count toward your daily limit; the organizers will re-run it."
                        f"\n\n<details><summary>For organizers</summary>\n\n{exc}\n</details>")
        return 1
    runs = load_hidden_runs(priv)
    report, new_entries, committed = [], [], []
    ok = True
    for path, model in sorted(subs, key=lambda s: s[1]):
        mcfg = comp["models"][model]
        deadline = dt.datetime.fromisoformat(mcfg["deadline"])
        if now > deadline:
            report.append(f"**Model {model}:** ❌ the deadline ({mcfg['deadline']}) has passed.")
            ok = False
            continue
        today = [r for r in results if not r.get("reference")
                 and r["user"].lower() == user.lower() and r["model"] == model
                 and dt.datetime.fromisoformat(r["time"]).astimezone(tz).date() == now.date()]
        if len(today) >= comp["submissions_per_day"]:
            report.append(f"**Model {model}:** ⏳ you already have {len(today)} scored submission(s) today "
                          f"(limit {comp['submissions_per_day']} per day, {comp['timezone']} time). "
                          "Push again (or close and reopen this PR) after midnight.")
            ok = False
            continue
        try:
            blob = gh("GET", f"/repos/{head_repo}/contents/{path}?ref={head_sha}", raw=True)
            sub, params, rmse = score_blob(blob, model, comp, priv, runs)
        except fb27eval.SubmissionError as exc:
            report.append(f"**Model {model}:** ❌ {exc}\n\n  This did not count toward your daily limit.")
            ok = False
            continue
        except Exception as exc:  # scorer/data problem: don't print details, they could involve hidden data
            print(f"internal error scoring model {model}: {type(exc).__name__}")
            report.append(f"**Model {model}:** ⚠️ internal scoring error. The organizers have been "
                          "notified by the failed workflow run; this did not count toward your daily limit.")
            ok = False
            continue
        entry = {"user": user, "name": sub["name"], "model": model, "rmse": round(rmse, 4),
                 "params": params, "window": sub["window"], "time": now.isoformat(timespec="seconds"),
                 "pr": number, "sha256": hashlib.sha256(blob).hexdigest()}
        new_entries.append(entry)
        os.makedirs(os.path.join(ROOT, os.path.dirname(path)), exist_ok=True)
        with open(os.path.join(ROOT, path), "wb") as f:
            f.write(blob)
        committed.append(path)
        report.append(None)  # filled in after ranking

    if new_entries:
        results += new_entries
        save_results(results)
        leaderboard.write_readme(results, comp)
        git_commit_push(committed + ["scores/results.json", "README.md"],
                        f"Score submission from @{user} (PR #{number})")
        tables, totals, _ = leaderboard.standings(results, comp)
        it = iter(new_entries)
        for i, line in enumerate(report):
            if line is None:
                e = next(it)
                rows = tables[e["model"]]
                rank = next(k for k, r in enumerate(rows, 1) if r["user"] == user)
                pts = rows[rank - 1]["points"]
                report[i] = (f"**Model {e['model']}:** ✅ RMSE **{e['rmse']:.3f}°** on the hidden test run · "
                             f"{e['params']:,} parameters · currently **#{rank} of {len(rows)}** "
                             f"({pts:.2f} of {comp['models'][e['model']]['points']} points)")

    title = "### ✅ Submission scored" if ok else "### Submission results"
    body = title + "\n\n" + "\n\n".join(report)
    if new_entries:
        body += ("\n\nYour scored file has been saved to `main` and the leaderboard in the README is updated. "
                 "Your **latest** scored submission is the one that counts. This PR is now closed; "
                 "open a new one (or push to this branch and reopen it) to submit again.")
    comment(number, body)
    if new_entries:
        gh("PATCH", f"/repos/{REPO}/pulls/{number}", {"state": "closed"})
    return 0 if ok else 1


def score_sha(sha):
    """Find the open PR whose head commit is `sha` (works for fork PRs, where the
    workflow_run payload has no PR number) and score it."""
    page = 1
    while True:
        pulls = gh("GET", f"/repos/{REPO}/pulls?state=open&per_page=100&page={page}")
        for p in pulls:
            if p["head"]["sha"] == sha:
                return score_pr(p["number"])
        if len(pulls) < 100:
            print(f"no open PR has head {sha}; it may have been updated or closed since")
            return 0
        page += 1


# ---------------------------------------------------------------- re-score everything

def rescore():
    comp = fb27eval.load_config(os.path.join(ROOT, "competition.yaml"))
    priv = private_key()
    runs = load_hidden_runs(priv)
    old = leaderboard.load_results()
    new = []
    for r in old:
        path = os.path.join(ROOT, "submissions", r["user"], f"model{r['model']}.sub")
        if not os.path.exists(path):
            print(f"skip {r['user']} model {r['model']}: file missing")
            continue
        with open(path, "rb") as f:
            blob = f.read()
        if hashlib.sha256(blob).hexdigest() != r.get("sha256"):
            continue  # an older submission whose file was replaced; keep only rows we can re-run
        try:
            sub, params, rmse = score_blob(blob, r["model"], comp, priv, runs)
        except fb27eval.SubmissionError as exc:
            print(f"{r['user']} model {r['model']}: now fails: {exc}")
            continue
        new.append(dict(r, rmse=round(rmse, 4), params=params))
        print(f"{r['user']} model {r['model']}: {r['rmse']} -> {rmse:.4f}")
    save_results(new)
    leaderboard.write_readme(new, comp)
    git_commit_push(["scores/results.json", "README.md"], "Re-score all submissions")
    return 0


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "pr":
            sys.exit(score_pr(int(sys.argv[2])))
        if len(sys.argv) == 3 and sys.argv[1] == "sha" and re.fullmatch(r"[0-9a-f]{40}", sys.argv[2]):
            sys.exit(score_sha(sys.argv[2]))
        if len(sys.argv) == 2 and sys.argv[1] == "rescore":
            sys.exit(rescore())
        sys.exit(__doc__)
    except urllib.error.HTTPError as exc:
        print(f"GitHub API error {exc.code} on {exc.url}")
        sys.exit(2)
