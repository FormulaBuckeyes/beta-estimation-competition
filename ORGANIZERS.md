# Organizer notes

Competitors don't need anything in this file.

* **Competitors never need Python.** The only Python in this repo is the scoring bot in `scoring/`, which runs on
  GitHub's servers (they have no MATLAB license). Nobody installs or runs it.
* **Settings live in [`competition.yaml`](competition.yaml)**: deadlines, points, allowed channels, limits.
* **Scoring** happens in two steps. [`submission.yml`](.github/workflows/submission.yml) runs on each PR with no
  secrets. When it finishes, [`score.yml`](.github/workflows/score.yml) starts through `workflow_run`. That always
  runs the trusted copy on `main` (which holds the secret) and never runs code from a PR. (GitHub blocks
  `pull_request_target` on public repos by default, so it isn't used.) To score a PR by hand, go to
  Actions → *Score submission* → *Run workflow*, choose `pr` and enter the number.
* If a competitor's PR shows "approval required" under Actions, click **Approve and run** (GitHub asks for this
  for some first-time contributors).
* **Secret:** the workflow needs the repo secret `SCORING_PRIVATE_KEY` (Settings → Secrets and variables → Actions).
  It's the private half of `submit/public_key.pem`. Make the pair with `make_keys` (MATLAB, from `scoring/`),
  paste the private key into the secret, commit the public key, then delete the
  private key file. Never commit it. If it ever leaks, make a new pair, re-encrypt the hidden runs, and ask
  everyone to resubmit.
* **Hidden test runs** go in `scoring/hidden/model1/` and `scoring/hidden/model2/` as encrypted files only:
  `fb27_encrypt("run.csv", "../scoring/hidden/model1/run.csv.enc")` in MATLAB (from `submit/`). Never commit the plain CSV
  (`.gitattributes` would put it in LFS, publicly downloadable). If a model's folder has several runs, they are
  scored together. A model with an empty folder falls back to any `.enc` directly in `scoring/hidden/`.
* **After changing the hidden data,** go to Actions → *Score submission* → *Run workflow* → `rescore`.
* The workflow needs read/write permission for `GITHUB_TOKEN`
  (Settings → Actions → General → Workflow permissions), or the explicit permissions in the workflow must be allowed by the org.
