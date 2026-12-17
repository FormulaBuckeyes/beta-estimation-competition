# FB27 Beta Estimation Competition

Train a small neural network that estimates **vehicle body slip angle (β)** from the car's own sensors.
The best models will be candidates to run on the FB27 VCU, and the results feed into our 2027 business
presentation.


## Dates and points

| | Inputs allowed | Deadline (11:59 PM Eastern) | Points |
|---|---|---|---:|
| **Model 1** | `Ay` (lat accel), `Steer_SW` (steering wheel angle), `AVz` (yaw rate), `AVy_L1`, `AVy_R1` (front wheel speeds) | **Dec 30, 2026** | 15 |
| **Model 2** | Any car sensor in the [Model 2 list](competition.yaml) | **Jan 10, 2027** | 35 |

Model 1 results are final on Dec 31. The leaderboard below updates automatically whenever a submission is scored.

## Scoring

Every model is run on a **hidden test run**: a random track layout with **much lower grip** than the training data.

```
RMSE   = sqrt( mean( (β_predicted − β_true)² ) )      in degrees, over every sample where Vx ≥ 10.8 km/h (3 m/s)
Points = P × (best RMSE / your RMSE)                  P = 15 for Model 1, 35 for Model 2
```

The error is wrapped to ±180°, so 179° vs −179° counts as 2°, not 358°.
The best model gets the full points. A model with twice the best error gets half.
Your **latest** scored submission for each model is the one that counts.

## Rules (checked automatically)

1. **At most 10,000 parameters.** Every floating-point number stored in the model counts, including normalization constants.
2. **Only car sensors as inputs.** The scorer only passes the channels allowed for that model. CarSim ground-truth states (β, Vx, Vy...) are never available to your model.
3. **No look-ahead.** For the prediction at time *t*, the scorer passes only samples up to *t*. You choose how much history you want (`window`, up to 500 samples).
4. **One scored submission per model per day** (Eastern time). Submissions that fail the checks don't count.
5. **ONNX format.** It's what lets us score fairly, keep your model private, and bring it back into Simulink. MATLAB, PyTorch, TensorFlow etc. can all export it.
6. Be a good teammate: don't try to break or game the scorer. Report bugs to the organizers instead.

## How to take part

### 1. Get the repo
Click **Fork** (top right) to make your own copy, then clone it. The data files are stored with
[Git LFS](https://git-lfs.com), so install it first (`git lfs install`), or download the CSVs one at a time
from the `data/` folder on GitHub. **Downloading the repo as a ZIP does not include the data**, only small
pointer files.

**Please download the data only once.** Our org has a small monthly Git LFS download allowance (about 600 MB per
full download). Keep your clone and use **Sync fork** + `git pull` to get updates instead of re-cloning. To
make a fresh clone without re-downloading the data, use `GIT_LFS_SKIP_SMUDGE=1 git clone ...` and copy your
existing `data/` folder in.

### 2. Train a model
* **MATLAB:** open `starter/train_model1_example.m` and run it from the `starter/` folder. It trains a baseline,
  exports `model1.onnx` and calls `submit`. You need R2023b+ with Deep Learning Toolbox and the
  *Deep Learning Toolbox Converter for ONNX Model Format* add-on.
* **Python:** `starter/train_model1_example.py` does the same with PyTorch.

### 3. Package your submission
```matlab
addpath submit
submit("your-github-username", 1, "model1.onnx", Window=10)
```
or
```bash
pip install -r scoring/requirements.txt
python submit/submit.py --user your-github-username --model 1 --onnx model1.onnx --window 10
```
This writes `submissions/<your-username>/model1.sub`. It is **encrypted**: only the scoring bot can open it,
so nobody else can see or copy your model. (The Python version also runs every check and shows your RMSE on
the `data/validationdata_*.csv` runs first. Add `--check-only` to test without submitting.)

### 4. Open a pull request
* **On the website:** open your fork, go into the `submissions/` folder, click **Add file → Upload files**, and drag
  in the whole `submissions/<your-username>/` folder that `submit` created. Commit, then click
  **Contribute → Open pull request**.
* **With git:** commit `submissions/<you>/model1.sub`, push to your fork, and open a pull request.

The PR must contain **only** your `.sub` file(s). Within a couple of minutes the bot comments with your RMSE and
rank, saves your file, updates the leaderboard and closes the PR. If something is wrong, it comments with the
reason. Fix it and push again.

Before each new submission, click **Sync fork** on your fork's page so it's up to date.

## Data

CarSim DiL runs, sampled at **500 Hz** (one row every 0.002 s), with CarSim's own column names.

| File | What it is |
|---|---|
| `data/trainingdata_randominputs.csv` | 8.7 min of random driving (472 MB) |
| `data/validationdata_*.csv` | 20°/45°/90° step steer, 45° sine steer, constant radius with increasing speed |

Use the validation runs to check your model, not to train it, if you want an honest estimate.

**Inputs your model may use** (Model 1 = the first five; Model 2 = any of these, full list in [`competition.yaml`](competition.yaml)):

| Column | Signal | Unit |
|---|---|---|
| `Ay`, `Ax`, `Az` | lateral / longitudinal / vertical accel | g |
| `AVz`, `AVx`, `AVy` | yaw / roll / pitch **rate** | deg/s |
| `Steer_SW` | steering wheel angle | deg |
| `AVy_L1`, `AVy_R1`, `AVy_L2`, `AVy_R2` | wheel speeds (L/R = left/right, 1 = front, 2 = rear) | rpm |
| `AV_Mt_D2_L`, `AV_Mt_D2_R` | rear motor speeds | rpm |
| `M_Mtr_D2_L`, `M_Mtr_D2_R` | rear motor torques | Nm |
| `Throttle` | throttle pedal | 0–1 |
| `PbkL_L1` … `PbkL_R2` | brake pressures | MPa |
| `CmpD_L1` … `CmpD_R2` | suspension compression | mm |
| `GPS_Lat`, `GPS_Long` | GPS position | deg |

**Target and ground truth (never model inputs):** `Beta` (body slip, deg) is what you predict. `Vx` (km/h) is
only used to skip slow samples. Everything else in the files (tire slip angles and forces, positions, heading
`Yaw`, roll/pitch angles, `Station`, and the unnamed `(null)` columns) is simulator truth that the car can't
measure, so the scorer never passes it to your model.

Watch out: the training run includes spins and reversing, where β goes past ±90° and wraps around ±180°.
Decide how your training handles those samples.

## Model format

Your ONNX model must have **one input** and return **one β value (degrees) per window**.
Put any normalization **inside** the network: the scorer feeds raw signals in the units above.
The scorer slides a window of `window` samples (oldest first) over the run. Before the run has enough samples,
the first sample is repeated. Pick the `layout` that matches your network's input:

| layout | Input shape | Typical source |
|---|---|---|
| `flat` (default) | `[batch, window × channels]`, ordered x(t−W+1) all channels, …, x(t) all channels | MATLAB `featureInputLayer`, PyTorch MLP |
| `BTC` | `[batch, window, channels]` | PyTorch LSTM/GRU with `batch_first=True` |
| `TBC` | `[window, batch, channels]` | PyTorch LSTM/GRU default |
| `BCT` | `[batch, channels, window]` | 1-D convolutions |

Sequence outputs (one value per time step) are fine: the scorer uses the newest step.
Only standard ONNX operators are allowed, and the file must be under 5 MB.

**Bringing a model into Simulink:** `net = importNetworkFromONNX("model1.onnx")`, then use a *Predict* block or
`exportNetworkToSimulink(net)`.

## Leaderboard

<!-- LEADERBOARD:START -->
### Overall (out of 50 points)

| Rank | Competitor | Model 1 | Model 2 | Total |
|---:|---|---:|---:|---:|
| 1 | TEST (ignore) (@remus4444) | 15.00 | – | **15.00** |

### Model 1 (15 points, closes 2026-12-30)

| Rank | Competitor | RMSE (deg) | Points | Parameters | Window | Submitted |
|---:|---|---:|---:|---:|---:|---|
| 1 | TEST (ignore) (@remus4444) | 10.956 | 15.00 | 2,821 | 10 | 2026-12-17 00:30 |

### Model 2 (35 points, closes 2027-01-10)

_No submissions scored yet._
<!-- LEADERBOARD:END -->

---

## For organizers

* **Settings live in [`competition.yaml`](competition.yaml)**: deadlines, points, allowed channels, limits.
* **Scoring** happens in two steps. [`submission.yml`](.github/workflows/submission.yml) runs on each PR with no
  secrets. When it finishes, [`score.yml`](.github/workflows/score.yml) starts through `workflow_run`. That always
  runs the trusted copy on `main` (which holds the secret) and never runs code from a PR. (GitHub blocks
  `pull_request_target` on public repos by default, so it isn't used.) To score a PR by hand, go to
  Actions → *Score submission* → *Run workflow*, choose `pr` and enter the number.
* If a competitor's PR shows "approval required" under Actions, click **Approve and run** (GitHub asks for this
  for some first-time contributors).
* **Secret:** the workflow needs the repo secret `SCORING_PRIVATE_KEY` (Settings → Secrets and variables → Actions).
  It's the private half of `submit/public_key.pem`. Make the pair with `make_keys` (MATLAB, from `scoring/`) or
  `python scoring/make_keys.py`, paste the private key into the secret, commit the public key, then delete the
  private key file. Never commit it. If it ever leaks, make a new pair, re-encrypt the hidden runs, and ask
  everyone to resubmit.
* **Hidden test runs** go in `scoring/hidden/model1/` and `scoring/hidden/model2/` as encrypted files only:
  `fb27_encrypt("run.csv", "../scoring/hidden/model1/run.csv.enc")` in MATLAB (from `submit/`), or
  `python scoring/encrypt_file.py run.csv scoring/hidden/model1/run.csv.enc`. Never commit the plain CSV
  (`.gitattributes` would put it in LFS, publicly downloadable). If a model's folder has several runs, they are
  scored together. A model with an empty folder falls back to any `.enc` directly in `scoring/hidden/`.
* **After changing the hidden data,** go to Actions → *Score submission* → *Run workflow* → `rescore`.
* The workflow needs read/write permission for `GITHUB_TOKEN`
  (Settings → Actions → General → Workflow permissions), or the explicit permissions in the workflow must be allowed by the org.
