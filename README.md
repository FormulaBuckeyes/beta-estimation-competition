# FB27 Beta Estimation Competition

Train a small neural network that estimates **vehicle body slip angle (β)** from the car's own sensors.
The best models will be candidates to run on the FB27 VCU, and the results feed into our 2027 business
presentation.

> ⚠️ **The data in `data/` is placeholder data** made with a simple bicycle model so the pipeline can be tested.
> The real CarSim DiL training packet will replace it. When that happens, all scores are re-run on the real hidden test run.

## Dates and points

| | Inputs allowed | Deadline (11:59 PM Eastern) | Points |
|---|---|---|---:|
| **Model 1** | Lat Accel, Steering Pos 1, Yaw Accel (yaw rate), FL Wheel Speed, FR Wheel Speed | **Dec 30, 2026** | 15 |
| **Model 2** | Any car sensor in the [Model 2 list](competition.yaml) | **Jan 10, 2027** | 35 |

Model 1 results are final on Dec 31. The leaderboard below updates automatically whenever a submission is scored.

## Scoring

Every model is run on a **hidden test run**: a random track layout with **much lower grip** than the training data.

```
RMSE   = sqrt( mean( (β_predicted − β_true)² ) )      in degrees, over every sample where Vx ≥ 3 m/s
Points = P × (best RMSE / your RMSE)                  P = 15 for Model 1, 35 for Model 2
```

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
Click **Fork** (top right) to make your own copy, then clone your fork or download it as a ZIP.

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
`data/sample_run.csv` first. Add `--check-only` to test without submitting.)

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

Each run is a CSV file with one row per sample. Columns are named exactly as in the team's sensor & channel list,
in the car's units:

| Column | Unit | | Column | Unit |
|---|---|---|---|---|
| Time | s | | FL/FR/RL/RR Wheel Speed | rpm |
| Lat Accel, Long Accel, Vert Accel | G | | L/R Motor Speed | rpm |
| Yaw Accel, Pitch Accel, Roll Accel | **deg/s (rates)** | | L/R Motor Torque Req | Nm |
| GPS Speed | kph | | Steering Pos 1/2 | mm (rack) |
| Throttle Pos 1/2, Brake Pos 1/2 | – | | Front/Rear Brake Pres | bar |
| FL/FR/RL/RR Shock Def | mm | | | |
| **Beta** | **deg (target)** | | **Vx** | m/s (ground truth, not an input) |

* `data/*train*.csv`: training runs.
* `data/sample_run.csv`: a short run for checking your model locally. Don't train on it if you want an honest number.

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

_No submissions scored yet._

### Model 1 (15 points, closes 2026-12-30)

_No submissions scored yet._

### Model 2 (35 points, closes 2027-01-10)

_No submissions scored yet._
<!-- LEADERBOARD:END -->

---

## For organizers

* **Settings live in [`competition.yaml`](competition.yaml)**: deadlines, points, allowed channels, limits.
* **Scoring** is [`.github/workflows/score.yml`](.github/workflows/score.yml), which runs `scoring/score_pr.py` on every PR.
  It uses `pull_request_target`, so it always runs the trusted copy on `main` and never runs code from a PR.
* **Secret:** the workflow needs the repo secret `SCORING_PRIVATE_KEY` (Settings → Secrets and variables → Actions).
  It's the private half of `submit/public_key.pem`. Make the pair with `make_keys` (MATLAB, from `scoring/`) or
  `python scoring/make_keys.py`, paste the private key into the secret, commit the public key, then delete the
  private key file. Never commit it. If it ever leaks, make a new pair, re-encrypt the hidden runs, and ask
  everyone to resubmit.
* **Hidden test runs** go in `scoring/hidden/` as encrypted files only:
  `python scoring/encrypt_file.py hidden_run.csv scoring/hidden/hidden_run.csv.enc`
  (or `fb27_encrypt` in MATLAB). Never commit the plain CSV. Delete the placeholder file when adding the real one.
  If you have several runs, all of them are scored together.
* **After changing the hidden data,** go to Actions → *Score submission* → *Run workflow* → `rescore`.
* The workflow needs read/write permission for `GITHUB_TOKEN`
  (Settings → Actions → General → Workflow permissions), or the explicit permissions in the workflow must be allowed by the org.
