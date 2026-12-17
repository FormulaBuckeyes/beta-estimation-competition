# FB27 Beta Estimation Competition

Train a small neural network that estimates **vehicle body slip angle (β)** from the car's own sensors.
The best models will be candidates to run on the FB27 VCU, and the results feed into our 2027 business
presentation.


## Leaderboard

Updated automatically every time a submission is scored.

<!-- LEADERBOARD:START -->
### Overall (out of 50 points)

| Rank | Competitor | Model 1 | Model 2 | Total |
|---:|---|---:|---:|---:|
| 1 | @remus4444 | 15.00 | – | **15.00** |

### Model 1 (15 points, closes 2026-12-30)

| Rank | Competitor | RMSE (deg) | Points | Parameters | Window | Submitted |
|---:|---|---:|---:|---:|---:|---|
| 1 | @remus4444 | 12.711 | 15.00 | 2,821 | 10 | 2026-12-17 01:23 |

### Model 2 (35 points, closes 2027-01-10)

_No submissions scored yet._
<!-- LEADERBOARD:END -->

## Dates and points

| | Inputs allowed | Deadline (11:59 PM Eastern) | Points |
|---|---|---|---:|
| **Model 1** | `Ay` (lat accel), `Steer_SW` (steering wheel angle), `AVz` (yaw rate), `AVy_L1`, `AVy_R1` (front wheel speeds) | **Dec 30, 2026** | 15 |
| **Model 2** | Any car sensor in the [Model 2 list](competition.yaml) | **Jan 10, 2027** | 35 |

Model 1 results are final on Dec 31. The leaderboard below updates automatically whenever a submission is scored.

## Scoring

Every model is run on a **hidden test run**: a lap of a track the models have never seen, which is not in the training or validation data.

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

Do steps 1 and 2 once. Repeat steps 3 to 5 every time you submit. All commands are for a terminal
(Linux/macOS, or Git Bash on Windows). Replace `YOUR_USERNAME` with your GitHub username everywhere.

### 1. One-time setup

**1.1 Fork.** Sign in to GitHub, open this repo's page, and click **Fork → Create fork**. You now have your own
copy at `https://github.com/YOUR_USERNAME/beta-estimation-competition`. You push to your fork; the team repo is
called `upstream` below.

**1.2 Install Git LFS** (the data files are stored with it). Check if you have it:
```bash
git lfs version
```
If that says `'lfs' is not a git command`, install it without admin rights:
```bash
cd ~
wget https://github.com/git-lfs/git-lfs/releases/download/v3.6.1/git-lfs-linux-amd64-v3.6.1.tar.gz
tar xzf git-lfs-linux-amd64-v3.6.1.tar.gz
mkdir -p ~/bin && cp git-lfs-3.6.1/git-lfs ~/bin/
echo 'export PATH=$HOME/bin:$PATH' >> ~/.bashrc && source ~/.bashrc
git lfs install
```
(Windows: Git for Windows already includes LFS. macOS: `brew install git-lfs`, then `git lfs install`.)

**1.3 Clone your fork and connect it to the team repo:**
```bash
cd ~/Documents                       # or wherever you keep projects
git clone https://github.com/YOUR_USERNAME/beta-estimation-competition.git
cd beta-estimation-competition
git remote add upstream https://github.com/FormulaBuckeyes/beta-estimation-competition.git
git lfs pull
ls -lh data/
```
✔ `trainingdata_randominputs.csv` should be about **450M**. If it's ~130 bytes, it's only a pointer: run `git lfs pull` again.

> **Please clone only once.** Our org has a small monthly Git LFS download allowance (~600 MB per clone).
> Keep this folder and update it with step 3.1 instead of cloning again. "Download ZIP" does **not** include the data.

**1.4 Make a token for pushing.** GitHub doesn't accept your password for `git push`. Go to
**GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate new token**,
tick **repo**, and copy the token. When `git push` asks for a password, paste the token. To avoid pasting it
every time: `git config --global credential.helper store` (saves it in a file in your home folder).

### 2. Install the software
* **MATLAB:** R2023b or newer, with **Deep Learning Toolbox** and the
  **Deep Learning Toolbox Converter for ONNX Model Format** add-on (Home → Add-Ons → search "ONNX").
* **Python (only if you'd rather use PyTorch):** Python 3.10+, then from the repo folder:
  `pip install --user torch -r scoring/requirements.txt`

### 3. Train a model and make your submission file

**3.1 Get the latest version of the team repo first** (run in the repo folder):
```bash
git pull upstream main
git push origin main          # keeps your fork on GitHub in sync too
```

Then follow **either** the MATLAB **or** the Python path.

#### MATLAB path
1. Open `starter/train_model1_example.m` in MATLAB.
2. On line 10, set `GITHUB_USER = "YOUR_USERNAME";`.
3. In the MATLAB command window:
   ```matlab
   cd ~/Documents/beta-estimation-competition/starter     % wherever you cloned it
   train_model1_example
   ```
4. What you'll see: loading the data takes a minute or two, then a training-progress window runs for 30 epochs.
   At the end the command window prints the parameter count, a validation RMSE in degrees, and
   `Wrote .../submissions/YOUR_USERNAME/model1.sub`.
   The script saves your network as `starter/model1.onnx`, then calls `submit` for you to make the `.sub` file.
   That `.sub` file is the only thing you hand in.

To re-package a model you already saved, without retraining:
```matlab
cd ~/Documents/beta-estimation-competition
addpath submit
submit("YOUR_USERNAME", 1, "starter/model1.onnx", Window=10)
```

#### Python path
From the repo folder:
```bash
python starter/train_model1_example.py
python submit/submit.py --user YOUR_USERNAME --model 1 --onnx model1.onnx --window 10
```
The first command trains and saves `model1.onnx` in the repo folder. The second checks it, prints something like
`OK: 2,821 parameters` and `RMSE on the validation runs: 15.9 deg`, and writes `submissions/YOUR_USERNAME/model1.sub`.
Add `--check-only` to test a model without making a submission file.

#### What is `Window`?
Your network sees the last **Window** samples of each input, not just the current one. The data is 500 Hz, so
`Window=10` is the last 20 ms and `Window=250` is the last half-second. A bigger window gives the network more
history but more inputs, so more parameters (limit 10,000). **The `Window` you pass to `submit` must match the
window you trained with.** The starter uses its `WINDOW` variable for both, so change it there. If they don't
match, the bot rejects the submission and says why.

#### Is my model private?
Yes. The `.sub` file is **encrypted**: only the scoring bot can open it, so nobody can see or copy your model even
though the repo is public. Never commit your `.onnx` file (`.gitignore` already blocks it).

#### Find out where your model is weak (optional, recommended)
Before you submit, run your model on the validation runs and get a report with plots:
```bash
pip install --user matplotlib -r scoring/requirements.txt      # once
python tools/evaluate_model.py --onnx starter/model1.onnx --model 1 --window 10
```
(From MATLAB: `!python3 tools/evaluate_model.py --onnx starter/model1.onnx --model 1 --window 10` with the
repo folder as the current folder.) Use the same `--window`, `--layout` and `--channels` you'll give `submit`.
It scores the model exactly like the bot does and writes `reports/model1/report.html`. Open that in a web
browser. It shows:
* RMSE, bias and worst error for **each validation run**, and which runs dominate your total error
* RMSE broken down by **lateral g, speed, steering rate and true |β|**, so you can see if you fail near the grip
  limit, in fast transients, or at large slip angles
* predicted vs true β **over time** for every run, with the error underneath

### 4. Send it in
In the repo folder:
```bash
git status                                         # should list only submissions/YOUR_USERNAME/model1.sub
git add submissions/YOUR_USERNAME/model1.sub
git commit -m "Model 1 submission"
git push origin main
```
Then open this link in a browser (with your username filled in) and click **Create pull request**:
```
https://github.com/FormulaBuckeyes/beta-estimation-competition/compare/main...YOUR_USERNAME:beta-estimation-competition:main
```
The pull request must contain **only** your `.sub` file(s). If GitHub shows other changed files, your fork is
behind: run step 3.1, then push again.

### 5. Get your score
Within a few minutes the bot comments on your pull request with your RMSE and rank, saves your file, updates the
leaderboard at the top of this page, and **closes** the PR. Closed means scored. If something is wrong (too many
parameters, wrong window, an input that isn't allowed), the comment says what; fix it and repeat steps 3 and 4.

* **One scored submission per model per day** (Eastern time). Rejected submissions don't count.
* Your **latest** scored submission is the one on the leaderboard, even if an earlier one was better.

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
