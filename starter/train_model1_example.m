%% Model 1 starter: train a small neural network to estimate body slip (beta)
%
% WHAT THIS SCRIPT DOES
%   1. Loads the CarSim training run.
%   2. Turns the 5 Model 1 sensor signals into "windows" of recent history.
%   3. Trains a small fully-connected neural network (an MLP) that maps one
%      window -> one beta estimate (degrees) for the newest sample.
%   4. Checks it on held-out data, exports it to ONNX and packages it for
%      submission.
%
% This is a BASELINE: it works, but it is not good. It is meant to be read,
% changed and beaten. Look for "TRY:" comments for ideas.
%
% REQUIREMENTS
%   MATLAB R2023b or newer, Deep Learning Toolbox, and the "Deep Learning
%   Toolbox Converter for ONNX Model Format" add-on (Home > Add-Ons > "ONNX").
%   Run this script from the starter/ folder.
%
% A 30-SECOND PRIMER ON WHAT A NEURAL NETWORK IS
%   A neural network is a function with lots of adjustable numbers
%   ("parameters" or "weights"). Training means: show it many examples of
%   (inputs, correct answer), measure how wrong it is (the "loss"), and nudge
%   every parameter a little in the direction that makes it less wrong.
%   Repeat thousands of times. Here the inputs are sensor signals and the
%   correct answer is CarSim's true beta.

%% ===== Settings you will want to change =====================================

GITHUB_USER = "your-github-username";   % <-- put YOUR GitHub username here
if GITHUB_USER == "your-github-username"
    error("Set GITHUB_USER at the top of this script to your GitHub username, then run it again.");
end

% WINDOW = how many past samples the network sees for each prediction.
% Beta depends on how the car got where it is (it builds up over time), so
% a single instant of sensor data is not enough; a short history helps.
% The data is 500 Hz, so 10 samples = the last 20 ms.
% TRY: 25 (50 ms), 50 (100 ms), 100 (200 ms). More history = more inputs =
% more parameters, so watch the 10,000 cap (see the parameter count below).
WINDOW   = 10;

% The 5 sensors Model 1 is allowed to use (CarSim column names):
%   Ay       lateral acceleration (g)
%   Steer_SW steering wheel angle (deg)
%   AVz      yaw rate (deg/s)
%   AVy_L1   front-left wheel speed (rpm)
%   AVy_R1   front-right wheel speed (rpm)
CHANNELS = ["Ay", "Steer_SW", "AVz", "AVy_L1", "AVy_R1"];

% Below ~3 m/s beta is not meaningful (and the scorer ignores those samples),
% so we don't train on them either. CarSim's Vx is in km/h: 10.8 km/h = 3 m/s.
MIN_SPEED = 10.8;

%% ===== 1. Load the data ======================================================

root = fileparts(pwd);                                   % the repo folder
files = dir(fullfile(root, "data", "*train*.csv"));      % the training run(s)

% F = the network inputs, one row per time step (one "example").
% y = the correct answer for that row: true beta in degrees.
F = []; y = [];
for k = 1:numel(files)
    % Only load the columns we need; the file has 100+ columns and is ~470 MB.
    T = readRun(fullfile(files(k).folder, files(k).name), [CHANNELS, "Beta", "Vx"]);
    % Turn the time series into windows (see makeWindows at the bottom).
    [Fk, yk] = makeWindows(T, CHANNELS, WINDOW, MIN_SPEED);
    F = [F; Fk]; y = [y; yk]; %#ok<AGROW>
end
fprintf("%d training examples, %d inputs each\n", size(F, 1), size(F, 2));

%% ===== 2. Split into training and validation data ============================
% We train on 80% of the data and keep 20% aside to check the model on data
% it has never seen. If a model does well on training data but badly on
% validation data, it has memorised instead of learned ("overfitting").
%
% Why the LAST 20% and not a random 20%? Neighbouring windows overlap almost
% completely (sample t and t+1 share 9 of their 10 history samples). A random
% split would put near-copies of every validation row into the training set,
% and the validation score would look far better than reality.
split = floor(0.8 * size(F, 1));
Ftr  = F(1:split, :);      ytr  = y(1:split);
Fval = F(split+1:end, :);  yval = y(split+1:end);

%% ===== 3. Define the network =================================================
% Data flows top to bottom through these layers:
%
% featureInputLayer: takes the WINDOW*5 numbers of one window.
%   Normalization="zscore" rescales each input to mean 0, std 1 (using the
%   training data's mean and std). Without it, wheel speeds (~1000 rpm) would
%   swamp lateral accel (~1 g) and training would be slow and unstable.
%   It lives INSIDE the network, so it is exported with it and the scorer
%   (and later the car) can feed raw sensor values.
%
% fullyConnectedLayer(32): 32 "neurons". Each one computes a weighted sum of
%   all its inputs plus a bias. Its weights and biases are the parameters
%   that training adjusts.
%
% tanhLayer: an "activation function" that squashes each neuron's output
%   into -1..1. This non-linearity is what lets the network learn curved,
%   non-linear relationships (like tyres near the grip limit). Without
%   activations, stacked layers would collapse into one linear equation.
%   TRY: reluLayer or swishLayer instead of tanhLayer.
%
% The last fullyConnectedLayer(1) outputs one number: the beta estimate.
%
% PARAMETER COUNT (the cap is 10,000):
%   a fully connected layer has (inputs x outputs) weights + outputs biases.
%   With WINDOW=10: 50 inputs -> 32:  50*32 + 32 = 1,632
%                   32 -> 32:          32*32 + 32 = 1,056
%                   32 -> 1:           32*1  + 1  =    33
%   plus the zscore mean and std for each input: 2*50 = 100
%   total = 2,821. The script prints the count after training.
%   TRY: more neurons (64), a third hidden layer, or a longer WINDOW, as
%   long as the total stays under 10,000.
layers = [
    featureInputLayer(WINDOW * numel(CHANNELS), Normalization="zscore")
    fullyConnectedLayer(32)
    tanhLayer
    fullyConnectedLayer(32)
    tanhLayer
    fullyConnectedLayer(1)];
net = dlnetwork(layers);

%% ===== 4. Train ==============================================================
% "adam"           the optimiser: the rule that decides how to nudge the
%                  parameters each step. Adam is the usual safe choice.
% MiniBatchSize    how many examples are used per nudge. Using a batch
%                  instead of all the data at once makes each step fast; 256
%                  is a typical value.
% MaxEpochs        one epoch = one pass over all the training data. 30 passes.
% InitialLearnRate how big each nudge is. Too big: the loss jumps around or
%                  blows up. Too small: training crawls. 1e-3 to 1e-2 is a
%                  good range for Adam.
% Shuffle          shuffle the training rows every epoch so batches differ.
% ValidationData   evaluate on the held-out 20% during training, so you can
%                  watch for overfitting.
% Loss "mse"       mean squared error between prediction and true beta. Its
%                  square root is the RMSE the competition is scored on.
%
% READING THE TRAINING PLOT
%   Both curves going down together: still learning, so more epochs may help.
%   Training loss keeps falling but validation loss flattens or rises:
%   overfitting, so stop earlier or use a smaller network.
%   Both stuck high: the model is too small or can't see enough history,
%   so try a longer WINDOW or a bigger network.
opts = trainingOptions("adam", ...
    MaxEpochs=30, MiniBatchSize=256, InitialLearnRate=3e-3, ...
    Shuffle="every-epoch", ValidationData={Fval, yval}, ...
    Plots="training-progress", Verbose=false);
net = trainnet(Ftr, ytr, net, "mse", opts);

%% ===== 5. Check the result ===================================================
nParams = sum(cellfun(@numel, net.Learnables.Value));
fprintf("Learnable parameters: %d (the scorer also counts the %d normalization constants)\n", ...
        nParams, 2 * WINDOW * numel(CHANNELS));

% Predict beta for every validation example and compute the RMSE in degrees.
% dlarray(..., "CB") tells MATLAB the rows are Channels (inputs) and the
% columns are the Batch of examples.
yhat = extractdata(predict(net, dlarray(Fval', "CB")))';
valRMSE = sqrt(mean((yhat - yval).^2));
fprintf("Validation RMSE: %.3f deg\n", valRMSE);
% For a much more detailed picture (error per manoeuvre, by speed, by lateral
% g...), run tools/evaluate_model.m on the exported model.

%% ===== 6. Export and package =================================================
% ONNX is a standard file format for neural networks. The scoring bot runs
% it, and you can bring it back into MATLAB/Simulink with importNetworkFromONNX.
exportONNXNetwork(net, "model1.onnx");

% Encrypt and package it as ../submissions/<GITHUB_USER>/model1.sub, the
% file you commit and send in a pull request (see the README).
% Window must match the WINDOW you trained with.
addpath(fullfile(root, "submit"));
submit(GITHUB_USER, 1, "model1.onnx", Window=WINDOW, Channels=CHANNELS);

% WHAT TO TRY NEXT (one change at a time, so you know what helped)
%   * Longer WINDOW (more history).
%   * Bigger or deeper network, within the 10,000 parameter cap.
%   * More epochs, or a lower learning rate.
%   * The training run includes spins where beta goes past +/-90 deg. Those
%     huge errors dominate the loss; try leaving them out of training
%     (e.g. keep only |beta| < 30) and see whether validation RMSE improves.
%   * Train on more varied data: the validation runs show other manoeuvres,
%     but if you train on them you lose your honest check.
%   * Recurrent networks (LSTM/GRU) that carry memory across time; see the
%     "Model format" section of the README for the input layouts.

%% =============================================================================
%  Helper functions (you don't need to change these)
%  =============================================================================

function T = readRun(f, cols)
% Read only the columns `cols` from a CarSim CSV (the header is the first line).
fid = fopen(f, "r");
if fid < 0, error("Could not open %s", f); end
hdr = strtrim(split(erase(string(fgetl(fid)), char(65279)), ","));   % drop any byte-order mark
fclose(fid);
if startsWith(hdr(1), "version https://git-lfs")
    error("%s is a Git LFS pointer, not the data. Run 'git lfs pull' in the repo folder " + ...
          "(or download the file from the data/ folder on GitHub).", f);
end
missing = setdiff(cols, hdr);
if ~isempty(missing)
    error("%s has no column(s): %s", f, strjoin(missing, ", "));
end
hdr = matlab.lang.makeUniqueStrings(hdr);   % CarSim repeats "(null)" for unnamed columns
io = delimitedTextImportOptions(NumVariables=numel(hdr), Delimiter=",", ...
    DataLines=[2 Inf], VariableNamingRule="preserve");
io.VariableNames = cellstr(hdr);
io.VariableTypes = repmat({'double'}, 1, numel(hdr));
io.SelectedVariableNames = cellstr(cols);
io.ExtraColumnsRule = "ignore";
io.EmptyLineRule = "skip";
T = readtable(f, io);
end

function [F, y] = makeWindows(T, channels, W, minSpeed)
% Build one row per time step t containing the last W samples of every channel:
%
%   row t = [ x(t-W+1) all channels, x(t-W+2) all channels, ..., x(t) all channels ]
%            oldest ............................................ newest ("now")
%
% This is exactly how the scoring bot feeds your model (layout "flat"), and it
% only ever uses the past and present, never the future (no look-ahead).
X = T{:, channels};                         % [N x C] raw signals
N = size(X, 1); C = numel(channels);
Xp = [repmat(X(1, :), W - 1, 1); X];        % before the run starts, repeat the first sample
F = zeros(N, W * C);
for k = 1:W                                 % k = 1 is the oldest sample, k = W is "now"
    F(:, (k - 1) * C + (1:C)) = Xp(k:k + N - 1, :);
end
y = T.Beta;                                 % the target: true beta at time t
keep = T.Vx >= minSpeed;                    % drop slow samples (not scored)
F = F(keep, :); y = y(keep);
end
