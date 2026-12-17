%% Model 1 starter: train a small network and export it for submission
% Needs MATLAB R2023b or newer with Deep Learning Toolbox, and the
% "Deep Learning Toolbox Converter for ONNX Model Format" support package
% (Home > Add-Ons > search "ONNX").
%
% Run this from the starter/ folder. It trains an MLP on the last WINDOW
% samples of the five Model 1 channels, then writes model1.onnx.
% This is a baseline to get you started, not a good model. Beat it!

WINDOW   = 10;   % samples of history per prediction. Data is 500 Hz, so 10 = 20 ms
CHANNELS = ["Ay", "Steer_SW", "AVz", "AVy_L1", "AVy_R1"];   % lat accel, steering wheel angle, yaw rate, FL/FR wheel speed
MIN_SPEED = 10.8; % km/h (3 m/s); slower samples are not scored, so don't train on them

root = fileparts(pwd);
files = dir(fullfile(root, "data", "*train*.csv"));

%% Build lagged inputs: each row is [x(t-W+1) ... x(t)], oldest first, all channels per time step
F = []; y = [];
for k = 1:numel(files)
    f = fullfile(files(k).folder, files(k).name);
    io = detectImportOptions(f, VariableNamingRule="preserve");
    io.SelectedVariableNames = [CHANNELS, "Beta", "Vx"];   % the file is large; only load what we need
    T = readtable(f, io);
    [Fk, yk] = makeWindows(T, CHANNELS, WINDOW, MIN_SPEED);
    F = [F; Fk]; y = [y; yk]; %#ok<AGROW>
end

% Hold out the END of the data for validation. A random split leaks, because
% neighbouring windows overlap almost completely.
split = floor(0.8 * size(F, 1));
Ftr = F(1:split, :);     ytr = y(1:split);
Fval = F(split+1:end, :); yval = y(split+1:end);

%% Network: normalization lives inside the network, so the scorer can feed raw signals
layers = [
    featureInputLayer(WINDOW * numel(CHANNELS), Normalization="zscore")
    fullyConnectedLayer(32)
    tanhLayer
    fullyConnectedLayer(32)
    tanhLayer
    fullyConnectedLayer(1)];
net = dlnetwork(layers);

opts = trainingOptions("adam", ...
    MaxEpochs=30, MiniBatchSize=256, InitialLearnRate=3e-3, ...
    Shuffle="every-epoch", ValidationData={Fval, yval}, ...
    Plots="training-progress", Verbose=false);
net = trainnet(Ftr, ytr, net, "mse", opts);

nParams = sum(cellfun(@numel, net.Learnables.Value));
fprintf("Learnable parameters: %d (the scorer also counts the %d normalization constants)\n", ...
        nParams, 2 * WINDOW * numel(CHANNELS));
valRMSE = sqrt(mean((predict(net, Fval) - yval).^2));
fprintf("Validation RMSE: %.3f deg\n", valRMSE);

%% Export and package
exportONNXNetwork(net, "model1.onnx");
% Replace with your GitHub username. This writes ../submissions/<you>/model1.sub
addpath(fullfile(root, "submit"));
submit("your-github-username", 1, "model1.onnx", Window=WINDOW, Channels=CHANNELS);

%% ---------------------------------------------------------------------
function [F, y] = makeWindows(T, channels, W, minSpeed)
X = T{:, channels};                         % [N x C] raw signals
N = size(X, 1); C = numel(channels);
Xp = [repmat(X(1, :), W - 1, 1); X];        % repeat the first sample before the run starts
F = zeros(N, W * C);
for k = 1:W                                 % k = 1 is the oldest sample, k = W is "now"
    F(:, (k - 1) * C + (1:C)) = Xp(k:k + N - 1, :);
end
y = T.Beta;
keep = T.Vx >= minSpeed;
F = F(keep, :); y = y(keep);
end
