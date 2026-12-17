function evaluate_model(onnxFile, opts)
%EVALUATE_MODEL Run an ONNX model on the validation runs and write a report with plots.
%   evaluate_model("../starter/model1.onnx", Window=10)
%   evaluate_model("../starter/model2.onnx", Window=20, ...
%                  Channels=["Ay","AVz","Ax","AVy_L2","AVy_R2"])
%
%   Run it from the repo's tools/ folder. Use the same Window, Channels and
%   Layout you will pass to submit. It runs the model on every
%   data/validationdata_*.csv file the way the scoring bot does (only samples
%   with Vx >= 10.8 km/h count, errors wrapped to +/-180 deg) and writes
%   reports/<model name>/report.html. Open that file in a web browser.
%
%   The report shows:
%     * RMSE, bias and worst error per validation run, and which runs
%       dominate your total error
%     * RMSE broken down by lateral g, speed, steering rate and true |beta|,
%       to show WHERE the model is weak
%     * predicted vs true beta, and predicted vs true beta over time for every run
%
%   Needs Deep Learning Toolbox and the "Deep Learning Toolbox Converter for
%   ONNX Model Format" add-on (the same as the starter).

arguments
    onnxFile (1,1) string
    opts.Channels string = ["Ay", "Steer_SW", "AVz", "AVy_L1", "AVy_R1"]
    opts.Window (1,1) double {mustBeInteger, mustBePositive} = 1
    opts.Layout (1,1) string {mustBeMember(opts.Layout, ["flat", "BTC", "TBC", "BCT"])} = "flat"
    opts.Data (1,1) string = ""
    opts.OutDir (1,1) string = ""
end

MIN_SPEED = 10.8;   % km/h, same as competition.yaml
HZ = 500;
here = fileparts(mfilename("fullpath"));
root = fileparts(here);
if opts.Data == "", opts.Data = fullfile(root, "data", "validation*.csv"); end
[~, modelName] = fileparts(onnxFile);
if opts.OutDir == "", opts.OutDir = fullfile(root, "reports", modelName); end
if ~isfile(onnxFile), error("Model file not found: %s", onnxFile); end

%% Load the model
fmt = struct("flat", "BC", "BTC", "BTC", "TBC", "TBC", "BCT", "BCT");
net = importNetworkFromONNX(onnxFile, InputDataFormats=fmt.(opts.Layout));
if ~net.Initialized, net = initialize(net); end
nLearn = sum(cellfun(@numel, net.Learnables.Value));
C = numel(opts.Channels); W = opts.Window;

%% Run every validation file
files = dir(opts.Data);
if isempty(files)
    error("No files match %s (if you cloned with git, run: git lfs pull)", opts.Data);
end
runs = struct([]);
for k = 1:numel(files)
    f = fullfile(files(k).folder, files(k).name);
    name = erase(erase(files(k).name, "validationdata_"), ".csv");
    fprintf("running %s ...\n", name);
    T = readRun(f, unique([opts.Channels, "Time", "Beta", "Vx", "Ay", "Steer_SW"], "stable"));
    pred = predictRun(net, T{:, opts.Channels}, W, C, opts.Layout);
    r.name = string(name);
    r.t = T.Time; r.beta = T.Beta; r.pred = pred;
    r.err = mod(pred - T.Beta + 180, 360) - 180;
    r.mask = isfinite(T.Beta) & T.Vx >= MIN_SPEED;
    r.ay = T.Ay; r.vx = T.Vx; r.steerRate = gradient(T.Steer_SW) * HZ;
    runs = [runs, r]; %#ok<AGROW>
end

allErr = cell2mat(arrayfun(@(r) r.err(r.mask), runs, "UniformOutput", false)');
overall = sqrt(mean(allErr.^2));
for k = 1:numel(runs)
    e = runs(k).err(runs(k).mask);
    runs(k).rmse = sqrt(mean(e.^2));
    runs(k).mae = mean(abs(e));
    runs(k).bias = mean(e);
    runs(k).maxe = max(abs(e));
    runs(k).n = numel(e);
    runs(k).share = sum(e.^2) / sum(allErr.^2);
end
[~, order] = sort([runs.rmse], "descend");
runs = runs(order);

if ~isfolder(opts.OutDir), mkdir(opts.OutDir); end
blue = [0.12 0.44 0.82]; orange = [0.82 0.29 0.12]; dark = [0.13 0.13 0.13];

%% Figure 1: RMSE by driving condition
pool = @(fld) cell2mat(arrayfun(@(r) r.(fld)(r.mask), runs, "UniformOutput", false)');
fig = figure(Visible="off", Position=[0 0 1100 700]);
tiledlayout(fig, 2, 2, TileSpacing="compact");
barPanel(abs(pool("ay")), allErr, [0 .25 .5 .75 1 1.25 1.5 2], "|lateral accel| (g)", overall, blue, orange);
barPanel(pool("vx"), allErr, [MIN_SPEED 30 50 70 90 110 140], "speed Vx (km/h)", overall, blue, orange);
barPanel(abs(pool("steerRate")), allErr, [0 20 50 100 200 400 1000 5000], "|steering wheel rate| (deg/s)", overall, blue, orange);
barPanel(abs(pool("beta")), allErr, [0 1 2 4 6 10 20 45 180], "true |\beta| (deg)", overall, blue, orange);
exportgraphics(fig, fullfile(opts.OutDir, "conditions.png"), Resolution=110); close(fig);

%% Figure 2: predicted vs true
tb = pool("beta"); pb = tb + allErr;
step = max(1, floor(numel(tb) / 20000));
fig = figure(Visible="off", Position=[0 0 550 550]);
scatter(tb(1:step:end), pb(1:step:end), 4, blue, "filled", MarkerFaceAlpha=0.3); hold on
v = sort(abs([tb; pb])); lim = v(ceil(0.995 * numel(v))) * 1.1;
plot([-lim lim], [-lim lim], Color=dark); axis([-lim lim -lim lim]); axis square; box off
xlabel("true \beta (deg)"); ylabel("predicted \beta (deg)"); title("Predicted vs true (perfect = on the line)")
exportgraphics(fig, fullfile(opts.OutDir, "scatter.png"), Resolution=110); close(fig);

%% Figure 3..: each run over time
for k = 1:numel(runs)
    r = runs(k);
    fig = figure(Visible="off", Position=[0 0 1100 460]);
    tl = tiledlayout(fig, 3, 1, TileSpacing="compact");
    ax1 = nexttile(tl, [2 1]);
    plot(ax1, r.t, r.beta, Color=dark, LineWidth=1.2); hold(ax1, "on")
    plot(ax1, r.t, r.pred, Color=blue, LineWidth=1);
    shadeSlow(ax1, r.t, ~r.mask);
    ylabel(ax1, "\beta (deg)"); legend(ax1, ["true \beta", "predicted \beta"], Box="off", Location="northeast");
    title(ax1, sprintf("%s: RMSE %.2f%s", r.name, r.rmse, char(176)), Interpreter="none"); box(ax1, "off")
    ax2 = nexttile(tl);
    plot(ax2, r.t, r.err, Color=orange, LineWidth=0.8); hold(ax2, "on")
    yline(ax2, 0, Color=[.6 .6 .6]);
    shadeSlow(ax2, r.t, ~r.mask);
    ylabel(ax2, "error (deg)"); xlabel(ax2, "time (s)"); box(ax2, "off")
    linkaxes([ax1 ax2], "x");
    exportgraphics(fig, fullfile(opts.OutDir, sprintf("run_%d.png", k)), Resolution=110); close(fig);
end

%% HTML report
rows = "";
for k = 1:numel(runs)
    r = runs(k);
    rows = rows + sprintf("<tr><td>%s</td><td>%.3f</td><td>%.3f</td><td>%+.3f</td><td>%.2f</td><td>%.0f%%</td><td>%d</td></tr>\n", ...
        r.name, r.rmse, r.mae, r.bias, r.maxe, 100 * r.share, r.n);
end
imgs = "";
for k = 1:numel(runs), imgs = imgs + sprintf('<img src="run_%d.png">\n', k); end
deg = char(176);
page = join([
    "<!DOCTYPE html><html><head><meta charset=""utf-8""><title>Model report: " + modelName + "</title>"
    "<style>body{font-family:system-ui,sans-serif;max-width:1150px;margin:24px auto;padding:0 16px;color:#222}"
    "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:4px 10px;text-align:right}"
    "td:first-child,th:first-child{text-align:left}th{background:#f3f3f3}.note{color:#555;font-size:14px}"
    "img{max-width:100%;margin:8px 0}</style></head><body>"
    "<h1>Model report: " + modelName + "</h1>"
    "<p class=""note"">Generated " + string(datetime("now"), "yyyy-MM-dd HH:mm") + " by tools/evaluate_model.m</p>"
    "<h2>Summary</h2>"
    sprintf("<p><b>Overall RMSE on the validation runs: %.3f%s</b> &middot; %d learnable parameters " + ...
        "(the bot also counts normalization constants; limit 10,000) &middot; window %d samples (%.0f ms) &middot; inputs: %s</p>", ...
        overall, deg, nLearn, W, W / HZ * 1000, strjoin(opts.Channels, ", "))
    "<p class=""note"">Only samples with Vx &ge; 10.8 km/h count, and errors are wrapped to &plusmn;180" + deg + ", like the " + ...
        "scoring bot. The hidden test run is a different track, so your leaderboard number will differ.</p>"
    "<table><tr><th>Run (worst first)</th><th>RMSE (" + deg + ")</th><th>Mean |error| (" + deg + ")</th><th>Bias (" + deg + ")</th>" + ...
        "<th>Max |error| (" + deg + ")</th><th>Share of total squared error</th><th>Samples</th></tr>"
    rows + "</table>"
    "<p class=""note""><b>Bias</b> = average of (predicted &minus; true): a large bias means the model is consistently off " + ...
        "in one direction on that run. <b>Share</b> shows which runs dominate your overall error.</p>"
    "<h2>Where is the model weak?</h2>"
    "<p class=""note"">Each bar is the RMSE of only the samples in that range. Bars well above the dashed line show " + ...
        "conditions your model handles badly: high lateral g (near the grip limit), fast steering (transients), or large slip angles.</p>"
    "<img src=""conditions.png"">"
    "<h2>Predicted vs true</h2><p class=""note"">Points below the line at large |&beta;| mean the model underestimates big slip angles.</p>"
    "<img src=""scatter.png"">"
    "<h2>Every run over time</h2><p class=""note"">Grey shading = Vx below the scoring threshold (not scored).</p>"
    imgs
    "</body></html>"], newline);
reportFile = fullfile(opts.OutDir, "report.html");
fid = fopen(reportFile, "w"); fprintf(fid, "%s", page); fclose(fid);

fprintf("\nOverall RMSE on validation runs: %.3f deg\n", overall);
for k = 1:numel(runs)
    fprintf("  %-35s RMSE %7.3f  bias %+7.3f  max %7.2f\n", runs(k).name, runs(k).rmse, runs(k).bias, runs(k).maxe);
end
fprintf("\nReport: %s\n", reportFile);
try
    web(reportFile, "-browser");
catch
end
end

%% ---------------------------------------------------------------------
function pred = predictRun(net, X, W, C, layout)
% Slide a window of W samples (oldest first) over the run, like the scorer.
N = size(X, 1);
Xp = [repmat(X(1, :), W - 1, 1); X];
pred = zeros(N, 1);
B = 4096;
for i0 = 1:B:N
    idx = i0:min(i0 + B - 1, N);
    win = zeros(numel(idx), W, C, "single");              % [batch, time, channel]
    for w = 1:W
        win(:, w, :) = reshape(Xp(idx + w - 1, :), numel(idx), 1, C);
    end
    if layout == "flat"
        x = dlarray(reshape(permute(win, [1 3 2]), numel(idx), C * W), "BC");   % x(t-W+1) ch1..chC, ..., x(t)
    else
        x = dlarray(win, "BTC");                             % dlarray reorders to the network's format
    end
    y = extractdata(predict(net, x));
    y = squeeze(y);
    if numel(y) == numel(idx) * W                          % sequence output: take the newest step
        y = reshape(y, [], W); y = y(:, end);
    end
    pred(idx) = double(y(:));
end
end

function barPanel(x, err, edges, label, overall, blue, orange)
nexttile;
nb = numel(edges) - 1; r = nan(1, nb); centers = zeros(1, nb);
for b = 1:nb
    m = x >= edges(b) & x < edges(b + 1);
    centers(b) = b;
    if nnz(m) >= 50, r(b) = sqrt(mean(err(m).^2)); end
end
bar(centers, fillmissing(r, "constant", 0), 0.85, FaceColor=blue); hold on
yline(overall, "--", sprintf("overall %.2f", overall), Color=orange, LabelHorizontalAlignment="left");
lbl = arrayfun(@(b) sprintf("%g-%g", edges(b), edges(b + 1)), 1:nb, "UniformOutput", false);
lbl(isnan(r)) = cellfun(@(c) [c ' (few)'], lbl(isnan(r)), UniformOutput=false);
xticks(centers); xticklabels(lbl); xtickangle(30);
xlabel(label); ylabel("RMSE (deg)"); box off
end

function shadeSlow(ax, t, slow)
% Grey bands where the sample is not scored, drawn behind the lines.
if ~any(slow), return; end
yl = ylim(ax);
d = diff([0; slow(:); 0]); s = find(d == 1); e = find(d == -1) - 1;
for k = 1:numel(s)
    h = patch(ax, [t(s(k)) t(e(k)) t(e(k)) t(s(k))], [yl(1) yl(1) yl(2) yl(2)], [0.87 0.87 0.87], ...
        EdgeColor="none", HandleVisibility="off");
    uistack(h, "bottom");
end
ylim(ax, yl);
end

function T = readRun(f, cols)
% Read only the needed columns from a CarSim CSV (the header is the first line).
fid = fopen(f, "r");
if fid < 0, error("Could not open %s", f); end
hdr = strtrim(split(erase(string(fgetl(fid)), char(65279)), ","));
fclose(fid);
if startsWith(hdr(1), "version https://git-lfs")
    error("%s is a Git LFS pointer, not the data. Run 'git lfs pull' in the repo folder.", f);
end
missing = setdiff(cols, hdr);
if ~isempty(missing), error("%s has no column(s): %s", f, strjoin(missing, ", ")); end
hdr = matlab.lang.makeUniqueStrings(hdr);
io = delimitedTextImportOptions(NumVariables=numel(hdr), Delimiter=",", ...
    DataLines=[2 Inf], VariableNamingRule="preserve");
io.VariableNames = cellstr(hdr);
io.VariableTypes = repmat({'double'}, 1, numel(hdr));
io.SelectedVariableNames = cellstr(cols);
io.ExtraColumnsRule = "ignore";
io.EmptyLineRule = "skip";
T = readtable(f, io);
end
