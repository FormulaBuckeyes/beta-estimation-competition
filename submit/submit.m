function outFile = submit(githubUser, modelNumber, onnxFile, opts)
%SUBMIT Package and encrypt an ONNX model for the competition.
%   submit("your-github-username", 1, "model.onnx", Window=10)
%   submit("your-github-username", 2, "model2.onnx", Window=20, ...
%          Channels=["Lat Accel","Yaw Accel","GPS Speed"], Name="Team Skid")
%
%   Writes submissions/<githubUser>/model<N>.sub in this repo folder.
%   Commit that one file to your fork and open a pull request (see README).
%
%   Options
%     Channels  input channels, in the order your network expects them.
%               Default for model 1: the five Model 1 channels in README order.
%     Window    number of samples of history per prediction (1 = current only).
%     Layout    "flat" (default, featureInputLayer with Window*channels inputs,
%               oldest sample first), "BTC", "TBC" or "BCT". See README.
%     Name      optional display name for the leaderboard.

arguments
    githubUser (1,1) string
    modelNumber (1,1) double {mustBeMember(modelNumber, [1 2])}
    onnxFile (1,1) string
    opts.Channels string = ["Lat Accel", "Steering Pos 1", "Yaw Accel", ...
                            "FL Wheel Speed", "FR Wheel Speed"]
    opts.Window (1,1) double {mustBeInteger, mustBePositive} = 1
    opts.Layout (1,1) string {mustBeMember(opts.Layout, ["flat", "BTC", "TBC", "BCT"])} = "flat"
    opts.Name (1,1) string = ""
end

if ~isfile(onnxFile)
    error('fb27:submit', 'ONNX file not found: %s', onnxFile);
end
here = fileparts(mfilename('fullpath'));
root = fileparts(here);

cfg = struct('model', modelNumber, ...
             'channels', {cellstr(opts.Channels(:)')}, ...
             'window', opts.Window, ...
             'layout', char(opts.Layout), ...
             'name', char(opts.Name));

tmp = tempname;
mkdir(tmp);
cleanup = onCleanup(@() rmdir(tmp, 's'));
copyfile(onnxFile, fullfile(tmp, 'model.onnx'));
fid = fopen(fullfile(tmp, 'config.json'), 'w');
fprintf(fid, '%s', jsonencode(cfg));
fclose(fid);
zipFile = fullfile(tmp, 'bundle.zip');
zip(zipFile, {'model.onnx', 'config.json'}, tmp);

outDir = fullfile(root, 'submissions', char(githubUser));
if ~isfolder(outDir), mkdir(outDir); end
outFile = fullfile(outDir, sprintf('model%d.sub', modelNumber));
fb27_encrypt(zipFile, outFile);

fprintf('Wrote %s\n', outFile);
fprintf('Channels: %s\nWindow: %d   Layout: %s\n', strjoin(opts.Channels, ', '), opts.Window, opts.Layout);
fprintf('Next: commit this file to your fork and open a pull request.\n');
end
