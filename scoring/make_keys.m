function make_keys()
%MAKE_KEYS Organizers only: make a new scoring key pair.
%   Run once from the repo's scoring/ folder. It writes:
%     ../submit/public_key.pem     commit this (it is safe to share)
%     ~/SCORING_PRIVATE_KEY.txt    paste its whole contents into the repo secret
%                                  SCORING_PRIVATE_KEY, then DELETE the file
%   After changing keys, re-encrypt the hidden runs and ask for resubmissions.

kpg = java.security.KeyPairGenerator.getInstance('RSA');
kpg.initialize(3072);
kp = kpg.generateKeyPair();
here = fileparts(mfilename('fullpath'));
writePem(fullfile(fileparts(here), 'submit', 'public_key.pem'), 'PUBLIC KEY', kp.getPublic().getEncoded());
privFile = fullfile(char(java.lang.System.getProperty('user.home')), 'SCORING_PRIVATE_KEY.txt');
writePem(privFile, 'PRIVATE KEY', kp.getPrivate().getEncoded());
fprintf('Public key:  %s (commit this)\n', fullfile(fileparts(here), 'submit', 'public_key.pem'));
fprintf('Private key: %s\n  -> paste into Settings > Secrets and variables > Actions > SCORING_PRIVATE_KEY, then delete it.\n', privFile);
end

function writePem(file, label, der)
b64 = matlab.net.base64encode(typecast(int8(der(:))', 'uint8'));
lines = arrayfun(@(i) b64(i:min(i + 63, end)), 1:64:numel(b64), 'UniformOutput', false);
fid = fopen(file, 'w');
fprintf(fid, '-----BEGIN %s-----\n%s\n-----END %s-----\n', label, strjoin(lines, newline), label);
fclose(fid);
end
