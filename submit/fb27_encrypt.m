function fb27_encrypt(inFile, outFile)
%FB27_ENCRYPT Encrypt a file with the competition public key.
%   fb27_encrypt(inFile, outFile) writes an encrypted copy of inFile to
%   outFile. Only the scoring workflow can decrypt it. Uses MATLAB's
%   built-in Java, so nothing extra needs to be installed.
%
%   Competitors don't need to call this directly: submit.m calls it.
%   Organizers use it to encrypt hidden test runs:
%       fb27_encrypt('hidden_run1.csv', '../scoring/hidden/hidden_run1.csv.enc')
%
%   Format (matches scoring/fb27crypto.py): "FB27ENC1", uint16 key length,
%   RSA-OAEP(SHA-1) wrapped AES-256 key, uint16 IV length, IV,
%   AES-256-GCM ciphertext with 16-byte tag.

here = fileparts(mfilename('fullpath'));
pemText = fileread(fullfile(here, 'public_key.pem'));
der = matlab.net.base64decode(regexprep(pemText, '-----[A-Z ]+-----|\s', ''));
spec = java.security.spec.X509EncodedKeySpec(typecast(uint8(der(:))', 'int8'));
kf = java.security.KeyFactory.getInstance('RSA');
pub = kf.generatePublic(spec);

% Fresh random AES-256 key; the GCM cipher picks its own random 12-byte IV
kg = javax.crypto.KeyGenerator.getInstance('AES');
kg.init(256);
aesKey = kg.generateKey();
aes = javax.crypto.Cipher.getInstance('AES/GCM/NoPadding');
aes.init(javax.crypto.Cipher.ENCRYPT_MODE, aesKey);
iv = aes.getIV();

fid = fopen(inFile, 'r');
if fid < 0, error('fb27:encrypt', 'Could not open %s', inFile); end
data = fread(fid, inf, '*uint8');
fclose(fid);
ct = aes.doFinal(typecast(data(:)', 'int8'));

rsa = javax.crypto.Cipher.getInstance('RSA/ECB/OAEPWithSHA-1AndMGF1Padding');
rsa.init(javax.crypto.Cipher.ENCRYPT_MODE, pub);
wrapped = rsa.doFinal(aesKey.getEncoded());

w = typecast(int8(wrapped(:))', 'uint8');
v = typecast(int8(iv(:))', 'uint8');
c = typecast(int8(ct(:))', 'uint8');
u16 = @(n) uint8([bitshift(n, -8), bitand(n, 255)]);

fid = fopen(outFile, 'w');
if fid < 0, error('fb27:encrypt', 'Could not write %s', outFile); end
fwrite(fid, [uint8('FB27ENC1'), u16(numel(w)), w, u16(numel(v)), v, c], 'uint8');
fclose(fid);
end
