"""Organizers only: make a new scoring key pair.

    python scoring/make_keys.py

Writes submit/public_key.pem (commit it, it is safe to share) and
~/SCORING_PRIVATE_KEY.txt (paste its whole contents into the repo secret
SCORING_PRIVATE_KEY, then delete the file). After changing keys, re-encrypt the
hidden runs and ask everyone to resubmit.
"""
import os

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
pub_path = os.path.join(ROOT, "submit", "public_key.pem")
with open(pub_path, "wb") as f:
    f.write(key.public_key().public_bytes(serialization.Encoding.PEM,
                                          serialization.PublicFormat.SubjectPublicKeyInfo))
priv_path = os.path.join(os.path.expanduser("~"), "SCORING_PRIVATE_KEY.txt")
fd = os.open(priv_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "wb") as f:
    f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                              serialization.NoEncryption()))
print(f"Public key:  {pub_path} (commit this)")
print(f"Private key: {priv_path}\n  -> paste into Settings > Secrets and variables > Actions > "
      "SCORING_PRIVATE_KEY, then delete it.")
