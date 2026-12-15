"""Encrypt a file with the competition public key (for maintainers adding hidden test runs).

    python scoring/encrypt_file.py hidden_run1.csv scoring/hidden/hidden_run1.csv.enc

Only the scoring workflow can decrypt the result. Never commit the plain .csv.
MATLAB users can do the same with submit/fb27_encrypt.m.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fb27crypto  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    with open(os.path.join(ROOT, "submit", "public_key.pem"), "rb") as f:
        pub = f.read()
    with open(src, "rb") as f:
        blob = fb27crypto.encrypt(f.read(), pub)
    with open(dst, "wb") as f:
        f.write(blob)
    print(f"wrote {dst} ({len(blob):,} bytes)")
