"""Envelope encryption used for submissions and the hidden test data.

File format (all integers big-endian):
    b"FB27ENC1"                  8-byte magic
    uint16  key_len              length of the RSA-wrapped AES key
    bytes   wrapped_key          RSA-OAEP (SHA-1, MGF1-SHA-1) of a 32-byte AES key
    uint16  iv_len               length of the GCM nonce (12)
    bytes   iv
    bytes   ciphertext || tag    AES-256-GCM, 16-byte tag appended

SHA-1 OAEP is used because it is the padding MATLAB's built-in Java supports
without extra setup ("RSA/ECB/OAEPWithSHA-1AndMGF1Padding"). It is still secure
for key wrapping.

Anyone can encrypt with submit/public_key.pem. Only the scoring workflow, which
holds the private key as the SCORING_PRIVATE_KEY secret, can decrypt.
"""

import os
import struct

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"FB27ENC1"
_OAEP = padding.OAEP(mgf=padding.MGF1(hashes.SHA1()), algorithm=hashes.SHA1(), label=None)


class DecryptError(Exception):
    pass


def encrypt(plaintext: bytes, public_key_pem: bytes) -> bytes:
    pub = serialization.load_pem_public_key(public_key_pem)
    key = AESGCM.generate_key(bit_length=256)
    iv = os.urandom(12)
    ct = AESGCM(key).encrypt(iv, plaintext, None)
    wrapped = pub.encrypt(key, _OAEP)
    return MAGIC + struct.pack(">H", len(wrapped)) + wrapped + struct.pack(">H", len(iv)) + iv + ct


def decrypt(blob: bytes, private_key_pem: bytes) -> bytes:
    try:
        if blob[:8] != MAGIC:
            raise DecryptError("not an FB27 encrypted file (bad header)")
        pos = 8
        (klen,) = struct.unpack(">H", blob[pos:pos + 2]); pos += 2
        wrapped = blob[pos:pos + klen]; pos += klen
        (ivlen,) = struct.unpack(">H", blob[pos:pos + 2]); pos += 2
        iv = blob[pos:pos + ivlen]; pos += ivlen
        priv = serialization.load_pem_private_key(private_key_pem, password=None)
        key = priv.decrypt(wrapped, _OAEP)
        return AESGCM(key).decrypt(iv, blob[pos:], None)
    except DecryptError:
        raise
    except Exception as exc:  # never leak details of key material
        raise DecryptError("could not decrypt file (was it made with submit.m / submit.py "
                           "and the current public key?)") from exc
