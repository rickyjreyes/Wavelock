"""Reproduce bounded native diagnostics and timing controls: python -m scripts.native_crypto_v2_benchmark."""
import ast
import hashlib
import json
import platform
from pathlib import Path
import statistics
import subprocess
import time

from wavelock.native_crypto.core import native_hash
from wavelock.native_crypto_v1.hash_research import hash384
from wavelock.native_crypto_v1 import mlkem_control
from wavelock.native_crypto import symmetric
from wavelock.native_crypto_v2 import candidate_hash, siv, audit, trapdoor


def time_ms(fn, n=5):
    values=[]
    for _ in range(n):
        start=time.perf_counter()
        fn()
        values.append((time.perf_counter()-start)*1000)
    return round(statistics.median(values),6)


def inventory():
    root=Path(__file__).resolve().parents[1]
    packages={"hashlib","hmac","cryptography","blake3","Crypto","nacl","oqs","pqcrypto"}
    result=[]
    paths=subprocess.check_output(["git","ls-files","--cached","--others","--exclude-standard","*.py"],cwd=root,text=True).splitlines()
    for relative in sorted(set(paths)):
        p=root/relative
        found=set()
        try:
            tree=ast.parse(p.read_text(encoding="utf-8"))
        except (SyntaxError,UnicodeError) as exc:
            result.append({"path":relative,"parse_error":str(exc)})
            continue
        for n in ast.walk(tree):
            if isinstance(n,ast.Import):
                found.update(a.name for a in n.names if a.name.split(".")[0] in packages)
            elif isinstance(n,ast.ImportFrom) and n.module and n.module.split(".")[0] in packages:
                found.add(n.module+":"+",".join(a.name for a in n.names))
        if found:
            result.append({"path":relative,"imports":sorted(found),
                           "scope":"package" if relative.startswith("wavelock/") else
                           "tests" if relative.startswith("tests/") else "research_or_tooling"})
    return result


def main():
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
    from cryptography.hazmat.primitives.asymmetric import x25519, ec, rsa
    data=bytes(1024); key=bytes(range(32)); nonce=bytes(12)
    pk,sk=trapdoor.generate(8); y=pk.evaluate(tuple(range(8)))
    x=x25519.X25519PrivateKey.generate(); xp=x25519.X25519PrivateKey.generate().public_key()
    e=ec.generate_private_key(ec.SECP256R1()); ep=ec.generate_private_key(ec.SECP256R1()).public_key()
    result={
        "environment":platform.platform()+" Python "+platform.python_version(),
        "median_ms_5_calls":{
            "native256_1KiB":time_ms(lambda:native_hash(data)),
            "native384_1KiB":time_ms(lambda:hash384(data)),
            "candidate_c384_1KiB":time_ms(lambda:candidate_hash.hash384(data)),
            "sha256_1KiB":time_ms(lambda:hashlib.sha256(data).digest()),
            "shake256_384_1KiB":time_ms(lambda:hashlib.shake_256(data).digest(48)),
            "native_etm_seal_1KiB":time_ms(lambda:symmetric.seal(key,data)),
            "native_siv_seal_1KiB":time_ms(lambda:siv.seal(key,data)),
            "aes256_gcm_seal_1KiB":time_ms(lambda:AESGCM(key).encrypt(nonce,data,None)),
            "chacha20poly1305_seal_1KiB":time_ms(lambda:ChaCha20Poly1305(key).encrypt(nonce,data,None)),
            "x25519_exchange":time_ms(lambda:x.exchange(xp)),
            "p256_ecdh_exchange":time_ms(lambda:e.exchange(ec.ECDH(),ep)),
            "rsa2048_keygen":time_ms(lambda:rsa.generate_private_key(public_exponent=65537,key_size=2048)),
            "rejected_causal_private_inverse_n8":time_ms(lambda:sk.invert(y)),
            "rejected_causal_public_inverse_n8":time_ms(lambda:trapdoor.public_inverse(pk,y)),
        },
        "truncated_collision":audit.truncated_collision(),
        "avalanche":audit.avalanche(),
        "import_inventory":inventory(),
        "scope":"Timing samples and bounded diagnostics only. No security conclusion."
    }
    try:
        secret,public=mlkem_control.generate()
        shared,ciphertext=mlkem_control.encapsulate(public)
        result["median_ms_5_calls"].update({
            "mlkem768_keygen":time_ms(mlkem_control.generate),
            "mlkem768_encapsulate":time_ms(lambda:mlkem_control.encapsulate(public)),
            "mlkem768_decapsulate":time_ms(lambda:mlkem_control.decapsulate(secret,ciphertext)),
        })
    except (ImportError,RuntimeError):
        result["mlkem768"]="backend unavailable"
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
