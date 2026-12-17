"""Offline integrity check for the extracted files, or pass the original ZIP."""
import sys, hashlib, zipfile
from pathlib import Path
root = Path(__file__).resolve().parent


def verify(fetch):
    count = 0
    for row in fetch("SHA256SUMS").decode("ascii").splitlines():
        if not row.strip() or row.startswith("#"):
            continue
        digest, name = row.split("  ",1)
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        raw = fetch(name)
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise RuntimeError("Checksum mismatch " + name)
        if name.endswith(".py"):
            compile(raw, name, "exec")
        count += 1
    if count<10:
        raise ValueError("Manifest incomplete")
    print("SHA-256 and Python compilation passed for the release.",count,"payloads")


if __name__ == "__main__":
    if len(sys.argv)==2:
        with zipfile.ZipFile(sys.argv[1]) as z:
            bad = z.testzip()
            if bad is not None:
                raise RuntimeError(bad)
            verify(z.read)
    else:
        verify(lambda name:(root/name).read_bytes())
