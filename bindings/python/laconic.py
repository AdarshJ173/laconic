"""Python bindings for the Laconic codec (ctypes over liblaconic_wasm; no build step).

    >>> import laconic
    >>> lc = laconic.Laconic("tiny.lcm")
    >>> sms = lc.to_sms("Meet at the north ridge at 6, bring water")
    >>> lc.from_sms(sms)
    'Meet at the north ridge at 6, bring water'

Build the library once with `cargo build --release -p laconic-wasm`, or point the
LACONIC_LIB environment variable at it.
"""
import ctypes
import json
import math
import os
import sys
from pathlib import Path

_ERRORS = {-1: "no model loaded", -2: "bad model file", -3: "text too long",
           -4: "corrupt or truncated payload", -5: "payload is for a different model"}


def _find_lib():
    if os.environ.get("LACONIC_LIB"):
        return os.environ["LACONIC_LIB"]
    name = {"darwin": "liblaconic_wasm.dylib", "win32": "laconic_wasm.dll"}.get(sys.platform, "liblaconic_wasm.so")
    for d in (Path(__file__).resolve().parents[2] / "target" / "release", Path.cwd() / "target" / "release"):
        if (d / name).exists():
            return str(d / name)
    return name  # let the dynamic loader search


class LaconicError(Exception):
    pass


class Laconic:
    """One loaded model. Not thread-safe: the library keeps per-thread state."""

    def __init__(self, model, lib=None):
        self._l = ctypes.CDLL(lib or _find_lib())
        P, N = ctypes.c_char_p, ctypes.c_size_t
        for f in ("lc_load", "lc_armor", "lc_dearmor", "lc_digest", "lc_analyze"):
            getattr(self._l, f).argtypes = [P, N]
        for f in ("lc_encode", "lc_decode"):
            getattr(self._l, f).argtypes = [P, N, ctypes.c_int32]
        self._l.lc_predict.argtypes = [P, N, ctypes.c_uint32]
        self._l.lc_out_ptr.restype = ctypes.POINTER(ctypes.c_ubyte)
        self._l.lc_out_len.restype = N
        self._l.lc_total.restype = ctypes.c_uint32
        data = Path(model).read_bytes() if not isinstance(model, (bytes, bytearray)) else bytes(model)
        self.info = json.loads(self._call("lc_load", data))

    def _call(self, fn, data, *extra):
        r = getattr(self._l, fn)(data, len(data), *extra)
        if r < 0:
            raise LaconicError(_ERRORS.get(r, f"error {r}"))
        return ctypes.string_at(self._l.lc_out_ptr(), self._l.lc_out_len())

    def encode(self, text: str, framed: bool = True) -> bytes:
        """Compress text to bytes. Framed output is never longer than the UTF-8 text plus 1."""
        return self._call("lc_encode", text.encode("utf-8"), int(framed))

    def decode(self, payload: bytes, framed: bool = True) -> str:
        return self._call("lc_decode", bytes(payload), int(framed)).decode("utf-8")

    def to_sms(self, text: str) -> str:
        """Compress and armour as GSM-safe text (127 bytes per 160-character SMS)."""
        return self._call("lc_armor", self.encode(text)).decode("ascii")

    def from_sms(self, sms: str) -> str:
        return self.decode(self._call("lc_dearmor", sms.encode("ascii")))

    def bits(self, text: str) -> list:
        """Information content of each byte of `text` (and the end mark), in bits."""
        raw = self._call("lc_analyze", text.encode("utf-8"))
        total = self._l.lc_total()
        freqs = [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw), 4)]
        return [math.log2(total / f) for f in freqs]

    def digest(self, text: str) -> str:
        """FNV-1a-64 over every logit: identical on every platform for the same model."""
        return self._call("lc_digest", text.encode("utf-8")).decode()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python laconic.py model.lcm 'message'")
    lc = Laconic(sys.argv[1])
    sms = lc.to_sms(sys.argv[2])
    assert lc.from_sms(sms) == sys.argv[2]
    print(sms)
    print(f"{len(sys.argv[2].encode())} bytes -> {len(lc.encode(sys.argv[2]))} bytes, "
          f"{sum(lc.bits(sys.argv[2])):.0f} bits of information", file=sys.stderr)
