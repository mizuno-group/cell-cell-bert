"""Minimal reader for R ``.rda`` files (XDR, gzip / bzip2 / xz) with the standard library only.

Used for ``CellChatDB.mouse.rda``. Supports NULL, character / integer / double / logical vectors, lists, pairlists,
attributes, references, environments and ALTREP (compact_intseq, compact_realseq, wrap_*, deferred_string).
A data.frame becomes ``{column: list}`` and a factor its level strings; any other type raises an error.

@Author: Mei Yoshikawa
"""

import bz2
import gzip
import lzma
import struct

NA_INT = -2147483648


class _R:
    def __init__(self, buf):
        self.b, self.i, self.refs = buf, 0, []

    def int(self):
        v = struct.unpack_from(">i", self.b, self.i)[0]
        self.i += 4
        return v

    def bytes(self, n):
        v = self.b[self.i:self.i + n]
        self.i += n
        return v

    def length(self):
        n = self.int()
        if n == -1:
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        return n

    def item(self):
        flags = self.int()
        t = flags & 0xFF
        has_attr, has_tag = bool(flags & (1 << 9)), bool(flags & (1 << 10))
        if t in (254, 242, 241, 253, 251, 252, 247):   # NULL, environments, missing argument
            return None
        if t == 255:   # REFSXP
            idx = flags >> 8
            if idx == 0:
                idx = self.int()
            return self.refs[idx - 1]
        if t == 1:   # SYMSXP
            s = self.item()
            self.refs.append(("sym", s))
            return ("sym", s)
        if t in (2, 3, 5, 6, 17):   # pairlists
            attr = self.item() if has_attr else None
            tag = self.item() if has_tag else None
            car = self.item()
            cdr = self.item()
            node = [(tag[1] if tag else None, car)]
            if isinstance(cdr, PairList):
                node += cdr.items
            return PairList(node, attr)
        if t == 4:   # ENVSXP
            env = ("env",)
            self.refs.append(env)
            self.int()
            for _ in range(4):
                self.item()
            return env
        if t == 9:   # CHARSXP
            n = self.int()
            return None if n == -1 else self.bytes(n).decode("utf-8")
        if t in (10, 13):
            n = self.length()
            v = list(struct.unpack_from(f">{n}i", self.b, self.i))
            self.i += 4 * n
            v = [None if x == NA_INT else x for x in v]
        elif t == 14:
            n = self.length()
            v = list(struct.unpack_from(f">{n}d", self.b, self.i))
            self.i += 8 * n
        elif t in (16, 19, 20):
            n = self.length()
            v = [self.item() for _ in range(n)]
        elif t == 238:   # ALTREP
            info = self.item()
            state = self.item()
            attr = self.item()
            cls = info.items[0][1][1]
            if cls == "compact_intseq":
                n, start, step = (int(x) for x in state)
                v = list(range(start, start + n * step, step))
            elif cls == "compact_realseq":
                n, start, step = state
                v = [start + k * step for k in range(int(n))]
            elif cls.startswith("wrap_"):
                v = state[0]
                v = v.value if isinstance(v, RObj) else v
            elif cls == "deferred_string":
                src = state.items[0][1]
                src = src.value if isinstance(src, RObj) else src
                v = [str(int(x)) if float(x).is_integer() else repr(x) for x in src]
            else:
                raise ValueError(f"Unsupported ALTREP: {cls}")
            return RObj(v, attr.as_dict() if isinstance(attr, PairList) else {})
        else:
            raise ValueError(f"Unsupported SEXP type: {t}")
        attr = self.item() if has_attr else None
        return RObj(v, attr.as_dict() if isinstance(attr, PairList) else {})


class PairList:
    def __init__(self, items, attr):
        self.items, self.attr = items, attr

    def as_dict(self):
        return {k: v for k, v in self.items}


class RObj:
    def __init__(self, value, attrs):
        self.value, self.attrs = value, attrs

    def __iter__(self):
        return iter(self.value)

    def __getitem__(self, k):
        return self.value[k]


def to_python(obj):
    """data.frame -> {column: list}, named list -> dict, factor -> list of level strings."""
    if not isinstance(obj, RObj):
        return obj
    cls = obj.attrs.get("class")
    cls = list(cls.value) if isinstance(cls, RObj) else []
    if "factor" in cls:
        lv = obj.attrs["levels"].value
        return [None if x is None else lv[x - 1] for x in obj.value]
    names = obj.attrs.get("names")
    if isinstance(obj.value, list) and names is not None and all(isinstance(x, (RObj, type(None))) for x in obj.value):
        out = {n: to_python(x) for n, x in zip(names.value, obj.value)}
        if "data.frame" in cls:
            rn = obj.attrs["row.names"].value
            out["_rownames"] = [str(x) for x in rn]   # automatic row names are stored as c(NA, -n)
        return out
    return obj.value


def read_rda(path):
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        buf = gzip.decompress(raw)
    elif raw[:3] == b"BZh":
        buf = bz2.decompress(raw)
    elif raw[:6] == b"\xfd7zXZ\x00":
        buf = lzma.decompress(raw)
    else:
        raise ValueError(f"Unsupported compression: {raw[:6]!r}")
    if buf[:5] not in (b"RDX2\n", b"RDX3\n") or buf[5:7] != b"X\n":
        raise ValueError(f"Not an XDR .rda file: {buf[:7]!r}")
    r = _R(buf)
    r.i = 7
    version = r.int()
    r.int()
    r.int()
    if version == 3:
        r.bytes(r.int())
    top = r.item()
    return {k: to_python(v) for k, v in top.items}
