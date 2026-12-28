"""已知目标码字时的逐位分析。盲提取不调用此函数。"""
from rswater.bch import encode


def word(uid):
    return "".join(map(str, encode(uid)))


def trace(pred, uid):
    expected = word(uid)
    raw = "".join(map(str, pred.bits))
    errors = sum(a != b for a, b in zip(expected, raw, strict=True))
    return dict(target=expected, bits=raw, fixed=word(pred.identifier) if pred.identifier else None,
                errors=errors, ber=round(100 * errors / 63, 3), identifier=pred.identifier,
                recovered=pred.identifier == uid, corrected=pred.decoded.corrected if pred.decoded else None,
                ties=int(pred.ties))
