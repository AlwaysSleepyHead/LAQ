"""EOS configuration merging without importing model or GPU dependencies."""
from numbers import Integral


def merge_eos_token_ids(*values):
    result = set()
    for value in values:
        if value is None:
            continue
        items = [value] if isinstance(value, Integral) else value
        for item in items:
            if item is None:
                continue
            if isinstance(item, bool) or not isinstance(item, Integral) or item < 0:
                raise ValueError(f"Invalid EOS token ID: {item!r}")
            result.add(int(item))
    return result
