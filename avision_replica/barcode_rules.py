"""Atomic, versioned workstation barcode rules; product input is never saved."""

import json
import os
from pathlib import Path
import stat
import uuid


DEFAULT_RULES = (False, False, 1, 1000, False, 16, "")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate barcode rule field")
        result[key] = value
    return result


def validate_rules(rules):
    if not isinstance(rules, (tuple, list)) or len(rules) != 7:
        raise ValueError("Invalid barcode rules")
    if any(type(rules[index]) is not bool for index in (0, 1, 4)):
        raise ValueError("Barcode switches must be boolean")
    if any(type(rules[index]) is not int or not 1 <= rules[index] <= 10000
           for index in (2, 3, 5)):
        raise ValueError("Barcode positions and lengths must be integers in 1..10000")
    if not isinstance(rules[6], str) or len(rules[6]) > 10000:
        raise ValueError("Invalid required barcode text")
    return tuple(rules)


class BarcodeRuleStore:
    def __init__(self, path):
        self.path = Path(path)
        self._loaded = False
        self._original = None

    def _read(self):
        try:
            info = self.path.lstat()
        except FileNotFoundError:
            return None
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1
                or getattr(info, "st_file_attributes", 0) & 0x400
                or info.st_size > 65536):
            raise ValueError("Invalid barcode configuration file")
        with self.path.open("rb") as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            raise ValueError("Barcode configuration is too large")
        return data

    def load(self):
        self._original = self._read()
        self._loaded = True
        if self._original is None:
            return DEFAULT_RULES
        try:
            data = json.loads(self._original.decode("utf-8"), object_pairs_hook=_unique_object)
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise ValueError("Invalid barcode configuration") from exc
        if (not isinstance(data, dict) or set(data) != {"format", "rules"}
                or type(data["format"]) is not int or data["format"] != 1):
            raise ValueError("Unsupported barcode configuration format")
        return validate_rules(data["rules"])

    def check_unchanged(self):
        if not self._loaded or self._read() != self._original:
            raise ValueError("Barcode configuration changed; restart before saving")

    def save(self, rules, *, before_commit=None):
        rules = validate_rules(rules)
        self.check_unchanged()
        payload = json.dumps({"format": 1, "rules": rules}, ensure_ascii=True, indent=2).encode("utf-8")
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            self.check_unchanged()
            if before_commit is not None:
                before_commit()
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self._original = payload
