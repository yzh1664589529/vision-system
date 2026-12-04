"""Password-gated application permissions with no Qt or third-party dependencies.

Share one AccessControl instance between the GUI and camera worker. Capture its
generation when queueing privileged work and call require_admin(generation) at
worker entry. That check releases its lock before the caller invokes an SDK;
already-started external operations are not cancelled by a subsequent lock.

This is an application-level boundary, not protection against a user who can
modify the executable or its configuration directory. Protect both with OS ACLs.
In particular, removal before a fresh process starts is indistinguishable from
first installation without a separately protected installation record.
"""

import base64
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import stat
import tempfile
import threading
import time


_ITERATIONS = 600000
_SALT_BYTES = 32
_KEY_BYTES = 32
_MAX_CONFIG_BYTES = 4096
_FIELDS = {"version", "kdf", "iterations", "salt", "verifier"}


class AccessError(ValueError):
    """A concise message safe to display in the application's UI."""


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate configuration field")
        result[key] = value
    return result


class AccessControl:
    def __init__(self, path, *, clock=time.monotonic, idle_seconds=600):
        if (isinstance(idle_seconds, bool)
                or not isinstance(idle_seconds, (int, float))
                or not 0 < idle_seconds < math.inf):
            raise AccessError("\u7a7a\u95f2\u8d85\u65f6\u5fc5\u987b\u662f\u6709\u9650\u6b63\u6570")
        if not callable(clock):
            raise AccessError("\u8ba1\u65f6\u914d\u7f6e\u65e0\u6548")
        try:
            self._path = Path(path).absolute()
            if "\0" in str(self._path):
                raise ValueError("Embedded null in configuration path")
        except (TypeError, ValueError, OSError):
            raise AccessError("\u6743\u9650\u914d\u7f6e\u8def\u5f84\u65e0\u6548") from None
        self._clock = clock
        self._idle_seconds = idle_seconds
        self._mutex = threading.RLock()
        self._seen_configuration = False
        self._configuration_error = None
        self._raw = None
        self._record = None
        self._admin = False
        self._last_activity = None
        self._generation = 0
        self._failures = 0
        self._retry_at = 0.0
        with self._mutex:
            self._check()

    @property
    def needs_setup(self):
        with self._mutex:
            self._check()
            return not self._seen_configuration and self._configuration_error is None

    @property
    def configuration_error(self):
        with self._mutex:
            self._check()
            return self._configuration_error

    @property
    def is_admin(self):
        with self._mutex:
            self._check()
            return self._admin

    @property
    def generation(self):
        with self._mutex:
            self._check()
            return self._generation

    def initialize(self, password, confirmation):
        with self._mutex:
            self._check()
            self._require_setup()
            encoded = self._validate_new_password(password, confirmation)
            record, raw = self._make_record(encoded)
            self._check()
            self._require_setup()
            self._publish(raw, first=True)
            self._accept_write(record, raw)
            self._start_session()

    def unlock(self, password):
        with self._mutex:
            self._check()
            self._require_configuration()
            original = self._raw
            self._verify_password(password)
            self._check()
            self._require_configuration()
            if self._raw != original:
                raise AccessError("\u6743\u9650\u914d\u7f6e\u5df2\u66f4\u6539\uff0c\u8bf7\u91cd\u65b0\u9a8c\u8bc1")
            self._start_session()

    def lock(self):
        with self._mutex:
            self._check()
            self._revoke()

    def touch(self):
        """Only deliberate administrator activity should refresh the timeout."""
        with self._mutex:
            now = self._check()
            if self._admin:
                self._last_activity = now

    def change_password(self, current, password, confirmation):
        with self._mutex:
            self._check()
            self._require_admin()
            generation = self._generation
            encoded = self._validate_new_password(password, confirmation)
            self._verify_password(current)
            record, raw = self._make_record(encoded)
            self._check()
            self._require_admin(generation)
            self._publish(raw, first=False)
            self._accept_write(record, raw)
            self._start_session()

    def require_admin(self, generation=None):
        """Check at worker entry; no lock is retained across caller SDK work."""
        with self._mutex:
            self._check()
            self._require_admin(generation)

    def _require_admin(self, generation=None):
        self._raise_configuration_error()
        if not self._admin:
            raise AccessError("\u8bf7\u5148\u9a8c\u8bc1\u7ba1\u7406\u5458\u5bc6\u7801")
        if generation is not None and (
                type(generation) is not int or generation != self._generation):
            raise AccessError("\u6388\u6743\u5df2\u5931\u6548\uff0c\u8bf7\u91cd\u65b0\u64cd\u4f5c")

    def _require_setup(self):
        self._raise_configuration_error()
        if self._seen_configuration:
            raise AccessError("\u7ba1\u7406\u5458\u5bc6\u7801\u5df2\u8bbe\u7f6e")

    def _require_configuration(self):
        self._raise_configuration_error()
        if self._record is None:
            raise AccessError("\u8bf7\u5148\u8bbe\u7f6e\u7ba1\u7406\u5458\u5bc6\u7801")

    def _raise_configuration_error(self):
        if self._configuration_error is not None:
            raise AccessError(self._configuration_error)

    def _revoke(self):
        self._admin = False
        self._last_activity = None
        self._generation += 1

    def _start_session(self):
        self._admin = True
        self._last_activity = self._clock()
        self._generation += 1
        self._failures = 0
        self._retry_at = 0.0

    def _fail_configuration(self, message):
        self._seen_configuration = True
        self._configuration_error = message
        self._record = None
        self._raw = None
        self._revoke()

    def _check(self):
        self._refresh_configuration()
        now = self._clock()
        if (self._admin
                and now - self._last_activity >= self._idle_seconds):
            self._revoke()
        return now

    def _refresh_configuration(self):
        # Errors are sticky for this instance: deleting a bad file is not setup.
        if self._configuration_error is not None:
            return
        try:
            info = self._path.lstat()
        except FileNotFoundError:
            if self._seen_configuration:
                self._fail_configuration(
                    "\u6743\u9650\u914d\u7f6e\u4e22\u5931\uff0c\u5df2\u7981\u6b62\u7ba1\u7406\u5458\u64cd\u4f5c")
            return
        except OSError:
            self._fail_configuration(
                "\u65e0\u6cd5\u8bfb\u53d6\u6743\u9650\u914d\u7f6e\uff0c\u5df2\u7981\u6b62\u7ba1\u7406\u5458\u64cd\u4f5c")
            return
        self._seen_configuration = True
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_CONFIG_BYTES:
            self._fail_configuration(
                "\u6743\u9650\u914d\u7f6e\u65e0\u6548\uff0c\u5df2\u7981\u6b62\u7ba1\u7406\u5458\u64cd\u4f5c")
            return
        try:
            with self._path.open("rb") as stream:
                raw = stream.read(_MAX_CONFIG_BYTES + 1)
        except OSError:
            self._fail_configuration(
                "\u65e0\u6cd5\u8bfb\u53d6\u6743\u9650\u914d\u7f6e\uff0c\u5df2\u7981\u6b62\u7ba1\u7406\u5458\u64cd\u4f5c")
            return
        if raw == self._raw:
            return
        try:
            record = self._parse_record(raw)
        except (ValueError, TypeError, KeyError, RecursionError):
            self._fail_configuration(
                "\u6743\u9650\u914d\u7f6e\u65e0\u6548\uff0c\u5df2\u7981\u6b62\u7ba1\u7406\u5458\u64cd\u4f5c")
            return
        if self._raw is not None:
            self._revoke()
        self._raw, self._record = raw, record

    @staticmethod
    def _parse_record(raw):
        if not raw or len(raw) > _MAX_CONFIG_BYTES:
            raise ValueError("Invalid configuration size")
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
        if not isinstance(data, dict) or set(data) != _FIELDS:
            raise ValueError("Invalid configuration fields")
        if (type(data["version"]) is not int or data["version"] != 1
                or data["kdf"] != "pbkdf2-hmac-sha256"
                or type(data["iterations"]) is not int
                or data["iterations"] != _ITERATIONS):
            raise ValueError("Unsupported verifier parameters")
        if not isinstance(data["salt"], str) or not isinstance(data["verifier"], str):
            raise ValueError("Invalid verifier encoding")
        salt = base64.b64decode(data["salt"], validate=True)
        verifier = base64.b64decode(data["verifier"], validate=True)
        if len(salt) != _SALT_BYTES or len(verifier) != _KEY_BYTES:
            raise ValueError("Invalid verifier length")
        return salt, verifier

    @staticmethod
    def _validate_new_password(password, confirmation):
        if not isinstance(password, str) or not 8 <= len(password) <= 128:
            raise AccessError("\u5bc6\u7801\u957f\u5ea6\u987b\u4e3a8\u81f3128\u4e2a\u5b57\u7b26")
        if not isinstance(confirmation, str) or password != confirmation:
            raise AccessError("\u4e24\u6b21\u8f93\u5165\u7684\u5bc6\u7801\u4e0d\u4e00\u81f4")
        try:
            return password.encode("utf-8")
        except UnicodeError:
            raise AccessError("\u5bc6\u7801\u5305\u542b\u65e0\u6548\u5b57\u7b26") from None

    @staticmethod
    def _make_record(encoded):
        salt = secrets.token_bytes(_SALT_BYTES)
        verifier = hashlib.pbkdf2_hmac("sha256", encoded, salt, _ITERATIONS,
                                     dklen=_KEY_BYTES)
        data = {
            "version": 1,
            "kdf": "pbkdf2-hmac-sha256",
            "iterations": _ITERATIONS,
            "salt": base64.b64encode(salt).decode("ascii"),
            "verifier": base64.b64encode(verifier).decode("ascii"),
        }
        raw = (json.dumps(data, sort_keys=True) + "\n").encode("ascii")
        return (salt, verifier), raw

    def _verify_password(self, password):
        if self._clock() < self._retry_at:
            raise AccessError("\u64cd\u4f5c\u8fc7\u4e8e\u9891\u7e41\uff0c\u8bf7\u7a0d\u540e\u91cd\u8bd5")
        valid = False
        if isinstance(password, str) and 8 <= len(password) <= 128:
            try:
                encoded = password.encode("utf-8")
            except UnicodeError:
                encoded = None
            if encoded is not None:
                salt, expected = self._record
                candidate = hashlib.pbkdf2_hmac("sha256", encoded, salt, _ITERATIONS,
                                               dklen=_KEY_BYTES)
                valid = hmac.compare_digest(candidate, expected)
        if not valid:
            self._failures = min(self._failures + 1, 6)
            self._retry_at = self._clock() + min(2 ** (self._failures - 1), 30)
            raise AccessError("\u7ba1\u7406\u5458\u5bc6\u7801\u9519\u8bef")

    def _publish(self, raw, *, first):
        temporary = None
        generation = self._generation
        try:
            descriptor, name = tempfile.mkstemp(
                prefix=f".{self._path.name}.", suffix=".tmp", dir=self._path.parent)
            temporary = Path(name)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            self._check()
            if first:
                self._require_setup()
                # Publish a complete file exclusively; never expose an empty target.
                if os.name == "nt":
                    # Windows rename refuses an existing target, including on USB volumes.
                    os.rename(temporary, self._path)
                else:
                    os.link(temporary, self._path)
            else:
                self._require_admin(generation)
                os.replace(temporary, self._path)
        except OSError:
            self._check()
            self._raise_configuration_error()
            raise AccessError("\u65e0\u6cd5\u4fdd\u5b58\u7ba1\u7406\u5458\u5bc6\u7801\uff0c\u8bf7\u68c0\u67e5\u6587\u4ef6\u6743\u9650") from None
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def _accept_write(self, record, raw):
        self._seen_configuration = True
        self._record, self._raw = record, raw
        self._check()
        self._raise_configuration_error()
        if self._raw != raw:
            raise AccessError("\u6743\u9650\u914d\u7f6e\u5df2\u66f4\u6539\uff0c\u8bf7\u91cd\u65b0\u9a8c\u8bc1")
