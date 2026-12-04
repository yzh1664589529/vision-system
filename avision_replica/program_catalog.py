"""Program discovery and authorized working-copy lifecycle, independent of Qt."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import uuid
import xml.etree.ElementTree as ET

from access_control import AccessError
from engine import ProgramSpec, load_program
from recipe_editor import COPY_MARKER, create_working_copy, is_working_copy


_TRASH = ".avision-trash"
_MAX_JSON = 16384
_ERROR = "\u7a0b\u5e8f\u76ee\u5f55\u914d\u7f6e\u65e0\u6548\u6216\u65e0\u6cd5\u8bbf\u95ee"


@dataclass(frozen=True)
class ProgramEntry:
    path: Path
    name: str
    modified: float
    created: float


def _absolute(path):
    try:
        path = Path(path)
        if "\0" in str(path):
            raise ValueError("Null path")
        return Path(os.path.abspath(path))
    except (TypeError, ValueError, OSError):
        raise ValueError("\u7a0b\u5e8f\u8def\u5f84\u65e0\u6548") from None


def _plain(path, *, missing=False):
    """Inspect every ancestor before resolving or traversing a Windows junction."""
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if missing and part == path:
                return None
            raise ValueError("\u8def\u5f84\u4e0d\u5b58\u5728") from None
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & 0x400):
            raise ValueError("\u4e0d\u5141\u8bb8\u94fe\u63a5\u6216\u91cd\u89e3\u6790\u8def\u5f84")
        if part != path and not stat.S_ISDIR(info.st_mode):
            raise ValueError("\u7236\u8def\u5f84\u4e0d\u662f\u76ee\u5f55")
    return info


def _directory(path):
    info = _plain(path)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("\u8bf7\u9009\u62e9\u7a0b\u5e8f\u76ee\u5f55")
    return path


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def _read_json(path):
    info = _plain(path)
    if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_JSON:
        raise ValueError("Invalid JSON file")
    with path.open("rb") as stream:
        raw = stream.read(_MAX_JSON + 1)
    if len(raw) > _MAX_JSON:
        raise ValueError("Oversized JSON")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
    if not isinstance(data, dict):
        raise ValueError("Invalid JSON object")
    return data


def _copy_metadata(path):
    data = _read_json(path.parent / COPY_MARKER)
    if (type(data.get("format")) is not int or data["format"] != 1
            or not isinstance(data.get("source"), str)
            or not isinstance(data.get("copy"), str)
            or not Path(data["source"]).is_absolute()
            or not Path(data["copy"]).is_absolute()
            or not is_working_copy(path)):
        raise ValueError("\u5de5\u4f5c\u526f\u672c\u6807\u8bb0\u65e0\u6548")
    return data


def _copy_runtime(path):
    # Older editor-created copies only record their source; follow that chain.
    visited = set()
    for _ in range(32):
        if path in visited:
            raise ValueError("\u5de5\u4f5c\u526f\u672c\u6765\u6e90\u5faa\u73af")
        visited.add(path)
        marker = path.parent / COPY_MARKER
        if _plain(marker, missing=True) is None:
            return next((parent.parent for parent in path.parents
                         if parent.name.casefold() == "prog"), None)
        data = _copy_metadata(path)
        if data.get("runtime_root") is not None:
            runtime = data["runtime_root"]
            if not isinstance(runtime, str) or not Path(runtime).is_absolute():
                raise ValueError("Invalid model runtime")
            return _absolute(runtime)
        source = _absolute(data["source"])
        inferred = next((parent.parent for parent in source.parents
                         if parent.name.casefold() == "prog"), None)
        if inferred is not None:
            return inferred
        # An empty recipe's provenance is intentionally a nonexistent seed.
        try:
            _plain(source)
        except ValueError:
            return None
        path = source
    raise ValueError("\u5de5\u4f5c\u526f\u672c\u6765\u6e90\u5c42\u6570\u8fc7\u591a")


def _tree_files(folder):
    """Validate all entries before copying or moving a complete recipe directory."""
    _directory(folder)
    files = []
    for child in folder.iterdir():
        info = _plain(child)
        if stat.S_ISDIR(info.st_mode):
            files.extend(_tree_files(child))
        elif stat.S_ISREG(info.st_mode):
            files.append(child)
        else:
            raise ValueError("\u7a0b\u5e8f\u4e2d\u542b\u4e0d\u652f\u6301\u7684\u6587\u4ef6")
    return files


def _identity(path):
    info = _plain(path)
    return info.st_dev, info.st_ino


def _cleanup_owned(folder, identity):
    # Never follow a replaced staging directory, junction, or linked descendant.
    try:
        if _identity(folder) != identity:
            return
        _tree_files(folder)
        for current, directories, files in os.walk(folder, topdown=False, followlinks=False):
            current = Path(current)
            if not current.is_relative_to(folder):
                return
            _directory(current)
            for name in files:
                path = current / name
                _plain(path)
                path.unlink()
            for name in directories:
                path = current / name
                _directory(path)
                path.rmdir()
        folder.rmdir()
    except (OSError, ValueError):
        # Retain an unverified leftover rather than deleting another owner's files.
        pass


class ProgramCatalog:
    def __init__(self, root, *, settings_path=None, access=None):
        self._mutex = threading.RLock()
        self._access = access
        self._settings_path = _absolute(settings_path) if settings_path is not None else None
        self._root = _absolute(root)
        self._settings_error = None
        self._scan_error = None
        self._configuration_error = None
        if self._settings_path is not None:
            try:
                if _plain(self._settings_path, missing=True) is not None:
                    saved = _read_json(self._settings_path)
                    if (set(saved) != {"format", "root"}
                            or type(saved["format"]) is not int or saved["format"] != 1
                            or not isinstance(saved["root"], str)
                            or not Path(saved["root"]).is_absolute()):
                        raise ValueError("Invalid saved catalog")
                    self._root = _absolute(saved["root"])
            except (OSError, ValueError, RecursionError):
                self._settings_error = _ERROR
        try:
            self._root = self._normalize_root(self._root)
        except (OSError, ValueError):
            pass
        self._check_root()

    @staticmethod
    def _normalize_root(path):
        path = _absolute(path)
        info = _plain(path)
        if stat.S_ISREG(info.st_mode) and path.name.casefold() == "prog.xml":
            path = path.parent
        return _directory(path)

    @property
    def root(self):
        with self._mutex:
            return self._root

    @property
    def access(self):
        return self._access

    @property
    def configuration_error(self):
        with self._mutex:
            self._check_root()
            return self._configuration_error

    def _check_root(self):
        self._configuration_error = self._settings_error or self._scan_error
        if self._configuration_error is None:
            try:
                _directory(self._root)
                # Opening a directory also exposes permissions that stat cannot.
                with os.scandir(self._root):
                    pass
            except (OSError, ValueError):
                self._configuration_error = _ERROR
        return self._configuration_error is None

    def _require_root(self):
        if not self._check_root():
            raise ValueError(self._configuration_error)

    def _authorize(self, generation=None):
        if self._access is None:
            raise AccessError("\u8bf7\u5148\u9a8c\u8bc1\u7ba1\u7406\u5458\u5bc6\u7801")
        token = self._access.generation if generation is None else generation
        self._access.require_admin(token)
        return token

    def entries(self):
        with self._mutex:
            self._scan_error = None
            if not self._check_root():
                return []
            result = []

            def visit(folder):
                for path in folder.iterdir():
                    if path.name.startswith("."):
                        continue
                    info = path.lstat()
                    if (stat.S_ISLNK(info.st_mode)
                            or getattr(info, "st_file_attributes", 0) & 0x400):
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        visit(path)
                    elif stat.S_ISREG(info.st_mode) and path.name.casefold() == "prog.xml":
                        result.append(ProgramEntry(
                            path, path.parent.name, float(info.st_mtime),
                            float(getattr(info, "st_birthtime", info.st_ctime)),
                        ))

            try:
                visit(self._root)
            except (OSError, ValueError):
                self._scan_error = self._configuration_error = _ERROR
                return []
            return sorted(result, key=lambda item: (item.name.casefold(), str(item.path).casefold()))

    def _recipe_path(self, path):
        self._require_root()
        path = _absolute(path)
        if (not path.is_relative_to(self._root) or path.name.casefold() != "prog.xml"
                or any(part.startswith(".") for part in path.relative_to(self._root).parts)):
            raise ValueError("\u7a0b\u5e8f\u5fc5\u987b\u4f4d\u4e8e\u5f53\u524d\u7a0b\u5e8f\u76ee\u5f55")
        info = _plain(path)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("\u7a0b\u5e8f\u6587\u4ef6\u65e0\u6548")
        return path

    @staticmethod
    def _load_source(path):
        info = _plain(path)
        if path.name.casefold() != "prog.xml" or not stat.S_ISREG(info.st_mode):
            raise ValueError("\u8bf7\u9009\u62e9Prog.xml\u7a0b\u5e8f\u6587\u4ef6")
        try:
            program = load_program(path)
            marker = path.parent / COPY_MARKER
            if _plain(marker, missing=True) is not None:
                runtime = _copy_runtime(path)
                if runtime is not None:
                    program.runtime_root = runtime
            return program
        except (ET.ParseError, OSError, ValueError, TypeError, RecursionError):
            raise ValueError("\u65e0\u6cd5\u8bfb\u53d6\u7a0b\u5e8f\u6216\u5de5\u4f5c\u526f\u672c\u4fe1\u606f") from None

    def load(self, path):
        with self._mutex:
            return self._load_source(self._recipe_path(path))

    def set_root(self, path, generation=None):
        with self._mutex:
            token = self._authorize(generation)
            root = self._normalize_root(path)
            if self._settings_path is not None:
                settings = self._settings_path
                _plain(settings, missing=True)
                temporary = None
                try:
                    self._authorize(token)
                    descriptor, name = tempfile.mkstemp(
                        prefix=".avision-settings-", suffix=".tmp", dir=settings.parent)
                    temporary = Path(name)
                    raw = json.dumps({"format": 1, "root": str(root)}, ensure_ascii=True)
                    with os.fdopen(descriptor, "wb") as stream:
                        stream.write(raw.encode("utf-8"))
                        stream.flush()
                        os.fsync(stream.fileno())
                    _directory(root)
                    _plain(settings, missing=True)
                    self._authorize(token)
                    os.replace(temporary, settings)
                finally:
                    if temporary is not None:
                        try:
                            _plain(temporary)
                            temporary.unlink()
                        except (OSError, ValueError):
                            pass
            else:
                self._authorize(token)
            self._root = root
            self._settings_error = None
            self._scan_error = None
            self._configuration_error = None

    @staticmethod
    def _validate_name(name):
        if (not isinstance(name, str) or not name or name != name.strip()
                or name.startswith(".") or name.endswith(".")
                or re.search(r'[\x00-\x1f<>:"/\\|?*]', name)):
            raise ValueError("\u7a0b\u5e8f\u540d\u79f0\u542b\u65e0\u6548\u5b57\u7b26")
        try:
            if len(name.encode("utf-16-le")) > 510:
                raise ValueError("Name too long")
        except (UnicodeError, ValueError):
            raise ValueError("\u7a0b\u5e8f\u540d\u79f0\u8fc7\u957f\u6216\u65e0\u6548") from None
        stem = name.split(".", 1)[0].rstrip(" ").upper()
        if stem in {"CON", "PRN", "AUX", "NUL", "CLOCK$", "CONIN$", "CONOUT$"} or re.fullmatch(
                r"(COM|LPT)[1-9\u00b9\u00b2\u00b3]", stem):
            raise ValueError("\u7a0b\u5e8f\u540d\u79f0\u4e0d\u80fd\u4f7f\u7528\u7cfb\u7edf\u4fdd\u7559\u540d")

    def _destination(self, name):
        self._require_root()
        destination = self._root / name
        if any(child.name.casefold() == name.casefold() for child in self._root.iterdir()):
            raise ValueError("\u7a0b\u5e8f\u540d\u79f0\u5df2\u5b58\u5728")
        _plain(destination, missing=True)
        return destination

    @staticmethod
    def _empty_recipe(path):
        fields = ["{" + uuid.uuid4().hex + "}", "1", "1", "1", "0",
                  "1", "1", "0.5", "0.5", "0", "0", "1", "1", "AVERAGE", "PRIMAL"]
        fields += ["255", "0"] + ["0"] * 8 + ["255", "0"] + ["0"] * 8
        root = ET.Element("boardInfo")
        component = ET.SubElement(root, "component", {
            "appData": "{" + uuid.uuid4().hex + "},0,0,0,1,1,1,0,0,0,0,1,0",
        })
        ET.SubElement(component, "window", {
            "appData": ",".join(fields), "replicaEnabled": "1", "replicaDraft": "1"})
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

    def create(self, name, source=None, generation=None):
        with self._mutex:
            token = self._authorize(generation)
            self._validate_name(name)
            destination = self._destination(name)
            source_path, runtime = None, None
            if source is not None:
                source_path = _absolute(source.path if isinstance(source, ProgramSpec) else source)
                source_program = self._load_source(source_path)
                runtime = (source.runtime_root if isinstance(source, ProgramSpec)
                           and source.runtime_root is not None else source_program.runtime_root)
                _tree_files(source_path.parent)
            # Root-level recipes require staging outside their own source tree.
            staging_parent = (self._root.parent if source_path is not None
                              and self._root.is_relative_to(source_path.parent) else self._root)
            _directory(staging_parent)
            self._authorize(token)
            staging = Path(tempfile.mkdtemp(prefix=".avision-stage-", dir=staging_parent))
            identity = _identity(staging)
            try:
                working = staging / "recipe"
                self._authorize(token)
                if source_path is not None:
                    editor = create_working_copy(source_path, working)
                    staged_recipe = editor.path
                else:
                    working.mkdir()
                    staged_recipe = working / "Prog.xml"
                    self._authorize(token)
                    self._empty_recipe(staged_recipe)
                self._authorize(token)
                # Relocation changes the existing helper's absolute copy marker.
                marker = {"format": 1, "source": str(source_path or staging / "empty" / "Prog.xml"),
                          "copy": str(destination / "Prog.xml")}
                if runtime is not None:
                    marker["runtime_root"] = str(_absolute(runtime))
                _plain(working / COPY_MARKER, missing=True)
                with (working / COPY_MARKER).open("w", encoding="utf-8") as stream:
                    json.dump(marker, stream, ensure_ascii=True, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                load_program(staged_recipe)
                _tree_files(working)
                self._destination(name)
                self._authorize(token)
                os.rename(working, destination)
            finally:
                _cleanup_owned(staging, identity)
            return self.load(destination / "Prog.xml")

    @staticmethod
    def _hide(folder):
        if os.name == "nt":
            import ctypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            setter = kernel.SetFileAttributesW
            setter.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32]
            setter.restype = ctypes.c_int
            attributes = getattr(folder.stat(), "st_file_attributes", 0)
            if not setter(str(folder), attributes | stat.FILE_ATTRIBUTE_HIDDEN):
                raise OSError(ctypes.get_last_error(), "Cannot hide archive directory")

    def delete(self, path, *, current_path=None, generation=None):
        with self._mutex:
            token = self._authorize(generation)
            path = self._recipe_path(path)
            folder = path.parent
            if folder == self._root:
                raise ValueError("\u4e0d\u80fd\u5220\u9664\u7a0b\u5e8f\u6839\u76ee\u5f55")
            if current_path is not None:
                current = _absolute(current_path)
                if current.is_relative_to(folder) or current.resolve().is_relative_to(folder):
                    raise ValueError("\u4e0d\u80fd\u5220\u9664\u5f53\u524d\u8fd0\u884c\u7a0b\u5e8f")
            self._require_archivable(path)
            original_identity = _identity(folder)
            trash = self._root / _TRASH
            existing = _plain(trash, missing=True)
            self._authorize(token)
            if existing is None:
                trash.mkdir()
            _directory(trash)
            self._authorize(token)
            self._hide(trash)
            archive = trash / f"{folder.name}-{uuid.uuid4().hex}"
            _plain(archive, missing=True)
            self._recipe_path(path)
            self._require_archivable(path)
            _directory(trash)
            if _identity(folder) != original_identity:
                raise ValueError("\u5de5\u4f5c\u526f\u672c\u5df2\u66f4\u6539\uff0c\u8bf7\u5237\u65b0")
            self._authorize(token)
            os.rename(folder, archive)
            return archive

    @staticmethod
    def _require_archivable(path):
        files = _tree_files(path.parent)
        if any(item.name.casefold() == "prog.xml" and item != path for item in files):
            raise ValueError("\u76ee\u5f55\u5185\u8fd8\u6709\u5176\u4ed6\u7a0b\u5e8f\uff0c\u4e0d\u80fd\u6574\u4f53\u5220\u9664")
        _copy_metadata(path)
