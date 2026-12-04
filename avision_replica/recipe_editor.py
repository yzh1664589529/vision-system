"""Lossless field edits on explicitly created offline working copies."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import tempfile
import uuid
from xml.dom import minidom
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from engine import IMAGE_EXTENSIONS, ProgramSpec, load_program, read_image, write_image
from recipe_geometry import parse_extensions, roi_angle, validate_rotated_roi
from algorithm_registry import (
    ALGORITHM_REGISTRY, default_extensions, relative_asset, validate_extensions,
    validate_geometry, validate_color_preprocess,
)
from yolo_inference import parse_yolo_config, yolo_app_data_defaults
from item_presets import preset_configuration


@dataclass(frozen=True)
class TemplateSnapshot:
    image: np.ndarray
    mask: np.ndarray | None
    fingerprint: str
    image_bytes: bytes
    mask_bytes: bytes | None
    mask_suffix: str


COPY_MARKER = ".avision-working-copy.json"
MATCH_PARAMETERS = {
    "AVERAGE": {0: "Gray upper", 1: "Gray lower"},
    "TEMPLATEMATCH": {
        0: "Score upper", 1: "Score lower", 2: "OpenCL (0/1)",
        3: "Pyramid level (0..3)", 4: "Invert decision (0/1)",
    },
    "TEMPLATEMATCHSHIFT": {
        0: "X offset lower", 1: "X offset upper", 2: "Y offset lower",
        3: "Y offset upper", 4: "Score upper", 5: "Score lower", 6: "Draw displacement (0/1)",
    },
    "CONTRAST_SIFT": {
        0: "Angle lower", 1: "Angle upper", 2: "Score upper", 3: "Score lower",
        4: "Difference threshold", 5: "Median", 6: "Defect area upper",
    },
    "CONTRAST_ANGLE": {
        0: "Search angle range", 1: "Search angle step",
        2: "X offset lower", 3: "X offset upper",
        4: "Y offset lower", 5: "Y offset upper",
        6: "Angle lower", 7: "Angle upper", 8: "Score upper", 9: "Score lower",
        34: "Difference threshold", 35: "Median", 36: "Defect area upper",
        37: "Contour area filter (0/1)", 38: "Contour area upper", 39: "Contour area lower",
    },
}


def parameter_labels(match_operator: str) -> dict[int, str]:
    if match_operator.upper() in ALGORITHM_REGISTRY:
        return {i: f"Preprocess p{i - 10 + 1}" for i in range(10, 20)}
    if match_operator.upper() == "YOLO_EX":
        return {
            8: "识别置信度阈值", 9: "重叠目标去重阈值", 34: "目标存在置信度阈值",
            35: "计入目标总数上限", 36: "计入目标总数下限",
            37: "检出类别最少目标数上限", 38: "检出类别最少目标数下限",
            39: "计入目标最小面积上限", 40: "计入目标最小面积下限",
            41: "目标计入面积上限", 42: "目标计入面积下限",
            43: "标注字号",
        }
    labels = {i: f"Match p{i}" for i in range(10)}
    labels.update(MATCH_PARAMETERS.get(match_operator.upper(), {}))
    labels.update({i: f"Preprocess p{i - 10 + 1}" for i in range(10, 20)})
    return dict(sorted(labels.items()))


def _is_link(path: Path) -> bool:
    attrs = getattr(path.lstat(), "st_file_attributes", 0)
    return path.is_symlink() or bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def is_working_copy(path: Path) -> bool:
    path = Path(path).resolve()
    try:
        marker = json.loads((path.parent / COPY_MARKER).read_text(encoding="utf-8"))
        return (marker.get("format") == 1
                and Path(marker["copy"]).resolve() == path
                and Path(marker["source"]).resolve() != path)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def create_working_copy(source: Path, destination: Path) -> "RecipeEditor":
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if (destination.is_relative_to(source.parent)
            or source.parent.is_relative_to(destination)):
        raise ValueError("Working copy must be outside the source recipe directory.")
    if destination.exists():
        raise FileExistsError("Choose a new folder; existing recipes are never overwritten.")
    load_program(source)
    if any(_is_link(path) for path in source.parent.rglob("*")):
        raise ValueError("Recipe contains linked assets; copy regular files into the recipe first.")
    # Reserve a new directory before copying, so failures cannot modify an existing recipe.
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for child in source.parent.iterdir():
            if child.name == COPY_MARKER:
                continue
            target = destination / child.name
            if child.is_dir():
                shutil.copytree(child, target)
            else:
                shutil.copy2(child, target)
        path = destination / source.name
        (destination / COPY_MARKER).write_text(
            json.dumps({"format": 1, "source": str(source), "copy": str(path)}, indent=2),
            encoding="utf-8",
        )
        return RecipeEditor(path)
    except Exception:
        # This directory was just created here and is outside the original recipe.
        shutil.rmtree(destination)
        raise


class RecipeEditor:
    def __init__(self, path: Path, *, before_commit=None):
        self.path = Path(path).resolve()
        self._before_commit = before_commit
        self._reload()

    @property
    def is_working_copy(self) -> bool:
        return is_working_copy(self.path)

    def _reload(self):
        self._original_bytes = self.path.read_bytes()
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True, insert_pis=True))
        self.tree = ET.ElementTree(ET.fromstring(self._original_bytes, parser=parser))
        self.program = load_program(self.path)

    def _require_writable(self):
        self._check_write_target()

    def _check_write_target(self):
        if not self.is_working_copy:
            raise ValueError("Original recipe is read-only. Save a working copy first.")
        if _is_link(self.path) or self.path.stat().st_nlink > 1:
            raise ValueError("Linked recipe files cannot be edited.")
        if self.path.read_bytes() != self._original_bytes:
            raise ValueError("Recipe changed outside this editor. Reload before saving.")

    def _window(self, ordinal: int, expected_identifier: str, tree=None):
        windows = list((tree if tree is not None else self.tree).iter("window"))
        if type(ordinal) is not int or ordinal < 1 or ordinal > len(windows):
            raise ValueError("Window ordinal no longer exists.")
        element = windows[ordinal - 1]
        fields = element.get("appData", "").split(",")
        if len(fields) < 15 or fields[0].strip() != expected_identifier:
            raise ValueError("Window identifier changed; reload the recipe.")
        return element, fields

    @staticmethod
    def _extensions(element):
        try:
            config = parse_extensions(element.get("replicaConfig", '{"version":1}'))
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid replicaConfig; reload or repair the configuration.") from exc
        if not isinstance(config, dict):
            raise ValueError("replicaConfig must be an object.")
        return config

    def update_program_extensions(self, config):
        """Publish versioned workflow settings with the same transaction guards."""
        self._require_writable()
        try:
            text = json.dumps(config, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
            parse_extensions(text)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid program extensions: {exc}") from exc
        tree = copy.deepcopy(self.tree)
        tree.getroot().set("replicaConfig", text)
        self._save(tree)
        return self.program

    @staticmethod
    def _store_extensions(element, config):
        element.set("replicaConfig", json.dumps(config, ensure_ascii=True, allow_nan=False,
                                               separators=(",", ":")))

    def _ordinary_component(self, tree, identifier, *, kinds=("0",)):
        root = tree.getroot()
        lists = root.findall("componentList")
        if root.tag != "boardInfo" or len(lists) > 1 or (lists and root.findall("component")):
            raise ValueError("Unsupported recipe component structure.")
        container = lists[0] if lists else root
        components = container.findall("component")
        if list(root.iter("component")) != components:
            raise ValueError("Nested components are not supported.")
        parents = {child: parent for parent in root.iter() for child in parent}
        if any(parents[w] not in components for w in root.iter("window")):
            raise ValueError("Only direct component windows are supported.")
        matches = [c for c in components if c.get("appData", "").split(",")[0].strip() == identifier]
        if len(matches) != 1:
            raise ValueError("Component identifier is missing or ambiguous.")
        component = matches[0]
        fields = component.get("appData", "").split(",")
        if (len(fields) < 13 or fields[3] not in kinds or fields[2] != "0"
                or fields[1] not in ("0", "1") or fields[12] not in ("0", "1")):
            raise ValueError("An unprotected ordinary AND/OR component is required.")
        try:
            if any(int(fields[index]) < 1 for index in (4, 5, 6)):
                raise ValueError
            if int(fields[11]) != len(component.findall("window")):
                raise ValueError
        except ValueError:
            raise ValueError("Component selectors or saved window count are inconsistent.") from None
        return container, component, fields

    def _owner(self, tree, window):
        owners = [c for c in tree.iter("component") if window in list(c)]
        if len(owners) != 1:
            raise ValueError("Window must belong to one ordinary component.")
        identifier = owners[0].get("appData", "").split(",")[0].strip()
        return self._ordinary_component(tree, identifier)

    def add_subwindow(self, component_identifier, *, rect=None, image_size=None):
        self._require_writable()
        if not self.program.windows:
            raise ValueError("Create a test item before adding a detection region.")
        tree = copy.deepcopy(self.tree)
        _, component, parent_fields = self._ordinary_component(tree, component_identifier)
        fields = [f"{{{uuid.uuid4()}}}", parent_fields[4], parent_fields[5], "1", "0",
                  "1", "1", "0.5", "0.5", "0", "0", "1", "1", "AVERAGE", "PRIMAL"]
        fields += ["255", "0"] + ["0"] * 8 + ["255", "0"] + ["0"] * 8
        self._set_rect(fields, rect if rect is not None else (0, 0, 1, 1), image_size)
        ET.SubElement(component, "window", {
            "appData": ",".join(fields), "replicaEnabled": "1", "replicaDraft": "1"})
        parent_fields[11] = str(len(component.findall("window")))
        component.set("appData", ",".join(parent_fields))
        self._save(tree)
        return self.program

    def add_region_from_window(self, ordinal: int, *, expected_identifier: str,
                               image_size=None) -> ProgramSpec:
        """Add an enabled draft region with independent assets to the same component."""
        self._require_writable()
        source, raw = self._window(ordinal, expected_identifier)
        spec = self.program.windows[ordinal - 1]
        tree = copy.deepcopy(self.tree)
        _, component, fields = self._ordinary_component(tree, spec.component_id)
        if sum(w.identifier == expected_identifier for w in self.program.windows) != 1:
            raise ValueError("Duplicate source identifier is ambiguous.")
        if any(len(raw) > i and raw[i].strip() not in ("", "0", "0.0", "0.00") for i in (47, 48)):
            raise ValueError("Cloned regions with position slots require a complete subboard copy.")
        clone, asset = self._translated_clone(source, spec, 0, 0, image_size)
        clone.set("replicaEnabled", "1")
        clone.set("replicaDraft", "1")
        clone.set("replicaRegionClone", "1")
        component.append(clone)
        fields[11] = str(len(component.findall("window")))
        component.set("appData", ",".join(fields))
        config = self._extensions(clone)
        mask_name = config.get("geometry", {}).get("mask")
        if not mask_name:
            return self._save_with_folders(tree, [asset] if asset else [])

        # Region masks use recipe-relative paths; stage them in the new window's
        # masks folder so they are independent without becoming template candidates.
        mask = self.path.parent / relative_asset(mask_name)
        if not mask.resolve().is_relative_to(self.path.parent) or not mask.is_file():
            raise ValueError("Region mask is missing or outside the working copy.")
        for part in (mask, *mask.parents):
            if part == self.path.parent:
                break
            if _is_link(part):
                raise ValueError("Linked region masks cannot be duplicated.")
        library = self.path.parent / "library"
        destination = library / clone.get("appData").split(",")[0]
        with tempfile.TemporaryDirectory(prefix=".region-clone-", dir=self.path.parent) as temporary:
            staged = Path(temporary) / "assets"
            if asset:
                shutil.copytree(asset[0], staged)
            else:
                staged.mkdir()
            staged_mask = staged / "masks" / f"region-{uuid.uuid4().hex}{mask.suffix}"
            staged_mask.parent.mkdir(exist_ok=True)
            shutil.copy2(mask, staged_mask)
            config["geometry"]["mask"] = (
                destination.relative_to(self.path.parent) / staged_mask.relative_to(staged)).as_posix()
            self._store_extensions(clone, config)
            created_library = False
            try:
                if not library.exists():
                    library.mkdir()
                    created_library = True
                return self._save_with_folders(tree, [(staged, destination)])
            except Exception:
                if created_library:
                    library.rmdir()
                raise

    def copy_parameters(self, source_ordinal, target_ordinals, *, expected_identifier,
                        expected_target_identifiers):
        self._require_writable()
        tree = copy.deepcopy(self.tree)
        source, fields = self._window(source_ordinal, expected_identifier, tree)
        if not target_ordinals or len(set(target_ordinals)) != len(target_ordinals):
            raise ValueError("Select unique target windows.")
        operator = fields[13].upper()
        if operator not in MATCH_PARAMETERS and operator not in ALGORITHM_REGISTRY and operator != "YOLO_EX":
            raise ValueError("Cannot validate compatible parameters for this algorithm.")
        for ordinal in target_ordinals:
            if ordinal == source_ordinal or ordinal not in expected_target_identifiers:
                raise ValueError("A distinct target and its captured identifier are required.")
            target, target_fields = self._window(ordinal, expected_target_identifiers[ordinal], tree)
            self._owner(tree, target)
            if target_fields[13].upper() != operator:
                raise ValueError("Parameter copy requires compatible identical algorithms.")
            positions = set(parameter_labels(fields[13]))
            if operator == "YOLO_EX":
                # Keep native position slots and target identity/geometry intact.
                positions.update(range(20))
                positions.update((28, 29, 30))
            target_fields[14] = fields[14]
            for index in sorted(positions):
                raw_index = index + 15
                if raw_index >= len(fields):
                    continue
                if raw_index >= len(target_fields):
                    target_fields.extend([""] * (raw_index + 1 - len(target_fields)))
                target_fields[raw_index] = fields[raw_index]
            self._validate_parameters(target_fields)
            if operator == "YOLO_EX":
                parse_yolo_config(",".join(target_fields))
            source_config, target_config = self._extensions(source), self._extensions(target)
            for key in ("parameters", "limits", "text", "ocr", "yolo", "recognition", "model_source"):
                if key in source_config:
                    target_config[key] = copy.deepcopy(source_config[key])
                else:
                    target_config.pop(key, None)
            target_config["version"] = 1
            validate_extensions(operator, target_config)
            if source.get("replicaConfig") is not None or target.get("replicaConfig") is not None:
                self._store_extensions(target, target_config)
            target.set("appData", ",".join(target_fields))
        self._save(tree)
        return self.program

    def duplicate_test_item(self, ordinal, *, expected_identifier, offset=(0, 0), image_size=None):
        return self._duplicate_offsets(ordinal, expected_identifier, [offset], image_size)

    def array_copy(self, ordinal, *, expected_identifier, rows, columns, dx, dy, image_size=None):
        return self.array_copy_windows([ordinal], expected_identifiers={ordinal: expected_identifier},
                                       rows=rows, columns=columns, dx=dx, dy=dy, image_size=image_size)

    @staticmethod
    def _array_offsets(rows, columns, dx, dy):
        if (type(rows) is not int or type(columns) is not int or min(rows, columns) < 1
                or not 2 <= rows * columns <= 1000):
            raise ValueError("Array requires 2..1000 items and positive integer rows/columns.")
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) or int(v) != v for v in (dx, dy)):
            raise ValueError("Array spacing must use whole image pixels.")
        if (columns > 1 and dx == 0) or (rows > 1 and dy == 0):
            raise ValueError("Repeated array positions require nonzero spacing.")
        offsets = [(column * dx, row * dy) for row in range(rows) for column in range(columns)
                   if row or column]
        return offsets

    def _translated_clone(self, source, spec, dx, dy, image_size):
        fields = source.get("appData", "").split(",")
        fields[0] = f"{{{uuid.uuid4()}}}"
        self._set_rect(fields, tuple(v + (dx if i % 2 == 0 else dy)
                                    for i, v in enumerate(spec.rect)), image_size)
        clone = copy.deepcopy(source)
        clone.set("appData", ",".join(fields))
        clone.set("replicaEnabled", "0")
        config = self._extensions(source)
        geometry = config.get("geometry")
        if geometry is None:
            geometry = copy.deepcopy(getattr(spec, "extensions", {}).get("geometry"))
        if geometry is not None:
            native = geometry.pop("native", None)
            if native and geometry.get("kind") == "polygon":
                import numpy as np
                origin = (spec.center[0] - spec.size[0] / 2, spec.center[1] - spec.size[1] / 2)
                local = np.rint((np.asarray(geometry["points"]) - origin).astype(np.float32))
                geometry["points"] = (local + spec.rect[:2]).tolist()
            if geometry.get("kind") in ("ellipse", "circle", "rectangle") and "points" not in geometry:
                geometry["points"] = [list(spec.rect[:2]), list(spec.rect[2:])]
            if "points" in geometry:
                geometry["points"] = [[p[0] + dx, p[1] + dy] for p in geometry["points"]]
            config["geometry"] = geometry
            fields[3] = "1"
            clone.set("appData", ",".join(fields))
        if source.get("replicaConfig") is not None or geometry is not None:
            validate_extensions(fields[13], config, tuple(map(float, fields[9:13])), image_size)
            self._store_extensions(clone, config)
        source_folder = self._template_folder(spec.index, spec.identifier)
        if source_folder.exists():
            if any(_is_link(p) for p in source_folder.rglob("*")):
                raise ValueError("Linked template assets cannot be duplicated.")
            asset = (source_folder, source_folder.parent / fields[0])
        else:
            asset = None
        return clone, asset

    def _save_with_folders(self, tree, assets):
        created = []
        try:
            for source_path, destination in assets:
                destination.mkdir(exist_ok=False)
                created.append(destination)
                shutil.copytree(source_path, destination, dirs_exist_ok=True)
            self._save(tree)
        except Exception:
            library = (self.path.parent / "library").resolve()
            for destination in created:
                if destination.resolve().parent != library or _is_link(destination):
                    raise ValueError("Asset rollback escaped the working library.")
                shutil.rmtree(destination)
            raise
        return self.program

    def array_copy_windows(self, ordinals, *, expected_identifiers, rows, columns, dx, dy,
                           image_size=None):
        self._require_writable()
        offsets = self._array_offsets(rows, columns, dx, dy)
        if (not ordinals or len(set(ordinals)) != len(ordinals)
                or len(ordinals) * len(offsets) > 1000):
            raise ValueError("Select unique windows; at most 1000 clones per operation.")
        tree = copy.deepcopy(self.tree)
        assets = []
        for ordinal in ordinals:
            if ordinal not in expected_identifiers:
                raise ValueError("Captured window identifiers are required.")
            identifier = expected_identifiers[ordinal]
            source, _ = self._window(ordinal, identifier)  # Stable source ordinals.
            spec = self.program.windows[ordinal - 1]
            _, component, fields = self._ordinary_component(tree, spec.component_id)
            if sum(w.identifier == identifier for w in self.program.windows) != 1:
                raise ValueError("Duplicate source identifier is ambiguous.")
            raw = source.get("appData", "").split(",")
            if any(len(raw) > i and raw[i].strip() not in ("", "0", "0.0", "0.00") for i in (47, 48)):
                raise ValueError("Arrayed windows with position slots require a complete subboard copy.")
            for dx_value, dy_value in offsets:
                clone, asset = self._translated_clone(source, spec, dx_value, dy_value, image_size)
                component.append(clone)
                if asset:
                    assets.append(asset)
            fields[11] = str(len(component.findall("window")))
            component.set("appData", ",".join(fields))
        return self._save_with_folders(tree, assets)

    def array_copy_subboards(self, subboard_ids, *, rows, columns, dx, dy, image_size=None):
        self._require_writable()
        offsets = self._array_offsets(rows, columns, dx, dy)
        if (not subboard_ids or len(set(subboard_ids)) != len(subboard_ids)
                or any(type(value) is not int or value < 1 for value in subboard_ids)):
            raise ValueError("Select unique positive subboard IDs.")
        selected = [c for c in self.program.components if c.subboard in subboard_ids]
        if set(c.subboard for c in selected) != set(subboard_ids):
            raise ValueError("Subboard no longer exists.")
        if sum(len(c.window_indices) for c in selected) * len(offsets) > 1000:
            raise ValueError("At most 1000 window clones per operation.")
        tree = copy.deepcopy(self.tree)
        assets = []
        next_id = max(c.subboard for c in self.program.components) + 1
        # Subboard membership carries MARK/BADMARK scope; copy all its components.
        for board_id in subboard_ids:
            members = [c for c in selected if c.subboard == board_id]
            for dx_value, dy_value in offsets:
                for member in members:
                    container, component, fields = self._ordinary_component(
                        tree, member.identifier, kinds=("0", "1", "2"))
                    if any(child.tag != "window" for child in component if isinstance(child.tag, str)):
                        raise ValueError("Unknown component relationships cannot be copied safely.")
                    clone_component = copy.deepcopy(component)
                    fields[0] = f"{{{uuid.uuid4()}}}"
                    fields[6] = str(next_id)
                    clone_component.set("appData", ",".join(fields))
                    for old, ordinal in zip(component.findall("window"), member.window_indices):
                        clone, asset = self._translated_clone(old, self.program.windows[ordinal - 1],
                                                              dx_value, dy_value, image_size)
                        clone_component.remove(clone_component.findall("window")[0])
                        # Rebuild order below: cloned originals are removed before new windows.
                        clone_component.append(clone)
                        if asset:
                            assets.append(asset)
                    container.append(clone_component)
                    if container.tag == "componentList":
                        container.set("amount", str(len(container.findall("component"))))
                next_id += 1
        return self._save_with_folders(tree, assets)

    def _duplicate_offsets(self, ordinal, expected_identifier, offsets, image_size):
        self._require_writable()
        tree = copy.deepcopy(self.tree)
        source, _ = self._window(ordinal, expected_identifier, tree)
        container, _, component_fields = self._owner(tree, source)
        if sum(w.get("appData", "").split(",")[0] == expected_identifier
               for w in tree.iter("window")) != 1:
            raise ValueError("Duplicate source identifier is ambiguous.")
        self._check_delete_dependencies(tree.getroot(), source,
                                        {expected_identifier.strip("{}").casefold()})
        original = self.program.windows[ordinal - 1]
        assets = []
        for offset in offsets:
            if not isinstance(offset, (tuple, list)) or len(offset) != 2:
                raise ValueError("Copy offset requires X and Y.")
            dx, dy = offset
            if any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or int(v) != v for v in offset):
                raise ValueError("Copy offset must use whole image pixels.")
            clone, asset = self._translated_clone(source, original, dx, dy, image_size)
            parent = [f"{{{uuid.uuid4()}}}", "0", "0", "0", *component_fields[4:7],
                      "0", "0", "0", "0", "1", "0"]
            component = ET.SubElement(container, "component", {"appData": ",".join(parent)})
            component.append(clone)
            if asset:
                assets.append(asset)
        if container.tag == "componentList":
            container.set("amount", str(len(container.findall("component"))))
        return self._save_with_folders(tree, assets)

    @staticmethod
    def _set_rect(fields, rect, image_size=None):
        if len(rect) != 4 or not all(math.isfinite(float(value)) for value in rect):
            raise ValueError("ROI must contain four finite coordinates.")
        x1, y1, x2, y2 = map(float, rect)
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("ROI requires 0 <= X1 < X2 and 0 <= Y1 < Y2.")
        if any(value != math.trunc(value) for value in (x1, y1, x2, y2)):
            raise ValueError("ROI coordinates must be whole image pixels.")
        if max(x2, y2) > 2147483647:
            raise ValueError("ROI exceeds the native coordinate range.")
        if image_size is not None and (x2 > image_size[0] or y2 > image_size[1]):
            raise ValueError("ROI exceeds the current image dimensions.")
        width, height = int(x2 - x1), int(y2 - y1)
        center_x, center_y = (
            struct.unpack("<f", struct.pack("<f", value))[0]
            for value in ((x1 + x2) / 2, (y1 + y2) / 2)
        )
        if (math.trunc(center_x - width / 2) != x1
                or math.trunc(center_y - height / 2) != y1):
            raise ValueError("ROI cannot be represented exactly by native float32 centers.")
        # Native inspection uses size/center; endpoints are a saved display representation.
        fields[5:9] = [str(width), str(height), format(center_x, ".9g"), format(center_y, ".9g")]
        fields[9:13] = [str(int(value)) for value in (x1, y1, x2, y2)]

    def add_test_item(self, *, camera=1, rect=None, image_size=None,
                      preset="custom", preset_values=None) -> ProgramSpec:
        """Save one enabled draft item; explicit configuration is required before testing."""
        self._require_writable()
        if isinstance(camera, bool) or not isinstance(camera, int) or not 1 <= camera <= 8:
            raise ValueError("Camera must be an integer in 1..8.")
        fields = [f"{{{uuid.uuid4()}}}", str(camera), "1", "1", "0",
                  "1", "1", "0.5", "0.5", "0", "0", "1", "1", "AVERAGE", "PRIMAL"]
        fields += ["255", "0"] + ["0"] * 8 + ["255", "0"] + ["0"] * 8
        self._set_rect(fields, (0, 0, 1, 1) if rect is None else rect, image_size)
        selected, parameters, config = preset_configuration(preset, preset_values)
        fields[13] = selected.operator
        for index, value in parameters.items():
            fields[index + 15] = format(value, ".15g")
        self._validate_parameters(fields)

        tree = copy.deepcopy(self.tree)
        root = tree.getroot()
        container = root
        # Supplied recipes use componentList; new catalog recipes use the root.
        # Fall back to the root if a later window/component would otherwise be renumbered.
        for child in reversed(root):
            if child.tag == "componentList":
                container = child
                break
            if any(element.tag in ("component", "window") for element in child.iter()):
                break
        component = ET.SubElement(container, "component", {
            "appData": f"{{{uuid.uuid4()}}},0,0,0,{camera},1,1,0,0,0,0,1,0",
        })
        element = ET.SubElement(component, "window", {
            "appData": ",".join(fields), "replicaEnabled": "1", "replicaDraft": "1"})
        if selected.key != "custom":
            element.set("replicaPreset", selected.key)
            self._store_extensions(element, config)
        if container.tag == "componentList":
            container.set("amount", str(len(container.findall("component"))))
        self._save(tree)
        return self.program

    def delete_test_item(self, ordinal: int, *, expected_identifier: str) -> ProgramSpec:
        """Delete a direct window of an unprotected normal AND/OR component.

        Reject ambiguous layouts/identities and unresolved XML or position-slot
        dependencies. XML identifiers and all template assets are retained for
        surviving items; assets of the deleted item also remain for recovery.
        The returned program has fresh display ordinals, so callers must reload
        selection. Invalid saved-count text is preserved rather than repaired.
        """
        self._require_writable()
        if isinstance(ordinal, bool) or not isinstance(ordinal, int):
            raise ValueError("Window ordinal must be an integer.")
        if not isinstance(expected_identifier, str) or not expected_identifier.strip():
            raise ValueError("Window identifier is required; reload the recipe.")
        # ElementTree retains in-root comments/PIs, but drops document-level
        # metadata. Refuse that format rather than losing it during publication.
        with minidom.parseString(self._original_bytes) as document:
            if any(node is not document.documentElement for node in document.childNodes):
                raise ValueError("Unsupported XML document metadata/DOCTYPE; deletion would lose it.")
        tree = copy.deepcopy(self.tree)
        window, _ = self._window(ordinal, expected_identifier, tree)
        root = tree.getroot()
        parents = {child: parent for parent in root.iter() for child in parent}
        lists = root.findall("componentList")
        if root.tag != "boardInfo" or len(lists) > 1 or (lists and root.findall("component")):
            raise ValueError("Unsupported recipe structure: use one componentList or direct components.")
        container = lists[0] if lists else root
        components = container.findall("component")
        # load_program traverses descendants; a nested/orphan item would silently
        # acquire a different owner or ordinal if treated as the ordinary schema.
        for element in root.iter():
            if not isinstance(element.tag, str):
                continue
            local_tag = element.tag.rsplit("}", 1)[-1]
            if local_tag in {"component", "window", "componentList"} and local_tag != element.tag:
                raise ValueError("Unsupported namespaced recipe structure.")
            if ((element.tag == "component" and parents.get(element) is not container)
                    or (element.tag == "window" and parents.get(element) not in components)
                    or (element.tag == "componentList" and parents.get(element) is not root)):
                raise ValueError("Unsupported nested component or window structure.")
        component = parents.get(window)
        if component not in components:
            raise ValueError("Unsupported window structure: a direct normal component is required.")
        fields = component.get("appData", "").split(",")
        if len(fields) < 13:
            raise ValueError("Unsupported component metadata; cannot verify deletion safety.")
        try:
            skipped, protected = (int(fields[index]) for index in (1, 2))
            selectors = [int(fields[index]) for index in (4, 5, 6)]
        except ValueError:
            raise ValueError("Unsupported component protection or selector metadata.") from None
        if protected:
            raise ValueError("Cannot delete a window from a protected component.")
        if fields[3].strip() != "0":
            raise ValueError("Only normal components support deletion; MARK/BADMARK and other types are protected.")
        if skipped not in (0, 1) or min(selectors) < 1 or fields[12].strip() not in {"0", "1"}:
            raise ValueError("Unsupported component selectors or AND/OR mode.")

        def identity(element):
            return element.get("appData", "").split(",")[0].strip().strip("{}").casefold()

        window_id, component_id = identity(window), identity(component)
        if not all(re.fullmatch(r"[\w.-]+", value) for value in (window_id, component_id)):
            raise ValueError("Unsupported window/component identifier syntax; deletion is blocked.")
        if (not window_id or not component_id
                or sum(identity(item) == window_id for item in root.iter("window")) != 1
                or sum(identity(item) == component_id for item in components) != 1):
            raise ValueError("Window/component identifier is empty or ambiguous; reload and resolve duplicate IDs.")
        self._check_delete_dependencies(root, window, {window_id, component_id})
        children = component.findall("window")
        if len(children) == 1:
            if (any(child is not window for child in component)
                    or (component.text or "").strip() or (window.tail or "").strip()):
                raise ValueError("Cannot remove the last window: the component contains unknown content or metadata.")
            self._remove_with_tail(container, component)
        else:
            self._remove_with_tail(component, window)
            # Do not coerce malformed/vendor count text into a new meaning.
            if re.fullmatch(r"\+?[0-9]+", fields[11].strip()):
                fields[11] = str(len(children) - 1)
                component.set("appData", ",".join(fields))
        if container.tag == "componentList":
            container.set("amount", str(len(container.findall("component"))))
        self._save(tree)
        return self.program

    @staticmethod
    def _remove_with_tail(parent, element):
        # ElementTree removes tail text with its element, although that text
        # belongs to the containing XML node, outside the deleted item.
        index = list(parent).index(element)
        if element.tail:
            if index:
                previous = parent[index - 1]
                previous.tail = (previous.tail or "") + element.tail
            else:
                parent.text = (parent.text or "") + element.tail
        parent.remove(element)

    @staticmethod
    def _check_delete_dependencies(root, target, identifiers):
        # Native w[47]/w[48] select input/output position slots, including on
        # disabled items. Their consumers cannot be inferred from GUIDs.
        for window in root.iter("window"):
            fields = window.get("appData", "").split(",")
            if len(fields) == 48:
                raise ValueError("Unsupported partial position-slot metadata; deletion is blocked.")
            for position in (47, 48):
                if position < len(fields):
                    try:
                        slot = int(fields[position])
                    except ValueError:
                        raise ValueError("Unsupported position-slot metadata; deletion is blocked.") from None
                    if slot != 0:
                        raise ValueError("Position-slot dependencies must be resolved before deleting test items.")

        def dependency_name(name):
            name = re.sub(r"[^a-z0-9]", "", name.rsplit("}", 1)[-1].casefold())
            return (any(part in name for part in (
                "array", "slot", "reference", "dependency", "localization",
                "localisation", "markpoint", "badmark", "barcode",
            )) or name.startswith("ref") or name.endswith("ref")
                or name in {"link", "links", "dependson", "basedon", "source", "target",
                            "windowid", "componentid", "windowindex", "componentindex",
                            "sourcewindow", "targetwindow", "sourcecomponent", "targetcomponent",
                            "inputwindow", "outputwindow", "sourceindex", "targetindex", "parentid"})

        empty_lists = {"badmarkList", "markPointList", "barcodeList", "arrayList", "slotList"}
        removed_nodes = set(target.iter())
        for element in root.iter():
            if not isinstance(element.tag, str):
                continue
            if element.tag in empty_lists:
                if (any(isinstance(child.tag, str) or (child.tail or "").strip() for child in element)
                        or (element.text or "").strip()
                        or any(key != "amount" or value.strip() != "0"
                               for key, value in element.attrib.items())):
                    raise ValueError(f"Unsupported dependencies in {element.tag}; deletion is blocked.")
            elif dependency_name(element.tag):
                raise ValueError(f"Unsupported dependency element {element.tag}; deletion is blocked.")
            for key in element.attrib:
                if dependency_name(key):
                    raise ValueError(f"Unsupported dependency attribute {key}; deletion is blocked.")
            if element in removed_nodes:
                continue
            values = [element.text or "", element.tail or ""]
            for key, value in element.attrib.items():
                # The first appData token declares identity, not a reference.
                if key == "appData" and element.tag in {"window", "component"}:
                    value = value.partition(",")[2]
                values.append(value)
            for value in values:
                if identifiers.intersection(re.findall(r"[\w.-]+", value.casefold())):
                    raise ValueError("Test item or its component is referenced elsewhere in the XML; deletion is blocked.")

    def update_window(
        self, ordinal: int, *, expected_identifier: str,
        rect=None, enabled=None, match_operator=None, preprocess_operator=None,
        parameters: dict[int, float] | None = None, image_size=None,
        yolo_model_file=None, yolo_classes_file=None, required_labels=None,
        geometry=None, extensions=None, yolo_task=None, input_slot=None, output_slot=None,
        inspection=None, yolo_version=None, runtime_root=None,
    ):
        return self.update_windows([{
            "ordinal": ordinal, "expected_identifier": expected_identifier,
            "rect": rect, "enabled": enabled, "match_operator": match_operator,
            "preprocess_operator": preprocess_operator, "parameters": parameters,
            "image_size": image_size, "yolo_model_file": yolo_model_file,
            "yolo_classes_file": yolo_classes_file, "required_labels": required_labels,
            "geometry": geometry, "extensions": extensions, "yolo_task": yolo_task,
            "input_slot": input_slot, "output_slot": output_slot, "inspection": inspection,
            "yolo_version": yolo_version, "runtime_root": runtime_root,
        }])

    def update_windows(self, updates, *, reference_images=None):
        """Validate independent window drafts, then publish one atomic XML change.

        Every entry requires ordinal/expected_identifier plus update_window kwargs.
        Duplicate ordinals and contradictory component inspection changes fail.
        Empty sequences are a no-op. Caller inputs and editor state stay unchanged
        until _save completes its single permission/fingerprint commit boundary.
        """
        self._require_writable()
        if not isinstance(updates, (list, tuple)):
            raise ValueError("Window updates must be a sequence of dictionaries.")
        if not updates and not reference_images:
            return self.program
        tree = copy.deepcopy(self.tree)
        seen, inspections = set(), {}
        for update in updates:
            if (not isinstance(update, dict) or "ordinal" not in update
                    or "expected_identifier" not in update):
                raise ValueError("Each window update requires ordinal and expected_identifier.")
            ordinal = update["ordinal"]
            element, _ = self._window(ordinal, update["expected_identifier"], tree)
            if ordinal in seen:
                raise ValueError("Duplicate window ordinal in batch update.")
            seen.add(ordinal)
            inspection = update.get("inspection")
            if inspection is not None:
                _, component, _ = self._owner(tree, element)
                if component in inspections and inspections[component] != inspection:
                    raise ValueError("Conflicting inspection steps for windows in one component.")
                inspections[component] = inspection
        for update in updates:
            self._update_window_tree(tree, **update)
        self._save_reference_images(tree, reference_images)
        return self.program

    def _save_reference_images(self, tree, images):
        if not images:
            self._save(tree)
            return
        if not isinstance(images, dict) or len(images) > 64:
            raise ValueError("Reference images must map camera/step pairs to pixels.")
        for pair, image in images.items():
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or type(pair[0]) is not int or not 1 <= pair[0] <= 8
                    or type(pair[1]) is not int or pair[1] < 1):
                raise ValueError("Invalid camera/step reference image key.")
            if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                    or image.size == 0 or image.ndim not in (2, 3)
                    or image.ndim == 3 and image.shape[2] not in (3, 4)):
                raise ValueError("Reference images require nonempty 8-bit camera pixels.")
        root = tree.getroot()
        config = self._extensions(root)
        references = config.setdefault("editor_images", {})
        if not isinstance(references, dict):
            raise ValueError("Invalid saved editor reference images.")
        pending_images = {}
        for pair, image in images.items():
            record = references.get(f"{pair[0]}:{pair[1]}", {})
            name = record.get("path") if isinstance(record, dict) else None
            if name:
                candidate = self.path.parent / relative_asset(name)
                if (candidate.resolve().is_relative_to(self.path.parent)
                        and candidate.is_file() and not _is_link(candidate)):
                    previous = read_image(candidate)
                    if previous is not None and np.array_equal(previous, image):
                        continue
            pending_images[pair] = image
        if not pending_images:
            self._save(tree)
            return
        parent = self.path.parent / "editor-images"
        if parent.is_symlink() or parent.exists() and _is_link(parent):
            raise ValueError("Reference images cannot use linked directories.")
        created_parent = not parent.exists()
        folder = parent / uuid.uuid4().hex
        created = []
        prior_xml = self._original_bytes
        try:
            parent.mkdir(exist_ok=True)
            folder.mkdir()
            for (camera, inspection), image in pending_images.items():
                target = folder / f"camera-{camera}-step-{inspection}.png"
                created.append(target)
                write_image(target, image)
                height, width = image.shape[:2]
                references[f"{camera}:{inspection}"] = {
                    "path": target.relative_to(self.path.parent).as_posix(),
                    "width": width, "height": height,
                }
            self._store_extensions(root, config)
            self._save(tree)
        except Exception:
            # Reload can fail after publication; never remove referenced pixels.
            try:
                unpublished = self.path.read_bytes() == prior_xml
            except OSError:
                unpublished = False
            if not unpublished:
                raise
            for target in created:
                target.unlink(missing_ok=True)
            if folder.is_dir():
                folder.rmdir()
            if created_parent and parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
            raise

    def _update_window_tree(
        self, tree, ordinal: int, *, expected_identifier: str,
        rect=None, enabled=None, match_operator=None, preprocess_operator=None,
        parameters: dict[int, float] | None = None, image_size=None,
        yolo_model_file=None, yolo_classes_file=None, required_labels=None,
        geometry=None, extensions=None, yolo_task=None, input_slot=None, output_slot=None,
        inspection=None, yolo_version=None, runtime_root=None,
    ):
        element, fields = self._window(ordinal, expected_identifier, tree)
        previous_operator = fields[13].upper()
        migrated_geometry = None
        if rect is not None:
            self._set_rect(fields, rect, image_size)
        if enabled is not None:
            if not isinstance(enabled, bool):
                raise ValueError("Enabled must be true or false.")
            element.set("replicaEnabled", "1" if enabled else "0")
        for index, value in ((13, match_operator), (14, preprocess_operator)):
            if value is not None:
                value = str(value).strip()
                if not value or any(char in value for char in ",\n\r"):
                    raise ValueError("Operator name cannot be empty or contain commas/newlines.")
                fields[index] = value
        if extensions is not None and not isinstance(extensions, dict):
            raise ValueError("Extension configuration must be an object.")
        selected_config = extensions if extensions is not None else self._extensions(element)
        yolo_options = {
            "runtime": (self.path.parent if selected_config.get("model_source") == "recipe"
                        else runtime_root or self.program.runtime_root),
            "task": yolo_task if yolo_task is not None else (
                int(float(fields[16])) if previous_operator == "YOLO_EX" else 1),
            "version": yolo_version,
            "extensions": selected_config.get("yolo"),
        }
        if fields[13].upper() == "YOLO_EX" and (len(fields) != 59 or previous_operator != "YOLO_EX"):
            if not yolo_model_file or not yolo_classes_file:
                raise ValueError("Select a supported AI model and class file before using YOLO_EX.")
            # The native algorithm tail also contains shared positioning and geometry.
            slots = {index: fields[index] for index in (47, 48) if index < len(fields)}
            migrated_geometry = copy.deepcopy(
                self.program.windows[ordinal - 1].extensions.get("geometry"))
            fields[15:] = yolo_app_data_defaults(yolo_model_file, yolo_classes_file, **yolo_options)
            for index, value in slots.items():
                fields[index] = value
        if fields[13].upper() == "YOLO_EX":
            if yolo_task is not None:
                if type(yolo_task) is not int or not 0 <= yolo_task <= 4:
                    raise ValueError("YOLO task must be an integer in 0..4.")
                fields[16] = str(yolo_task)
            if yolo_version is not None:
                if type(yolo_version) is not int or not 0 <= yolo_version <= 11:
                    raise ValueError("YOLO version must be an integer in 0..11.")
                fields[17] = str(yolo_version)
            if yolo_model_file is not None:
                defaults = yolo_app_data_defaults(
                    yolo_model_file, yolo_classes_file or fields[43], **yolo_options)
                if fields[44] != yolo_model_file:
                    fields[17] = defaults[2]
                fields[44] = yolo_model_file
            if yolo_classes_file is not None:
                fields[43] = yolo_classes_file
            if required_labels is not None:
                if not isinstance(required_labels, (list, tuple)):
                    raise ValueError("Selected AI labels must be a list.")
                if any(not isinstance(label, str) or not label
                       or any(char in label for char in (";", ",", "\n", "\r"))
                       for label in required_labels):
                    raise ValueError("AI labels cannot be empty or contain separators.")
                if len(set(required_labels)) != len(required_labels):
                    raise ValueError("AI labels must be unique.")
                fields[45] = ";".join(required_labels)
            parse_yolo_config(",".join(fields))
        for index, value in (parameters or {}).items():
            if not isinstance(index, int) or index not in parameter_labels(fields[13]):
                raise ValueError(f"Unsupported parameter position: {index}")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"p{index} must be a finite number.")
            if index + 15 >= len(fields):
                fields.extend([""] * (index + 16 - len(fields)))
            fields[index + 15] = format(value, ".15g")
        if parameters or match_operator is not None:
            self._validate_parameters(fields)
            element.attrib.pop("replicaDraft", None)
        if fields[13].upper() == "YOLO_EX":
            parse_yolo_config(",".join(fields))
        for index, value in ((47, input_slot), (48, output_slot)):
            if value is not None:
                if type(value) is not int or not 0 <= value <= 8:
                    raise ValueError("Position slot must be an integer in 0..8.")
                fields.extend(["0"] * max(0, index + 1 - len(fields)))
                fields[index] = str(value)
        if inspection is not None:
            if type(inspection) is not int or not 1 <= inspection <= 8:
                raise ValueError("Inspection step must be an integer in 1..8.")
            _, component, component_fields = self._owner(tree, element)
            component_fields[5] = str(inspection)
            component.set("appData", ",".join(component_fields))
            for sibling in component.findall("window"):
                sibling_fields = sibling.get("appData", "").split(",")
                if len(sibling_fields) < 15:
                    raise ValueError("Cannot update an incomplete sibling window.")
                sibling_fields[2] = str(inspection)
                sibling.set("appData", ",".join(sibling_fields))
            fields[2] = str(inspection)
        config = self._extensions(element)
        needs_config = extensions is not None or geometry is not None or element.get("replicaConfig") is not None
        if previous_operator != fields[13].upper():
            config = {key: value for key, value in config.items()
                      if key not in ("parameters", "limits", "text", "ocr", "yolo", "recognition", "model_source")}
            if fields[13].upper() in ALGORITHM_REGISTRY:
                config.update(default_extensions(fields[13]))
                needs_config = True
        if extensions is not None:
            if not isinstance(extensions, dict):
                raise ValueError("Extension configuration must be an object.")
            config = copy.deepcopy(extensions)
        if migrated_geometry and geometry is None and not config.get("geometry"):
            migrated_geometry.pop("native", None)
            config["geometry"] = migrated_geometry
            fields[3] = "1"
            needs_config = True
        if rect is not None and geometry is None:
            previous = self.program.windows[ordinal - 1]
            saved_geometry = config.get("geometry") or getattr(previous, "extensions", {}).get("geometry")
            if saved_geometry:
                saved_geometry = copy.deepcopy(saved_geometry)
                saved_geometry.pop("native", None)
                if "points" in saved_geometry:
                    old = previous.rect
                    saved_geometry["points"] = [
                        [round(rect[0] + (p[0] - old[0]) * (rect[2] - rect[0]) / (old[2] - old[0])),
                         round(rect[1] + (p[1] - old[1]) * (rect[3] - rect[1]) / (old[3] - old[1]))]
                        for p in saved_geometry["points"]]
                elif saved_geometry.get("kind") in ("rectangle", "ellipse", "circle"):
                    saved_geometry["points"] = [list(rect[:2]), list(rect[2:])]
                config["geometry"] = saved_geometry
                needs_config = True
                fields[3] = "1"
        if geometry is not None:
            geometry = copy.deepcopy(geometry)
            geometry.pop("native", None)
            validate_geometry(geometry, image_size=image_size)
            config["geometry"] = copy.deepcopy(geometry)
            config["version"] = 1
            if "points" in geometry and rect is None:
                xs, ys = zip(*geometry["points"])
                self._set_rect(fields, (min(xs), min(ys), max(xs), max(ys)), image_size)
            fields[3] = "1"
        if needs_config:
            validate_extensions(fields[13], config, tuple(map(float, fields[9:13])), image_size)
            if roi_angle(config):
                from mark_alignment import native_rect
                runtime_rect = native_rect(tuple(map(float, fields[7:9])),
                                           tuple(map(int, fields[5:7])))
                validate_rotated_roi(runtime_rect, roi_angle(config), image_size)
            self._store_extensions(element, config)
        if fields[13].upper() in {"COLOR_DIFF", "COLOR_DIFFERENCE"}:
            validate_color_preprocess(fields[13], fields[14], tuple(map(float, fields[25:28])))
        element.set("appData", ",".join(fields))

    @staticmethod
    def _validate_parameters(fields):
        operator = fields[13].upper()
        bounds = {
            "AVERAGE": [(1, 0)],
            "TEMPLATEMATCH": [(1, 0)],
            "TEMPLATEMATCHSHIFT": [(0, 1), (2, 3), (5, 4)],
            "CONTRAST_SIFT": [(0, 1), (3, 2)],
            "CONTRAST_ANGLE": [(2, 3), (4, 5), (6, 7), (9, 8)],
        }

        def value(index):
            try:
                result = float(fields[15 + index])
            except (ValueError, IndexError):
                raise ValueError(f"p{index} must contain a number.") from None
            if not math.isfinite(result):
                raise ValueError(f"p{index} must be finite.")
            return result

        labels = {
            "AVERAGE": {(1, 0): "平均灰度"},
            "TEMPLATEMATCH": {(1, 0): "模板匹配分数"},
            "TEMPLATEMATCHSHIFT": {(0, 1): "X 位移", (2, 3): "Y 位移", (5, 4): "模板匹配分数"},
            "CONTRAST_SIFT": {(0, 1): "检测框角度", (3, 2): "SIFT 匹配分数"},
            "CONTRAST_ANGLE": {(2, 3): "X 位移", (4, 5): "Y 位移",
                               (6, 7): "检测角度", (9, 8): "匹配分数"},
        }
        for lower, upper in bounds.get(operator, []):
            lower_value, upper_value = value(lower), value(upper)
            if lower_value > upper_value:
                label = labels[operator][(lower, upper)]
                raise ValueError(
                    f"参数范围填写反了：{label}的下限 p{lower}={lower_value:g} "
                    f"大于上限 p{upper}={upper_value:g}。请调整范围，使下限不大于上限。")
        if operator == "TEMPLATEMATCH":
            if value(2) not in (0, 1) or value(4) not in (0, 1):
                raise ValueError("OpenCL p2 and inversion p4 must be 0 or 1.")
            if not 0 <= value(3) <= 3:
                raise ValueError("Pyramid level p3 must be in 0..3.")
        if operator == "TEMPLATEMATCHSHIFT" and value(6) not in (0, 1):
            raise ValueError("Draw displacement p6 must be 0 or 1.")
        nonnegative = []
        if operator == "CONTRAST_SIFT":
            nonnegative = [4, 5, 6]
        elif operator == "CONTRAST_ANGLE":
            nonnegative = [0, 34, 35, 36]
            if value(1) <= 0:
                raise ValueError("Search angle step p1 must be positive.")
            if value(37) not in (0, 1):
                raise ValueError("Contour filter p37 must be 0 or 1.")
            if value(37):
                nonnegative += [38, 39]
                if value(39) > value(38):
                    raise ValueError(
                        f"参数范围填写反了：轮廓筛选面积的下限 p39={value(39):g} "
                        f"大于上限 p38={value(38):g}。请调整范围，使下限不大于上限。")
        if any(value(index) < 0 for index in nonnegative):
            raise ValueError("Search range, difference threshold, median and area cannot be negative.")

    def _save(self, tree):
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as stream:
                tree.write(stream, encoding="utf-8", xml_declaration=True)
                stream.flush()
                os.fsync(stream.fileno())
            load_program(temporary)
            self._require_writable()
            if self._before_commit is not None:
                self._before_commit()
            self._check_write_target()
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self._reload()

    def restore_history(self, data: bytes, *, expected: bytes):
        """Restore editor-owned XML only while its exact saved state is current."""
        self._require_writable()
        if self._original_bytes != expected:
            raise ValueError("Recipe changed outside this history. Reload before editing.")
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            load_program(temporary)
            self._require_writable()
            if self._before_commit is not None:
                self._before_commit()
            self._check_write_target()
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self._reload()
        return self.program

    def _template_folder(self, ordinal, expected_identifier, *, writable=True):
        if writable:
            self._require_writable()
        _, fields = self._window(ordinal, expected_identifier)
        identifier = fields[0].strip()
        if (not identifier or identifier in (".", "..")
                or any(char in identifier for char in '/\\:*?"<>|')):
            raise ValueError("Window ID cannot name a template folder.")
        name = identifier if identifier.startswith("{") else f"{{{identifier}}}"
        folder = self.path.parent / "library" / name
        for part in (folder.parent, folder):
            if part.exists() and _is_link(part):
                raise ValueError("Linked template folders cannot be edited.")
        if not folder.resolve().is_relative_to(self.path.parent):
            raise ValueError("Template folder must remain inside the working copy.")
        return folder

    def template_snapshot(self, ordinal, template, *, expected_identifier):
        """Read the selected pixels and mask together; viewing does not require edit access."""
        folder = self._template_folder(ordinal, expected_identifier, writable=False).resolve()
        template = Path(template)
        element, _ = self._window(ordinal, expected_identifier)
        if (template not in self.program.windows[ordinal - 1].template_paths
                or not template.is_file() or _is_link(template)
                or template.resolve().parent != folder):
            raise ValueError("模板不存在或不属于当前检测窗口，请重新选择。")

        def decode(data):
            try:
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
            except cv2.error as exc:
                raise ValueError("模板或掩码图像无法读取，请重新添加有效图片。") from exc
            if image is None:
                raise ValueError("模板或掩码图像无法读取，请重新添加有效图片。")
            return image

        data = template.read_bytes()
        image = decode(data)
        fingerprint = hashlib.sha256(data)
        mask, mask_data, suffix = None, None, ""
        relative = self._extensions(element).get("template_masks", {}).get(template.name)
        if relative is not None:
            mask_path = folder / relative_asset(relative)
            if not mask_path.resolve().is_relative_to(folder) or not mask_path.is_file():
                raise ValueError("配对掩码不存在或超出模板目录。")
            for part in (mask_path, *mask_path.parents):
                if part == folder:
                    break
                if _is_link(part):
                    raise ValueError("配对掩码不能使用链接文件或目录。")
            mask_data = mask_path.read_bytes()
            decoded = decode(mask_data)
            if (decoded.shape[:2] != image.shape[:2]
                    or not np.all(decoded == decoded[..., :1])):
                raise ValueError("配对掩码必须是与模板同尺寸的灰度图。")
            mask = decoded[..., 0].copy()
            if not np.all(np.isin(mask, (0, 255))) or not np.any(mask):
                raise ValueError("配对掩码必须使用 0/255 像素且有效区域不能为空。")
            suffix = mask_path.suffix
            fingerprint.update(b"\0mask:" + relative.encode("utf-8") + b"\0" + mask_data)
        if self.path.read_bytes() != self._original_bytes:
            raise ValueError("工程已在其他位置修改，请重新打开编辑器。")
        return TemplateSnapshot(image, mask, fingerprint.hexdigest(), data, mask_data, suffix)

    def copy_template(self, ordinal, template, *, expected_identifier,
                      rectangle=None, expected_fingerprint=None):
        """Copy or crop into a new asset, retaining the original and paired mask."""
        self._template_folder(ordinal, expected_identifier)
        if self._before_commit is not None:
            self._before_commit()
        snapshot = self.template_snapshot(ordinal, template, expected_identifier=expected_identifier)
        if expected_fingerprint is not None and snapshot.fingerprint != expected_fingerprint:
            raise ValueError("模板或配对掩码已更改，请重新选择图片后再操作。")
        image, mask = snapshot.image, snapshot.mask
        source = Path(template)
        name = f"{source.stem}-copy{source.suffix}"
        if rectangle is not None:
            if (len(rectangle) != 4 or not all(math.isfinite(v) and v == int(v)
                                             for v in rectangle)):
                raise ValueError("裁切区域必须使用有效的整数坐标。")
            x1, y1, x2, y2 = map(int, rectangle)
            height, width = image.shape[:2]
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("裁切区域为空或超出模板图片。")
            image = image[y1:y2, x1:x2].copy()
            if mask is not None:
                mask = mask[y1:y2, x1:x2].copy()
                if not np.any(mask):
                    raise ValueError("裁切区域中没有掩码有效像素，请重新框选。")
            name = f"{source.stem}-crop.png"
        # Stage the same bytes that were previewed, never reread a mutable source while publishing.
        with tempfile.TemporaryDirectory(prefix=".template-copy-", dir=self.path.parent) as temporary:
            staged = Path(temporary) / name
            mask_source = None
            try:
                if rectangle is None:
                    staged.write_bytes(snapshot.image_bytes)
                else:
                    write_image(staged, image)
                if mask is not None:
                    mask_source = Path(temporary) / ("mask" + (
                        snapshot.mask_suffix if rectangle is None else ".png"))
                    if rectangle is None:
                        mask_source.write_bytes(snapshot.mask_bytes)
                    else:
                        write_image(mask_source, mask)
            except cv2.error as exc:
                raise ValueError("模板图像编码失败。") from exc
            return self.add_template(ordinal, staged, expected_identifier=expected_identifier,
                                     mask_source=mask_source)

    @staticmethod
    def _validate_mask(template, mask):
        image, mask_image = read_image(template), read_image(mask)
        if image is None or mask_image is None or image.shape[:2] != mask_image.shape[:2]:
            raise ValueError("Mask must be a readable image with the same dimensions as its template.")
        # A colour annotation is not a binary mask.
        import numpy as np
        if mask_image.ndim == 3:
            if not np.all(mask_image[..., :3] == mask_image[..., :1]):
                raise ValueError("Mask must be grayscale.")
            mask_image = mask_image[..., 0]
        if not np.all(np.isin(mask_image, (0, 255))) or not np.any(mask_image):
            raise ValueError("Mask must contain 0/255 pixels and a nonempty selected region.")

    def import_yolo_model(self, ordinal, model_source, classes_source, *, expected_identifier,
                          **window_options):
        """Import a self-contained ONNX/class pair and commit the window in one guarded operation."""
        self._require_writable()
        element, fields = self._window(ordinal, expected_identifier)
        source, classes = Path(model_source), Path(classes_source)
        for path, suffix in ((source, ".onnx"), (classes, ".txt")):
            if path.suffix.lower() != suffix or not path.is_file() or _is_link(path):
                raise ValueError(f"Select a regular {suffix} file.")
        try:
            labels = classes.read_text(encoding="utf-8-sig").splitlines()
        except UnicodeError as exc:
            raise ValueError("Class file must use UTF-8.") from exc
        if (not labels or len(set(labels)) != len(labels)
                or any(not label.strip() or any(c in label for c in ",;\0") for label in labels)):
            raise ValueError("Class labels must be nonempty, unique and contain no separators.")
        if window_options.get("yolo_version") is None:
            raise ValueError("Select the imported model's YOLO version.")
        options = dict(window_options)
        config = copy.deepcopy(options.pop("extensions", None))
        if config is None:
            config = self._extensions(element)
            if fields[13].upper() != "YOLO_EX":
                for key in ("parameters", "limits", "text", "ocr", "recognition", "yolo"):
                    config.pop(key, None)
        config.update(version=1, model_source="recipe")
        folder = self.path.parent / "models" / "yolo"
        name = uuid.uuid4().hex
        model_path, classes_path = folder / f"model_{name}.onnx", folder / f"classes_{name}.txt"
        options.update(match_operator="YOLO_EX", yolo_model_file=model_path.name,
                       yolo_classes_file=classes_path.name, runtime_root=self.path.parent,
                       extensions=config)
        self._publish_assets(self.tree, [(source, model_path), (classes, classes_path)],
                             commit=lambda: self.update_window(
                                 ordinal, expected_identifier=expected_identifier, **options))
        return self.program

    def _publish_assets(self, tree, sources, *, commit=None):
        published = []
        temporary_files = []
        created_directories = []
        try:
            for source, destination in sources:
                for parent in (destination.parent, *destination.parents):
                    if parent == self.path.parent:
                        break
                    if parent.exists() and _is_link(parent):
                        raise ValueError("Linked asset directories cannot be edited.")
                if not destination.resolve().is_relative_to(self.path.parent):
                    raise ValueError("Asset destination escapes the working copy.")
                missing = []
                parent = destination.parent
                while not parent.exists():
                    missing.append(parent)
                    parent = parent.parent
                for parent in reversed(missing):
                    parent.mkdir()
                    created_directories.append(parent)
                temporary = destination.parent / f".asset-{uuid.uuid4().hex}.tmp"
                temporary_files.append(temporary)
                shutil.copyfile(source, temporary)
                with temporary.open("r+b") as stream:
                    stream.flush()
                    os.fsync(stream.fileno())
                self._require_writable()
                if self._before_commit is not None:
                    self._before_commit()
                self._require_writable()
                # All destinations have fresh names; never replace a shared asset.
                if destination.exists():
                    raise FileExistsError(destination)
                os.rename(temporary, destination)
                published.append(destination)
            if commit is None:
                self._save(tree)
            else:
                commit()
        except Exception:
            for destination in published:
                destination.unlink(missing_ok=True)
            raise
        finally:
            for temporary in temporary_files:
                temporary.unlink(missing_ok=True)
            for directory in reversed(created_directories):
                try:
                    directory.rmdir()
                except OSError:
                    pass

    def add_template(self, ordinal, source: Path, *, expected_identifier: str,
                     mask_source=None) -> Path:
        folder = self._template_folder(ordinal, expected_identifier)
        source = Path(source).resolve()
        if source.suffix.lower() not in IMAGE_EXTENSIONS or read_image(source) is None:
            raise ValueError("Template must be a readable image.")
        destination = folder / source.name
        while destination.exists():
            destination = folder / f"{source.stem}_{uuid.uuid4().hex[:8]}{source.suffix}"
        tree = copy.deepcopy(self.tree)
        sources = [(source, destination)]
        if mask_source is not None:
            mask_source = Path(mask_source).resolve()
            if mask_source.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError("Mask must be an image.")
            self._validate_mask(source, mask_source)
            relative = f"masks/{uuid.uuid4().hex}{mask_source.suffix.lower()}"
            element, fields = self._window(ordinal, expected_identifier, tree)
            config = self._extensions(element)
            config.setdefault("template_masks", {})[destination.name] = relative
            validate_extensions(fields[13], config)
            self._store_extensions(element, config)
            sources.append((mask_source, folder / relative))
        self._publish_assets(tree, sources)
        return destination

    def add_template_image(self, ordinal, image, rect, *, expected_identifier):
        """Publish a raw image ROI through the existing guarded asset transaction."""
        import cv2
        import numpy as np

        self._template_folder(ordinal, expected_identifier)
        if self._before_commit is not None:
            self._before_commit()
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim not in (2, 3) or min(image.shape[:2]) <= 0
                or (image.ndim == 3 and image.shape[2] not in (1, 3, 4))):
            raise ValueError("当前图像格式不可用，无法保存模板。")
        if (len(rect) != 4 or not all(math.isfinite(v) and v == int(v) for v in rect)):
            raise ValueError("模板区域必须是有效的整数坐标。")
        x1, y1, x2, y2 = map(int, rect)
        height, width = image.shape[:2]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("模板区域为空或超出当前图像，请重新框选。")
        crop = np.array(image[y1:y2, x1:x2], copy=True, order="C")
        name = f"template-live-{datetime.now():%Y%m%d-%H%M%S-%f}-{uuid.uuid4().hex[:8]}.png"
        # Staging stays inside the working copy and is removed on every exit path.
        with tempfile.TemporaryDirectory(prefix=".template-capture-", dir=self.path.parent) as folder:
            source = Path(folder) / name
            try:
                write_image(source, crop)
            except cv2.error as exc:
                raise ValueError("模板图像编码失败。") from exc
            return self.add_template(ordinal, source, expected_identifier=expected_identifier)

    def pair_template_mask(self, ordinal, template, mask_source, *, expected_identifier):
        folder = self._template_folder(ordinal, expected_identifier).resolve()
        template, mask_source = Path(template), Path(mask_source).resolve()
        if (template.resolve().parent != folder or not template.is_file() or _is_link(template)
                or template.suffix.lower() not in IMAGE_EXTENSIONS
                or mask_source.suffix.lower() not in IMAGE_EXTENSIONS):
            raise ValueError("Select a template in this window and a readable mask.")
        self._validate_mask(template, mask_source)
        tree = copy.deepcopy(self.tree)
        element, fields = self._window(ordinal, expected_identifier, tree)
        config = self._extensions(element)
        relative = f"masks/{uuid.uuid4().hex}{mask_source.suffix.lower()}"
        config.setdefault("template_masks", {})[template.name] = relative
        validate_extensions(fields[13], config)
        self._store_extensions(element, config)
        self._publish_assets(tree, [(mask_source, folder / relative)])
        return folder / relative

    def remove_template(self, ordinal, path: Path, *, expected_identifier: str):
        folder = self._template_folder(ordinal, expected_identifier).resolve()
        path = Path(path)
        if path.resolve().parent != folder or _is_link(path):
            raise ValueError("Only templates in this working copy window may be removed.")
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("Only image templates may be removed.")
        tree = copy.deepcopy(self.tree)
        element, fields = self._window(ordinal, expected_identifier, tree)
        config = self._extensions(element)
        if path.name in config.get("template_masks", {}):
            del config["template_masks"][path.name]
            validate_extensions(fields[13], config)
            self._store_extensions(element, config)
        temporary = folder / f".removed-{uuid.uuid4().hex}.tmp"
        self._require_writable()
        if self._before_commit is not None:
            self._before_commit()
        self._require_writable()
        os.rename(path, temporary)
        try:
            self._save(tree)
        except Exception:
            os.rename(temporary, path)
            raise
        else:
            temporary.unlink()
        # Old masks are retained for recovery and cannot become template candidates.
