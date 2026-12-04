"""Recipe-owned full-frame editing references, independent of template crops."""

from pathlib import Path
import stat


def scene_image_path(program, camera=1, inspection=None):
    """Resolve a camera's saved scene without ever selecting a library crop."""
    root = Path(program.path).parent.resolve()
    records = program.extensions.get("editor_images", {})
    if not isinstance(records, dict):
        raise ValueError("Invalid editor reference images.")
    if inspection is None:
        inspection = next((w.inspection for w in program.windows if w.camera == camera), 1)
    record = records.get(f"{camera}:{inspection}")
    if record is not None:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError("Invalid editor reference image path.")
        relative = Path(record["path"])
        candidate = root / relative
        if relative.is_absolute() or not candidate.resolve().is_relative_to(root):
            raise ValueError("Editor reference image escaped the recipe.")
        for item in (candidate, *candidate.parents):
            if item == root:
                break
            if item.is_symlink() or (item.exists() and getattr(item.lstat(), "st_file_attributes", 0)
                                     & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
                raise ValueError("Editor reference images cannot use linked paths.")
        if not candidate.is_file():
            raise ValueError(f"Editor reference image is missing: {relative}")
        return candidate
    if not root.is_dir():
        return None
    for suffix in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        target = f"current_{camera}_{inspection}{suffix}"
        for candidate in root.iterdir():
            if candidate.is_file() and candidate.name.casefold() == target:
                return candidate
    if camera == 1 and not records:
        preferred = root / "current.jpg"
        if preferred.is_file():
            return preferred
        candidates = sorted(
            (p for p in root.iterdir() if p.is_file() and
             p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}),
            key=lambda p: p.name.casefold())
        return candidates[0] if candidates else None
    return None
