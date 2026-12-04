"""Named starting configurations for the existing inspection operators."""

from dataclasses import dataclass
import math

from algorithm_registry import default_extensions, validate_extensions
from extended_algorithms import template_validation_settings


@dataclass(frozen=True)
class ItemPreset:
    key: str
    label: str
    operator: str
    kind: str
    format: str = ""


ITEM_PRESETS = (
    ItemPreset("ocr_exact", "OCR · 文字完全一致", "AIOCR_EX", "ocr"),
    ItemPreset("ocr_contains", "OCR · 包含指定文字", "AIOCR_EX", "ocr"),
    ItemPreset("code128", "条形码 · Code 128", "BARCODE", "barcode", "CODE_128"),
    ItemPreset("qr_code", "二维码 · QR Code", "QR_CODE", "barcode", "QR_CODE"),
    ItemPreset("data_matrix", "二维码 · Data Matrix", "DATAMATRIX", "barcode", "DATA_MATRIX"),
    ItemPreset("template_match", "图像模板匹配", "TemplateMatch", "template"),
    ItemPreset("gray_range", "灰度均值范围", "AVERAGE", "gray"),
    ItemPreset("custom", "自定义测试项", "AVERAGE", "custom"),
)


def item_preset(key):
    for preset in ITEM_PRESETS:
        if preset.key == key:
            return preset
    raise ValueError("请选择有效的测试项模板。")


def preset_configuration(key, values=None):
    """Validate all criteria before a recipe transaction can publish the item."""
    preset = item_preset(key)
    values = {} if values is None else values
    if not isinstance(values, dict):
        raise ValueError("模板配置必须是参数对象。")
    allowed = {
        "ocr": {"text", "case_sensitive", "remove_spaces", "min_confidence", "timeout_ms"},
        "barcode": {"mode", "text"},
        "template": {"score", "template_validation"},
        "gray": {"lower", "upper"},
        "custom": set(),
    }[preset.kind]
    if set(values) - allowed:
        raise ValueError("模板含有不适用的参数。")

    def number(name, label, maximum):
        value = values.get(name)
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not 0 <= value <= maximum):
            raise ValueError(f"{label}须为 0 至 {maximum} 之间的数值。")
        return value

    parameters = {}
    config = default_extensions(preset.operator)
    if preset.kind in {"ocr", "barcode"}:
        recognition = {"min_count": 1, "max_count": 512 if preset.kind == "ocr" else 1}
        mode = ("exact" if key == "ocr_exact" else "contains") if preset.kind == "ocr" else values.get("mode")
        if mode not in {"exact", "contains", "readable"}:
            raise ValueError("请选择条码的判定方式。")
        if mode != "readable":
            text = values.get("text")
            if not isinstance(text, str) or not text.strip() or len(text) > 65536:
                raise ValueError("请填写需要核对的文字或条码内容。")
            recognition["expected_text" if mode == "exact" else "contains"] = text
        elif "text" in values:
            raise ValueError("仅检查读出时不应包含内容核对条件。")
        if preset.kind == "ocr":
            recognition.update(
                case_sensitive=values.get("case_sensitive", True),
                remove_spaces=values.get("remove_spaces", False),
                min_confidence=values.get("min_confidence", 0.8),
                timeout_ms=values.get("timeout_ms", 30000),
            )
        else:
            recognition["formats"] = [preset.format]
        config["recognition"] = recognition
    elif preset.kind == "gray":
        lower = number("lower", "灰度下限", 255)
        upper = number("upper", "灰度上限", 255)
        if lower > upper:
            raise ValueError("灰度下限不能大于上限。")
        parameters = {0: upper, 1: lower}
    elif preset.kind == "template":
        parameters = {0: 100, 1: number("score", "最低匹配分数", 100), 2: 0, 3: 0, 4: 0}
        if "template_validation" in values:
            if not isinstance(values["template_validation"], dict):
                raise ValueError("模板内容校验配置必须为参数对象。")
            config["template_validation"] = template_validation_settings(values["template_validation"])
    validate_extensions(preset.operator, config)
    return preset, parameters, config
