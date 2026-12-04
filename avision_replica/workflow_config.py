"""Recipe workflow rules shared by the worker and its administration form."""

from __future__ import annotations

import copy
from difflib import SequenceMatcher
import hashlib
import math
from types import SimpleNamespace

from recipe_geometry import asset_path


def _product_mode(workflow):
    products = workflow.get("products", {})
    if not isinstance(products, dict) or set(products) - {"mode"}:
        raise ValueError("产品模式配置无效")
    mode = products.get("mode", "single_product")
    if not isinstance(mode, str) or mode not in ("single_product", "per_camera"):
        raise ValueError("产品模式必须为 single_product 或 per_camera")
    return mode


def product_mode(program) -> str:
    """Legacy recipes retain the one-product, all-camera cycle."""
    extensions = getattr(program, "extensions", {})
    if not isinstance(extensions, dict):
        raise ValueError("工程扩展配置必须为对象")
    workflow = validate_workflow(extensions.get("workflow", {}))
    return _product_mode(workflow)


def product_channels(program) -> list[int]:
    """Return the validated union of enabled channels across every step."""
    from camera_group import sequence_steps
    return sorted({channel for channels in sequence_steps(program).values() for channel in channels})


def validate_workflow(value):
    if not isinstance(value, dict):
        raise ValueError("流程配置必须为对象")
    allowed = {"acquisition", "barcode_rules", "barcode_filter", "result_script", "alignment",
               "products", "camera_barcode", "text_comparisons"}
    if set(value) - allowed:
        raise ValueError("流程配置包含未知字段")
    from camera_group import acquisition_settings
    settings = acquisition_settings(SimpleNamespace(extensions={"workflow": value}))
    if _product_mode(value) == "per_camera" and settings["mode"] == "external_trigger":
        raise ValueError("独立产品模式不支持跨相机硬件同步触发，请使用单产品模式")
    rules = value.get("barcode_rules", {})
    if not isinstance(rules, dict) or set(rules) - {
            "raw_min", "raw_max", "prefix", "suffix", "similarity_text",
            "similarity_min", "similarity_max", "reverse_match"}:
        raise ValueError("扩展条码规则无效")
    for name, default in (("raw_min", 0), ("raw_max", 4096)):
        v = rules.get(name, default)
        if type(v) is not int or not 0 <= v <= 4096:
            raise ValueError("原始码长范围必须为0至4096")
    if rules.get("raw_min", 0) > rules.get("raw_max", 4096):
        raise ValueError("原始码长上下限倒置")
    for name in ("prefix", "suffix", "similarity_text"):
        if not isinstance(rules.get(name, ""), str) or len(rules.get(name, "")) > 2048:
            raise ValueError("条码比较内容过长或无效")
    for name, default in (("similarity_min", 0.0), ("similarity_max", 1.0)):
        v = rules.get(name, default)
        if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError("相似度范围必须为0至1")
    if rules.get("similarity_min", 0) > rules.get("similarity_max", 1):
        raise ValueError("相似度上下限倒置")
    if type(rules.get("reverse_match", False)) is not bool:
        raise ValueError("反向判定必须为布尔值")
    if rules.get("reverse_match") and not any(rules.get(k) for k in (
            "prefix", "suffix", "similarity_text")):
        raise ValueError("反向判定至少需要一项内容规则")
    for key in ("barcode_filter", "result_script"):
        script = value.get(key, {})
        if not isinstance(script, dict) or set(script) - {"enabled", "path", "timeout_ms"}:
            raise ValueError("脚本配置无效")
        if type(script.get("enabled", False)) is not bool:
            raise ValueError("脚本启用状态无效")
        path = script.get("path", "")
        if not isinstance(path, str) or len(path) > 4096 or (script.get("enabled") and not path):
            raise ValueError("请选择脚本文件")
        timeout = script.get("timeout_ms", 3000)
        if type(timeout) is not int or not 50 <= timeout <= 10000:
            raise ValueError("脚本时限必须为50至10000毫秒")
    result = copy.deepcopy(value)
    if "camera_barcode" in value:
        from camera_barcode_trigger import validate_camera_barcode
        result["camera_barcode"] = validate_camera_barcode(value["camera_barcode"])
    if "text_comparisons" in value:
        from text_comparison import validate_text_comparisons
        result["text_comparisons"] = validate_text_comparisons(value["text_comparisons"])
    return result


def apply_text_rules(text, rules, *, raw_text=None):
    validate_workflow({"barcode_rules": rules})
    raw = text if raw_text is None else raw_text
    if not isinstance(raw, str) or not rules.get("raw_min", 0) <= len(raw) <= rules.get("raw_max", 4096):
        raise ValueError("原始条码长度不符合工程规则")
    checks = []
    if rules.get("prefix"):
        checks.append(text.startswith(rules["prefix"]))
    if rules.get("suffix"):
        checks.append(text.endswith(rules["suffix"]))
    if rules.get("similarity_text"):
        if len(text) > 4096:
            raise ValueError("条码超出相似度比较长度限制")
        ratio = SequenceMatcher(None, text, rules["similarity_text"], autojunk=False).ratio()
        checks.append(rules.get("similarity_min", 0) <= ratio <= rules.get("similarity_max", 1))
    passed = all(checks)
    if rules.get("reverse_match"):
        passed = not passed
    if not passed:
        raise ValueError("条码内容不符合工程规则")
    return text


def _source(program, settings):
    path = asset_path(program.path.parent, settings["path"])
    if path.stat().st_size > 65536:
        raise ValueError("脚本超过64KB")
    payload = path.read_bytes()
    return payload.decode("utf-8-sig"), hashlib.sha256(payload).hexdigest()


def prepare_operator(operator, program, rules, cancel_event=None):
    """Called in the detection worker before acquisition, never on the UI thread."""
    from barcode_rules import validate_rules
    rules = validate_rules(rules)
    workflow = validate_workflow(program.extensions.get("workflow", {}))
    result = copy.deepcopy(operator)
    raw = result.get("raw_barcode", result.get("barcode", ""))
    text = raw
    script = workflow.get("barcode_filter", {})
    if script.get("enabled"):
        from script_rules import filter_barcode
        source, digest = _source(program, script)
        response = filter_barcode(
            text, source=source, timeout_ms=script.get("timeout_ms", 3000),
            cancel_event=cancel_event)
        if response["result"] != "OK":
            raise ValueError(f"条码过滤失败：{response['message']}")
        text = response["text"]
        result.update(filtered_barcode=text, filter_sha256=digest)
    if rules[1]:
        text = text[rules[2] - 1:rules[2] - 1 + rules[3]]
    else:
        text = text.replace(" ", "")
    if rules[4] and len(text) != rules[5]:
        raise ValueError(f"条码长度应为{rules[5]}，实际为{len(text)}")
    if rules[6] and rules[6] not in text:
        raise ValueError("条码未包含指定内容")
    result["barcode"] = apply_text_rules(text, workflow.get("barcode_rules", {}), raw_text=raw)
    result.pop("deferred_filter", None)
    return result


def apply_run_hook(run, program, cancel_event=None):
    workflow = validate_workflow(program.extensions.get("workflow", {}))
    script = workflow.get("result_script", {})
    if not script.get("enabled") or run.overall not in {"OK", "NG", "PREVIEW"}:
        return run
    from script_rules import apply_result_hook
    try:
        source, digest = _source(program, script)
        response = apply_result_hook({
            "result": run.overall, "message": "", "operator": run.operator,
            "recipe_name": program.name,
            "records": [{"index": record.index, "result": record.result,
                         "measurements": record.measurements, "checks": record.checks}
                        for record in run.records],
        }, source, timeout_ms=script.get("timeout_ms", 3000), cancel_event=cancel_event)
        run.overall = response["result"]
        run.recipe["result_script"] = {
            **response.get("script_rule", {}),
            "requested_result": response.get("script_rule", {}).get("result"),
            "sha256": digest, "message": response.get("message", ""),
            "result": response["result"]}
        if response.get("error_code"):
            run.limitations.append(response["message"])
    except (OSError, ValueError) as exc:
        run.overall = "NG" if run.overall == "NG" else "PREVIEW"
        run.limitations.append(f"检测结束脚本失败：{exc}")
    if cancel_event is not None and cancel_event.is_set():
        from engine import InspectionCancelled
        raise InspectionCancelled()
    return run
