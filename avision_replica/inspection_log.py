"""Readable logs derived from completed inspection evidence, without rerunning rules."""

from __future__ import annotations

import json
import math
import unicodedata


OCR_OPERATORS = {"AIOCR", "AIOCR_EX", "OCR"}
BARCODE_OPERATORS = {"BARCODE", "QRCODE", "QR_CODE", "QR", "DATAMATRIX", "DATA_MATRIX"}
CHECK_LABELS = {
    "decoded": "读出内容", "count": "识别数量", "confidence": "置信度范围",
    "raw_length": "原始长度", "text_present": "处理后非空", "length": "处理后长度",
    "expected_text": "文字完全一致", "contains": "包含文字", "starts_with": "开头文字",
    "ends_with": "结尾文字", "similarity": "文字相似度", "reverse_match": "反向匹配",
}
CONTENT_CHECKS = {"expected_text", "contains", "starts_with", "ends_with", "similarity"}


def log_value(value, field_limit=None):
    """Keep untrusted recognized text on one physical log line."""
    text = json.dumps(value, ensure_ascii=False, default=str)
    text = "".join(f"\\u{ord(c):04x}" if unicodedata.category(c) in {"Cc", "Cf", "Zl", "Zp"}
                   else c for c in text)
    if field_limit is not None and len(text) > field_limit:
        return text[:field_limit] + "...（完整内容见保存日志）"
    return text


def result_metric_text(record):
    metric = record.metric
    if not isinstance(metric, (int, float)) or isinstance(metric, bool) or not math.isfinite(metric):
        return ""
    text = f"{metric:.3f}"
    score = next((check for check in record.checks if check.get("name") == "score"), None)
    if score is not None:
        lower, upper = score.get("lower"), score.get("upper")
        if (isinstance(lower, (int, float)) and not isinstance(lower, bool) and math.isfinite(lower)
                and isinstance(upper, (int, float)) and not isinstance(upper, bool) and math.isfinite(upper)):
            text += f" ({lower:g}..{upper:g})"
    return text


def result_output_text(record, *, field_limit=180):
    """Show recognized content beside the decision without rerunning recognition."""
    operator = record.match_operator.upper()
    evidence = record.inference if isinstance(record.inference, dict) else {}
    completed = "raw_text" in evidence and not evidence.get("error_code")
    quote = lambda value: log_value(value, field_limit)
    if operator in OCR_OPERATORS:
        if completed:
            text = evidence.get("text", "")
            raw = evidence.get("raw_text", "")
            output = f"OCR={quote(text)}"
            if raw != text:
                output += f" | 原始={quote(raw)}"
            return output
        if "raw_text" in evidence:
            return f"未完成识别 | 原始={quote(evidence['raw_text'])}"
        return "识别未完成" if evidence else "未执行识别"
    if operator in BARCODE_OPERATORS:
        detections = record.detections or []
        if detections:
            values = []
            for detection in detections[:8]:
                code = detection.get("format") or operator
                raw = detection.get("raw_text", detection.get("text", ""))
                text = detection.get("text", raw)
                value = f"{code}={quote(text)}"
                if raw != text:
                    value += f" (原始={quote(raw)})"
                values.append(value)
            if len(detections) > 8:
                values.append(f"...另有{len(detections) - 8}项")
            return " | ".join(values)
        if completed:
            return f"{operator}={quote(evidence.get('text', ''))}"
        if "raw_text" in evidence:
            return f"未完成识别 | 原始={quote(evidence['raw_text'])}"
        return "识别未完成" if evidence else "未执行识别"
    return ""


def _check_lines(check, quote, *, reference=False):
    name = check.get("name", "")
    passed = check.get("passed") is True
    if name in CONTENT_CHECKS or name == "reverse_match" or not passed or reference:
        state = ("参考条件" if reference else "通过") if passed else (
            "参考条件不满足" if reference else "未通过")
        detail = f"{CHECK_LABELS.get(name, name)}：{state}"
        if "detection_index" in check:
            detail += f" / 内容{check['detection_index'] + 1}"
        if "expected" in check:
            detail += f" | 期望={quote(check['expected'])}"
        if "value" in check:
            detail += f" | 实际={quote(check['value'])}"
        if "lower" in check or "upper" in check:
            detail += f" | 下限={quote(check.get('lower'))} | 上限={quote(check.get('upper'))}"
        yield "  " + detail
    for child in check.get("content_checks", []):
        yield from _check_lines(child, quote, reference=True)


def run_log_lines(program, run, *, channel=None, inspection=None, field_limit=None):
    """Format all items, including skipped/failed recognition and ordinary operators."""
    from region_labels import region_numbers
    numbers = region_numbers(program)
    quote = lambda value: log_value(value, field_limit)
    yield (f"检测时间={quote(run.started_at)} | 记录={quote(run.run_id)}"
           f" | 工程={quote(program.name)} | 扫码条码={quote(run.operator.get('barcode', ''))}"
           f" | 本次判定={run.overall}")
    specs = {spec.index: spec for spec in program.windows}
    for record in run.records:
        spec = specs.get(record.index)
        camera = channel if channel is not None else run.acquisition.get(
            "channel", spec.camera if spec else 1)
        step = inspection if inspection is not None else run.acquisition.get(
            "inspection", spec.inspection if spec else 1)
        operator = record.match_operator.upper()
        is_ocr = operator in OCR_OPERATORS
        recognition = is_ocr or operator in BARCODE_OPERATORS
        label = "OCR" if is_ocr else "条码" if recognition else record.match_operator
        identifier = f" ({quote(spec.identifier)})" if spec else ""
        pair = numbers.get(record.index)
        region = f" | 组{pair[0]}/区域{pair[1]}" if pair else ""
        yield (f"相机{camera} / 步骤{step} / 测试项{record.index}{identifier}"
               f"{region} | {label} | {record.result}")
        if not recognition:
            yield f"  {quote(record.message)}"
            continue
        evidence = record.inference
        completed = "raw_text" in evidence and not evidence.get("error_code")
        if completed:
            yield f"  识别内容={quote(evidence.get('text', ''))}"
            if is_ocr:
                yield f"  原始内容={quote(evidence['raw_text'])}"
            if not record.detections:
                yield "  未识别到文字" if is_ocr else "  未识别到条码"
        else:
            yield "  未完成识别" if evidence else "  未执行识别"
        for index, detection in enumerate(record.detections, 1):
            line = (f"  内容{index} | 码制={quote(detection.get('format', ''))}"
                    f" | 原始内容={quote(detection.get('raw_text', detection.get('text', '')))}")
            if completed and not is_ocr:
                line += f" | 处理后内容={quote(detection.get('text', ''))}"
            confidence = detection.get("confidence")
            if is_ocr and isinstance(confidence, (int, float)):
                line += f" | 置信度={confidence:.2%}"
            yield line
        if "elapsed_ms" in record.measurements:
            yield f"  耗时={quote(record.measurements['elapsed_ms'])} ms"
        for check in record.checks:
            yield from _check_lines(check, quote)
        if evidence.get("error_code"):
            yield f"  错误={quote(evidence['error_code'])}"
        if record.result != "OK" or evidence.get("error_code"):
            yield f"  原因={quote(record.message)}"
    for limitation in run.limitations:
        yield f"提示：{quote(limitation)}"
