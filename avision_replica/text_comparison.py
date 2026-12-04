"""Exact recognition comparisons within one identified product detection cycle."""

from __future__ import annotations

import copy
import json


_OPERATORS = {
    "OCR": "OCR", "AIOCR": "OCR", "AIOCR_EX": "OCR",
    "BARCODE": "BARCODE", "QR": "QRCODE", "QRCODE": "QRCODE", "QR_CODE": "QRCODE",
    "DATAMATRIX": "DATAMATRIX", "DATA_MATRIX": "DATAMATRIX",
}
_SEVERITY = {"OK": 0, "PREVIEW": 1, "NG": 2, "ERROR": 3}


def _operator(value):
    return _OPERATORS.get(value.upper()) if isinstance(value, str) else None


def _workflow(program):
    extensions = getattr(program, "extensions", {})
    if not isinstance(extensions, dict) or not isinstance(extensions.get("workflow", {}), dict):
        raise ValueError("文字比较的流程配置必须为对象。")
    return extensions.get("workflow", {})


def validate_text_comparisons(value):
    """Return independent rules with explicit defaults; never validate workflows."""
    if not isinstance(value, list):
        raise ValueError("文字比较配置 text_comparisons 必须为列表。")
    allowed = {"name", "enabled", "left_id", "right_id", "ignore_spaces", "case_sensitive"}
    normalized = []
    for position, rule in enumerate(value, 1):
        if not isinstance(rule, dict) or set(rule) - allowed:
            raise ValueError(f"第 {position} 条文字比较含有无效或未知字段。")
        for key in ("name", "left_id", "right_id"):
            if not isinstance(rule.get(key), str) or not rule[key].strip():
                label = {"name": "名称", "left_id": "左侧窗口 ID", "right_id": "右侧窗口 ID"}[key]
                raise ValueError(f"第 {position} 条文字比较的{label}必须为非空文本。")
        item = copy.deepcopy(rule)
        for key, default in (("enabled", True), ("ignore_spaces", False), ("case_sensitive", True)):
            if type(item.get(key, default)) is not bool:
                label = {"enabled": "启用状态", "ignore_spaces": "忽略空白", "case_sensitive": "区分大小写"}[key]
                raise ValueError(f"第 {position} 条文字比较的{label}必须为布尔值。")
            item.setdefault(key, default)
        normalized.append(item)
    return normalized


def validate_text_comparison_program(program, rules=None):
    """Validate enabled stable-ID references and return normalized copied rules.

    This deliberately has no dependency on workflow_config: its save validator
    calls us with a proposed workflow. Filtered per-camera recipes cannot prove
    ownership of absent references, so enabled comparisons require single_product.
    """
    workflow = _workflow(program)
    normalized = validate_text_comparisons(
        workflow.get("text_comparisons", []) if rules is None else rules)
    enabled = [rule for rule in normalized if rule["enabled"]]
    if not enabled:
        return normalized
    products = workflow.get("products", {})
    if not isinstance(products, dict) or products.get("mode", "single_product") != "single_product":
        raise ValueError("文字比较仅支持同一产品模式（single_product）；各相机独立产品模式（per_camera）不能启用文字比较。")
    windows = program.windows
    for rule in enabled:
        if rule["left_id"] == rule["right_id"]:
            raise ValueError(f"文字比较 {rule['name']!r} 的左右来源必须是不同的窗口 ID。")
        for key in ("left_id", "right_id"):
            identifier = rule[key]
            matches = [spec for spec in windows if spec.identifier == identifier]
            if len(matches) != 1:
                raise ValueError(f"文字比较的窗口 ID {identifier!r} 不存在或重复，无法唯一确定来源。")
            spec = matches[0]
            if spec.enabled is not True or spec.draft or spec.parse_error:
                raise ValueError(f"文字比较的窗口 {identifier!r} 必须已启用、配置有效且不是草稿。")
            if _operator(spec.match_operator) is None:
                raise ValueError(f"文字比较的窗口 {identifier!r} 必须使用 OCR、条码、二维码或 DataMatrix 识别。")
            if (type(spec.camera) is not int or not 1 <= spec.camera <= 8
                    or type(spec.inspection) is not int or spec.inspection < 1):
                raise ValueError(f"文字比较的窗口 {identifier!r} 相机或步骤无效：相机须为 1–8，步骤须为正整数。")
            if (type(spec.index) is not int or spec.index < 1
                    or sum(other.index == spec.index for other in windows) != 1):
                raise ValueError(f"文字比较的窗口 {identifier!r} 测试项编号无效或重复。")
            owners = [component for component in program.components if spec.index in component.window_indices]
            if any(component.skipped for component in owners):
                raise ValueError(f"文字比较的窗口 {identifier!r} 所属元件已跳过，不能作为识别来源。")
            if len(owners) > 1 or any(
                    component.camera != spec.camera or component.inspection != spec.inspection
                    for component in owners):
                raise ValueError(f"文字比较的窗口 {identifier!r} 元件归属或相机、步骤不一致。")
    return normalized


def _entries(payload):
    from camera_group import GroupRun, SequenceRun
    if isinstance(payload, SequenceRun):
        return [(step, channel, item.run, group, payload)
                for step, group in payload.steps.items() for channel, item in group.channels.items()]
    if isinstance(payload, GroupRun):
        return [(None, channel, item.run, payload, None) for channel, item in payload.channels.items()]
    return [(None, None, payload[2], None, None)]


def _same_identity(metadata, key, expected, *, required=False):
    return ((key not in metadata and not required)
            or (type(metadata.get(key)) is type(expected) and metadata.get(key) == expected))


def _identity_error(entry, snapshot):
    step, channel, run, group, sequence = entry
    metadata = run.acquisition
    if not isinstance(metadata, dict) or not isinstance(run.run_id, str) or not run.run_id:
        return "来源检测记录缺少有效的本轮标识。"
    if channel is None:
        # A tuple carries exactly one input image, so it cannot attest multiple
        # camera/step routes even if the unfiltered recipe contains their records.
        routes = {(row.get("camera"), row.get("inspection"))
                  for row in run.recipe["windows"] if row.get("enabled") is True}
        if len(routes) != 1:
            return "单张图片不能证明多个相机或步骤的识别来源。"
        channel, step = snapshot["camera"], snapshot["inspection"]
    if type(channel) is not int or snapshot["camera"] != channel:
        return "来源相机与本轮结果所属通道不一致。"
    if step is not None and (type(step) is not int or snapshot["inspection"] != step):
        return "来源检测步骤与本轮结果所属步骤不一致。"
    expected_step = snapshot["inspection"] if step is None else step
    for key, expected, required in (
            ("channel", channel, group is not None),
            ("inspection", expected_step, sequence is not None),
            ("product_channel", channel, False)):
        if not _same_identity(metadata, key, expected, required=required):
            return f"来源身份字段 {key} 缺失或与本轮结果不一致。"
    if group is not None:
        if (not isinstance(group.cycle_id, str) or not group.cycle_id
                or not _same_identity(metadata, "cycle_id", group.cycle_id, required=True)
                or not _same_identity(group.acquisition, "cycle_id", group.cycle_id)):
            return "来源周期标识缺失或属于其他检测周期。"
        capture_id = group.acquisition.get("capture_id")
        if capture_id is not None and not _same_identity(
                metadata, "capture_id", capture_id, required=True):
            return "来源图像属于其他采集批次。"
        for other_channel, item in group.channels.items():
            other = item.run.acquisition
            if (other_channel != channel and metadata.get("backend")
                    and metadata["backend"] == other.get("backend")
                    and any(metadata.get(key) and metadata[key] == other.get(key)
                            for key in ("identifier", "serial"))):
                return "不同相机通道使用了同一物理相机标识。"
        frames = group.acquisition.get("frames")
        if frames is not None:
            if not isinstance(frames, list):
                return "本轮相机帧身份凭据无效。"
            matching = [frame for frame in frames if isinstance(frame, dict)
                        and type(frame.get("channel")) is int and frame["channel"] == channel]
            if len(matching) != 1:
                return "本轮相机帧身份缺失或重复。"
            for key in ("backend", "identifier", "serial", "channel", "inspection", "cycle_id",
                        "sequence_id", "capture_id", "frame_number", "device_timestamp_ticks"):
                if key in matching[0] and not _same_identity(
                        metadata, key, matching[0][key], required=True):
                    return f"来源相机帧的 {key} 与本轮采集凭据不一致。"
    elif "cycle_id" in metadata and metadata["cycle_id"] != run.run_id:
        return "单图识别携带了其他检测周期的身份信息。"
    if group is None and "sequence_id" in metadata:
        return "单图识别不能复用其他检测序列的身份信息。"
    if sequence is not None:
        if (not isinstance(sequence.cycle_id, str) or not sequence.cycle_id
                or not _same_identity(sequence.acquisition, "sequence_id", sequence.cycle_id, required=True)
                or not _same_identity(group.acquisition, "sequence_id", sequence.cycle_id, required=True)
                or not _same_identity(metadata, "sequence_id", sequence.cycle_id, required=True)
                or not _same_identity(group.acquisition, "inspection", step, required=True)):
            return "来源序列或步骤标识缺失，或属于其他检测序列。"
    return ""


def _empty_source(identifier, spec=None):
    return {"window_id": identifier, "channel": spec.camera if spec else None,
            "inspection": spec.inspection if spec else None, "run_id": None, "index": None,
            "raw_text": None, "text": None, "normalized_text": None,
            "result": "PREVIEW", "reason": "识别来源不可用。"}


def _read_source(identifier, spec, entries, rule):
    source = _empty_source(identifier, spec)

    def failed(reason, result="ERROR"):
        source.update(result=result, reason=reason)
        return source

    candidates = []
    for entry in entries:
        run = entry[2]
        windows = run.recipe.get("windows", [])
        if not isinstance(windows, list) or any(not isinstance(row, dict) for row in windows):
            return failed("识别来源的工程快照无效。")
        candidates.extend((entry, row) for row in windows if row.get("identifier") == identifier)
    if not candidates:
        return failed("本轮工程快照中缺少来源窗口的稳定 ID。", "PREVIEW")
    if len(candidates) != 1:
        return failed("本轮工程快照中的来源窗口 ID 重复，无法唯一匹配。")
    entry, snapshot = candidates[0]
    run = entry[2]
    for key in ("camera", "inspection"):
        if type(snapshot.get(key)) is not int or snapshot[key] != getattr(spec, key):
            return failed(f"来源快照的 {key} 与所选窗口不一致。")
    if (snapshot.get("enabled") is not True
            or _operator(snapshot.get("match_operator")) != _operator(spec.match_operator)):
        return failed("来源快照不是所选的已启用识别窗口。")
    identity_error = _identity_error(entry, snapshot)
    if identity_error:
        return failed(identity_error)
    index = snapshot.get("index")
    if (type(index) is not int or index < 1
            or sum(row.get("index") == index for row in run.recipe["windows"]) != 1):
        return failed("来源快照的测试项编号无效或重复。")
    records = [record for record in run.records if record.index == index]
    if not records:
        return failed("本轮缺少该窗口的实际检测记录。", "PREVIEW")
    if len(records) != 1 or type(records[0].index) is not int:
        return failed("本轮检测记录编号无效或重复。")
    record = records[0]
    if _operator(record.match_operator) != _operator(spec.match_operator):
        return failed("检测记录的识别算子与所选窗口不一致。")
    source.update(index=record.index, run_id=run.run_id)
    evidence = record.inference
    if not isinstance(evidence, dict):
        return failed("来源检测记录缺少识别证据。", "PREVIEW")
    raw, text = evidence.get("raw_text"), evidence.get("text")
    source.update(raw_text=raw if isinstance(raw, str) else None,
                  text=text if isinstance(text, str) else None)
    if isinstance(text, str):
        normalized = "".join(text.split()) if rule["ignore_spaces"] else text
        source["normalized_text"] = normalized if rule["case_sensitive"] else normalized.casefold()
    if record.result == "ERROR":
        return failed("来源识别记录发生错误（ERROR）。")
    if record.result != "OK" or evidence.get("result") != "OK" or evidence.get("error_code"):
        return failed(f"来源识别未通过：{record.message}", "PREVIEW")
    checks = record.checks
    inference_checks = evidence.get("checks", [])
    if (not isinstance(checks, list) or not checks or not isinstance(inference_checks, list)
            or not inference_checks
            or any(not isinstance(check, dict) or check.get("passed") is not True
                   for check in checks + inference_checks)
            or not any(check.get("name") == "decoded" for check in inference_checks)):
        return failed("来源解码、置信度或识别条件未通过，或缺少完整检查证据。", "PREVIEW")
    if (not isinstance(raw, str) or not raw.strip() or not isinstance(text, str)
            or not source["normalized_text"].strip()):
        return failed("来源原始内容或规范化后的识别文本为空或不可用。", "PREVIEW")
    source.update(result="OK", reason="本轮识别已通过，来源有效。")
    return source


def evaluate_text_comparisons(payload, program):
    """Return fresh evidence; never consult a previous acquisition's comparisons."""
    from camera_group import GroupRun, SequenceRun
    cycle_id = payload.cycle_id if isinstance(payload, (GroupRun, SequenceRun)) else payload[2].run_id
    try:
        rules = validate_text_comparisons(_workflow(program).get("text_comparisons", []))
    except ValueError as exc:
        return [{"name": "文字比较配置", "cycle_id": cycle_id,
                 "result": "ERROR", "passed": False, "reason": str(exc),
                 "left": _empty_source(None), "right": _empty_source(None)}]
    entries = _entries(payload)
    results = []
    for rule in rules:
        if not rule["enabled"]:
            continue
        row = {**rule, "cycle_id": cycle_id, "result": "ERROR", "passed": False,
               "left": _empty_source(rule["left_id"]), "right": _empty_source(rule["right_id"])}
        results.append(row)
        try:
            validate_text_comparison_program(program, [rule])
        except ValueError as exc:
            row["reason"] = str(exc)
            continue
        specs = {spec.identifier: spec for spec in program.windows}
        for side in ("left", "right"):
            identifier = rule[f"{side}_id"]
            row[side] = _read_source(identifier, specs[identifier], entries, rule)
        failed = [row[side] for side in ("left", "right") if row[side]["result"] != "OK"]
        if failed:
            row["result"] = max((source["result"] for source in failed), key=_SEVERITY.__getitem__)
            row["reason"] = "；".join(f"{label}来源：{row[side]['reason']}"
                                      for side, label in (("left", "左"), ("right", "右"))
                                      if row[side]["result"] != "OK")
        else:
            row["passed"] = row["left"]["normalized_text"] == row["right"]["normalized_text"]
            row["result"] = "OK" if row["passed"] else "NG"
            row["reason"] = "规范化后的识别文本完全一致。" if row["passed"] else "规范化后的识别文本不一致。"
    return results


def _comparison_result(measured, evidence, entries):
    states = [measured if measured in _SEVERITY else "PREVIEW"]
    states.extend(row["result"] for row in evidence)
    for _step, _channel, run, _group, _sequence in entries:
        states.extend(record.result for record in run.records if record.result in _SEVERITY)
        states.append(run.overall if run.overall in _SEVERITY else "PREVIEW")
        if run.limitations:
            states.append("PREVIEW")
    return max(states, key=_SEVERITY.__getitem__)


def text_comparison_export_result(payload, measured):
    """Verify stored comparisons against this payload; return the pre-hook floor.

    No recognition or scripts are executed, and no saved evidence is changed.
    None means this payload has neither enabled rules nor comparison evidence.
    """
    from camera_group import GroupRun
    groups = [payload] if isinstance(payload, GroupRun) else list(payload.steps.values())
    items = [item for group in groups for item in group.channels.values()]
    if not items:
        raise ValueError("文字比较导出缺少完整的相机检测记录。")
    signatures = []
    for item in items:
        workflow = _workflow(item.program)
        signatures.append({
            "rules": validate_text_comparisons(workflow.get("text_comparisons", [])),
            "products": workflow.get("products", {}),
            "result_script": workflow.get("result_script", {}),
        })
    acquisition = payload.acquisition
    decision = acquisition.get("decision", {})
    enabled = any(rule["enabled"] for signature in signatures for rule in signature["rules"])
    has_evidence = (acquisition.get("text_comparisons")
                    or any(item.run.acquisition.get("text_comparisons") for item in items)
                    or isinstance(decision, dict) and decision.get("text_comparisons_enabled"))
    if not enabled and not has_evidence:
        return None

    # JSON equality also rejects bool/int substitutions in copied evidence.
    encode = lambda value: json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    signature = encode(signatures[0])
    if any(encode(other) != signature for other in signatures[1:]):
        raise ValueError("各相机保存的文字比较或结果脚本配置不一致，不能导出。")
    program = copy.copy(items[0].program)
    if any(item.program.path != program.path for item in items):
        raise ValueError("文字比较的来源属于不同工程，不能导出。")
    program.windows = [spec for item in items for spec in item.program.windows]
    program.components = tuple(component for item in items for component in item.program.components)
    validate_text_comparison_program(program)
    expected = evaluate_text_comparisons(payload, program)
    if not enabled or not expected or encode(acquisition.get("text_comparisons")) != encode(expected):
        raise ValueError("文字比较证据缺失或与本轮实际识别记录不一致，不能导出。")
    for item in items:
        if (encode(item.run.acquisition.get("text_comparisons")) != encode(expected)
                or item.run.acquisition.get("cycle_result") != payload.overall):
            raise ValueError("相机记录中的文字比较副本或整轮判定不一致，不能导出。")
    script_enabled = signatures[0]["result_script"].get("enabled", False)
    if (not isinstance(decision, dict) or decision.get("script_enabled") is not script_enabled):
        raise ValueError("整轮判定中的结果脚本状态与保存配置不一致，不能导出。")
    script_result = acquisition.get("result_script", {})
    if script_result and script_result.get("result") != payload.overall:
        raise ValueError("结果脚本证据与整轮判定不一致，不能导出。")
    return _comparison_result(measured, expected, _entries(payload))


def apply_text_comparisons(payload, program, aggregate):
    """Attach evidence and tighten the decision without adding synthetic records."""
    from camera_group import GroupRun, SequenceRun
    evidence = evaluate_text_comparisons(payload, program)
    acquisition = payload.acquisition if isinstance(payload, (GroupRun, SequenceRun)) else aggregate.acquisition
    acquisition["text_comparisons"] = copy.deepcopy(evidence)
    aggregate.acquisition["text_comparisons"] = copy.deepcopy(evidence)
    entries = _entries(payload)
    for entry in entries:
        entry[2].acquisition["text_comparisons"] = copy.deepcopy(evidence)
    if evidence:
        aggregate.overall = _comparison_result(aggregate.overall, evidence, entries)
        for row in evidence:
            if not row["passed"]:
                reason = f"文字比较 {row['name']!r}：{row['result']}：{row['reason']}"
                if reason not in aggregate.limitations:
                    aggregate.limitations.append(reason)
    return evidence
