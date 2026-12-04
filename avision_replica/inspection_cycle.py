"""Complete a detection cycle before publishing its final decision."""

from __future__ import annotations

import copy
from datetime import datetime, timezone

from camera_group import GroupRun, SequenceRun
from engine import DetectionRun, InspectionCancelled
from inspection_archive import archive_detection_cycle
from production_io import CommunicationCancelled, ProductionIO
from text_comparison import apply_text_comparisons
from workflow_config import apply_run_hook


def finish_detection_payload(payload, program, operator, communication_config,
                             cancel_event=None, *, root=None):
    def checkpoint():
        if cancel_event is not None and cancel_event.is_set():
            raise InspectionCancelled()

    checkpoint()
    groups = list(payload.steps.values()) if isinstance(payload, SequenceRun) else (
        [payload] if isinstance(payload, GroupRun) else [])
    runs = [item.run for group in groups for item in group.channels.values()] if groups else [payload[2]]
    if not runs:
        raise ValueError("Detection cycle has no results")
    for run in runs:
        if run.overall == "CANCELLED":
            raise InspectionCancelled()
        run.operator = copy.deepcopy(operator)
    if groups:
        aggregate = DetectionRun(
            runs[0].image, [record for run in runs for record in run.records],
            payload.overall, [reason for run in runs for reason in run.limitations],
            run_id=payload.cycle_id, operator=copy.deepcopy(operator))
    else:
        aggregate = runs[0]
    visual_result = aggregate.overall
    comparisons = apply_text_comparisons(payload, program, aggregate)
    comparison_result = aggregate.overall
    if aggregate.overall != "ERROR":
        apply_run_hook(aggregate, program, cancel_event)
    if comparisons:
        # Preserve the pre-hook decision even if a replacement hook bypasses
        # script_rules' own monotonic result policy.
        severity = {"OK": 0, "PREVIEW": 1, "NG": 2, "ERROR": 3}
        proposed = aggregate.overall
        aggregate.overall = max(
            (comparison_result, proposed if proposed in severity else "ERROR"),
            key=severity.__getitem__)
        if aggregate.overall != proposed and isinstance(aggregate.recipe.get("result_script"), dict):
            aggregate.recipe["result_script"].update(result=aggregate.overall, promotion_blocked=True)
    checkpoint()
    if groups:
        payload.overall = aggregate.overall
        payload.acquisition["decision"] = {
            "visual_result": visual_result, "final_result": aggregate.overall,
            "comparison_result": comparison_result,
            "text_comparisons_enabled": bool(comparisons),
            "script_enabled": bool(program.extensions.get("workflow", {}).get(
                "result_script", {}).get("enabled"))}
        payload.acquisition["result_script"] = copy.deepcopy(aggregate.recipe.get("result_script", {}))
        payload.acquisition["limitations"] = list(aggregate.limitations)
    completed_at = datetime.now(timezone.utc)
    evidence = {
        "runId": aggregate.run_id, "barcode": operator.get("barcode", ""),
        "project": program.name, "result": aggregate.overall,
        "time": completed_at.isoformat(),
    }
    try:
        report = ProductionIO(communication_config, root=root).publish(evidence, cancel_event)
    except CommunicationCancelled as exc:
        raise InspectionCancelled() from exc
    except (OSError, ValueError) as exc:
        report = {"runId": aggregate.run_id, "communicationStatus": "error", "message": str(exc)}
    checkpoint()
    acquisition = payload.acquisition if groups else aggregate.acquisition
    acquisition["communication"] = copy.deepcopy(report)
    for run in runs:
        run.acquisition["cycle_result"] = aggregate.overall
        run.acquisition["communication"] = copy.deepcopy(report)
        if groups and aggregate.recipe.get("result_script"):
            run.recipe["cycle_result_script"] = copy.deepcopy(aggregate.recipe["result_script"])
    try:
        archive_path = archive_detection_cycle(
            payload, program, operator, report, root=root, completed_at=completed_at)
        archive = {"status": "saved", "log_path": str(archive_path)}
    except Exception as exc:
        archive = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
    acquisition["local_archive"] = copy.deepcopy(archive)
    for run in runs:
        run.acquisition["local_archive"] = copy.deepcopy(archive)
    return payload
