"""Explicit per-step offline images, keeping source identity in exported evidence."""

import copy
from pathlib import Path
import uuid

from camera_group import (
    ChannelRun, GroupRun, SequenceRun, _input_evidence, _overall, _retain_preview_reasons,
    program_for_step_channel, sequence_steps,
)
from engine import InspectionCancelled, read_image, run_program


def run_image_sequence(program, sources, cancel_event=None, progress=None):
    routes = sequence_steps(program)
    expected = {(step, channel) for step, channels in routes.items() for channel in channels}
    if set(sources) != expected:
        raise ValueError("每个检测步骤和相机都需要单独指定图片")
    cycle_id = uuid.uuid4().hex
    groups = {}
    finished = 0

    def checkpoint():
        if cancel_event is not None and cancel_event.is_set():
            raise InspectionCancelled()

    for step, channels in routes.items():
        group_id, capture_id = uuid.uuid4().hex, uuid.uuid4().hex
        results = {}
        for channel in channels:
            checkpoint()
            value = sources[(step, channel)]
            path = Path(value["image"])
            image = read_image(path)
            if image is None:
                raise ValueError(f"图片无法读取：{path}")
            inputs = {}
            if value.get("depth"):
                import cv2
                inputs["depth"] = read_image(Path(value["depth"]), cv2.IMREAD_UNCHANGED)
                if (inputs["depth"] is None or str(inputs["depth"].dtype) != "uint16"
                        or inputs["depth"].shape != image.shape[:2]):
                    raise ValueError("深度图片必须为同尺寸的16位单通道图片")
            routed = program_for_step_channel(copy.deepcopy(program), step, channel)
            run = run_program(routed, image, source_path=path, inputs=inputs,
                              cancel_event=cancel_event, apply_hooks=False)
            checkpoint()
            if run.overall == "CANCELLED":
                raise InspectionCancelled()
            _retain_preview_reasons(run)
            run.acquisition = {"mode": "offline", "channel": channel, "inspection": step,
                               "cycle_id": group_id, "sequence_id": cycle_id, "capture_id": capture_id,
                               "source_path": str(path.resolve()),
                               "synchronized": False}
            if value.get("depth"):
                run.acquisition["depth_path"] = str(Path(value["depth"]).resolve())
                run.acquisition["auxiliary_inputs"] = _input_evidence(inputs)
            results[channel] = ChannelRun(routed, image, run, inputs)
            finished += 1
            if progress is not None:
                progress(finished, len(expected))
        groups[step] = GroupRun(results, _overall(results), group_id, {
            "mode": "offline", "synchronized": False, "cycle_id": group_id,
            "inspection": step, "sequence_id": cycle_id, "capture_id": capture_id,
            "channel_order": list(results)})
    return SequenceRun(groups, _overall({
        (step, channel): item for step, group in groups.items() for channel, item in group.channels.items()
    }), cycle_id, {"mode": "offline", "synchronized": False, "sequence_id": cycle_id,
                  "step_order": list(groups), "routes": [
                      {"inspection": step, "channels": list(group.channels)}
                      for step, group in groups.items()]})
