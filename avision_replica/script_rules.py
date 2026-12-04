"""Bounded Lua rules without production I/O.

barcode_filter(string) -> string is the supplied native contract. An empty
string rejects the barcode. Result hooks are an explicit replica extension:
result_filter(table) -> {result="OK"|"NG"|"PREVIEW", message=optional string}.
They may only preserve or worsen an existing decision.

Every call uses a spawned process and a fresh Lua 5.4 runtime. Executable entry
points must call multiprocessing.freeze_support() before launching the GUI,
including PyInstaller builds. No persistent worker or shared Lua state is used.
This is resource isolation for local rules, not an OS security boundary.
"""

from __future__ import annotations

import copy
import json
import multiprocessing
from pathlib import Path
import re
import time


_MAX_SOURCE = 64 * 1024
_MAX_TEXT = 64 * 1024
_MAX_PAYLOAD = 256 * 1024
_STATES = {"OK": 0, "PREVIEW": 1, "NG": 2}


def script_rule_config_schema() -> dict:
    """Serializable editor schema; budgets cannot be disabled."""
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            "source": {"type": "string", "maxLength": _MAX_SOURCE},
            "hook": {"type": "string", "default": "result_filter", "pattern": "^[A-Za-z_][A-Za-z0-9_]*$"},
            "timeout_ms": {"type": "integer", "minimum": 50, "maximum": 10000, "default": 3000},
            "instruction_limit": {"type": "integer", "minimum": 1000, "maximum": 100000000,
                                  "default": 200000},
            "memory_limit_mb": {"type": "integer", "minimum": 1, "maximum": 32, "default": 8},
        },
    }


def _error(code: str, message: str) -> dict:
    return {"result": "PREVIEW", "text": "", "message": message[:512], "error_code": code,
            "measurements": {}, "checks": [], "detections": []}


def _valid_utf8(value, maximum):
    if not isinstance(value, str):
        return False
    try:
        return len(value.encode("utf-8")) <= maximum
    except UnicodeError:
        return False


def _deny_attribute(obj, name, setting):
    raise AttributeError("Python attribute access is disabled")


def _lua_worker(connection, source, hook, argument_json, kind, instruction_limit,
                timeout_ms, memory_limit_mb):
    """Only plain JSON data crosses the process boundary."""
    try:
        from lupa.lua54 import LuaRuntime, lua_type

        runtime = LuaRuntime(
            register_eval=False, register_builtins=False, attribute_filter=_deny_attribute,
            max_memory=memory_limit_mb * 1024 * 1024, unpack_returned_tuples=True,
        )
        deadline = time.monotonic() + timeout_ms / 1000
        instructions = 0

        def tick():
            nonlocal instructions
            instructions += 1000
            if instructions > instruction_limit:
                raise RuntimeError("Lua instruction budget exceeded")
            if time.monotonic() >= deadline:
                raise RuntimeError("Lua time budget exceeded")

        # The untrusted chunk can see only this environment. In particular it
        # cannot clear debug hooks, catch budget errors, or reach Python objects.
        prepare = runtime.eval("""
            function(tick)
                local env = {}
                for _, k in ipairs({"assert","error","ipairs","next","pairs",
                                    "select","tonumber","tostring","type"}) do
                    env[k] = _G[k]
                end
                for _, lib in ipairs({"math","string","table","utf8"}) do
                    env[lib] = {}
                    for k,v in pairs(_G[lib]) do
                        if k ~= "dump" then env[lib][k] = v end
                    end
                end
                env._G = env
                debug.sethook(function() tick() end, "", 1000)
                return env
            end
        """)
        environment = prepare(tick)
        execute = runtime.eval("""
            function(source, env, name, argument)
                local chunk, err = load(source, "local-rule", "t", env)
                if not chunk then error(err) end
                chunk()
                if type(env[name]) ~= "function" then error("Missing rule function: "..name) end
                return env[name](argument)
            end
        """)
        argument = json.loads(argument_json)
        if isinstance(argument, (dict, list)):
            argument = runtime.table_from(argument, recursive=True)
        returned = execute(source, environment, hook, argument)
        if kind == "barcode":
            if not isinstance(returned, str):
                raise ValueError("barcode_filter must return exactly one string")
            if len(returned.encode("utf-8")) > _MAX_TEXT:
                raise ValueError("Rule output is too long")
            response = {"value": returned}
        else:
            if lua_type(returned) != "table":
                raise ValueError("Result hook must return one result/message table")
            response = {}
            for key, value in returned.items():
                if key not in ("result", "message") or not isinstance(value, str):
                    raise ValueError("Unknown result-hook shape")
                if len(value.encode("utf-8")) > _MAX_TEXT:
                    raise ValueError("Rule output is too long")
                response[key] = value
            if response.get("result") not in _STATES:
                raise ValueError("Result hook must explicitly return OK, NG or PREVIEW")
            response = {"value": response}
        connection.send_bytes(json.dumps(response, ensure_ascii=True).encode("ascii"))
    except ImportError as exc:
        connection.send_bytes(json.dumps(_error("backend_unavailable", f"Lupa unavailable: {exc}")).encode())
    except BaseException as exc:
        connection.send_bytes(json.dumps(_error("script_error", f"Lua rule failed: {exc}")).encode())
    finally:
        connection.close()


def _execute(source, hook, argument, kind, *, timeout_ms=3000, instruction_limit=200000,
             memory_limit_mb=8, cancel_event=None):
    if cancel_event is not None and cancel_event.is_set():
        return _error("cancelled", "Lua rule cancelled")
    for name, value, low, high in (
        ("timeout_ms", timeout_ms, 50, 10000),
        ("instruction_limit", instruction_limit, 1000, 100000000),
        ("memory_limit_mb", memory_limit_mb, 1, 32),
    ):
        if type(value) is not int or not low <= value <= high:
            return _error("invalid_configuration", f"Invalid {name}")
    if not _valid_utf8(source, _MAX_SOURCE) or not source.strip():
        return _error("invalid_configuration", "Lua source must be nonempty UTF-8 text, at most 64 KiB")
    if not isinstance(hook, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", hook):
        return _error("invalid_configuration", "Invalid hook name")
    try:
        argument_json = json.dumps(argument, ensure_ascii=True, allow_nan=False)
        if len(argument_json) > _MAX_PAYLOAD:
            return _error("invalid_input", "Rule input exceeds 256 KiB")
    except (TypeError, ValueError, RecursionError):
        return _error("invalid_input", "Rules accept only finite JSON-compatible input")

    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(
        target=_lua_worker,
        args=(writer, source, hook, argument_json, kind, instruction_limit, timeout_ms, memory_limit_mb),
        name="avision-local-rule", daemon=True,
    )
    started = False
    deadline = time.monotonic() + timeout_ms / 1000
    try:
        process.start()
        started = True
        writer.close()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return _error("cancelled", "Lua rule cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return _error("timeout", "Lua rule exceeded its wall-clock budget")
            if reader.poll(min(remaining, 0.02)):
                response = json.loads(reader.recv_bytes(_MAX_PAYLOAD))
                if cancel_event is not None and cancel_event.is_set():
                    return _error("cancelled", "Lua rule cancelled")
                if time.monotonic() >= deadline:
                    return _error("timeout", "Lua rule exceeded its wall-clock budget")
                return response
            if not process.is_alive():
                return _error("worker_failed", "Lua worker exited without a valid result")
    except (OSError, EOFError, ValueError, RuntimeError) as exc:
        return _error("worker_failed", f"Lua worker could not execute: {exc}")
    finally:
        writer.close()
        reader.close()
        if started:
            process.join(timeout=0.05)
            if process.is_alive():
                process.terminate()
                process.join(timeout=0.5)
            if process.is_alive():
                process.kill()
                process.join(timeout=0.5)
            if not process.is_alive():
                process.close()


def filter_barcode(text: str, source: str | None = None, runtime_root: Path | None = None,
                   *, timeout_ms=3000, instruction_limit=200000, memory_limit_mb=8,
                   cancel_event=None) -> dict:
    """Replace the entire input with barcode_filter's return value.

    source=None loads runtime_root/barcodeFmtSet.lua. Missing requested files,
    invalid scripts, and unavailable Lupa produce PREVIEW, never a passthrough.
    Empty output is NG. Lua string operations count UTF-8 bytes (ASCII matches
    the native local-8-bit contract exactly).
    """
    if not _valid_utf8(text, _MAX_TEXT):
        return _error("invalid_input", "Barcode must be a string of at most 64 KiB")
    if cancel_event is not None and cancel_event.is_set():
        return _error("cancelled", "Lua rule cancelled")
    if source is None:
        if runtime_root is None:
            return _error("script_missing", "Specify source or runtime_root/barcodeFmtSet.lua")
        try:
            path = Path(runtime_root) / "barcodeFmtSet.lua"
            if path.stat().st_size > _MAX_SOURCE:
                return _error("invalid_configuration", "Lua source exceeds 64 KiB")
            source = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            return _error("script_missing", f"Cannot read barcodeFmtSet.lua: {exc}")
    response = _execute(source, "barcode_filter", text, "barcode", timeout_ms=timeout_ms,
                        instruction_limit=instruction_limit, memory_limit_mb=memory_limit_mb,
                        cancel_event=cancel_event)
    if "error_code" in response:
        return response
    value = response["value"]
    passed = bool(value)
    return {
        "result": "OK" if passed else "NG", "text": value,
        "message": "Barcode filter accepted" if passed else "Barcode filter returned an empty string",
        "measurements": {"length": len(value)},
        "checks": [{"name": "barcode_filter", "passed": passed, "value": value}],
        "detections": [],
    }


# Explicit alias used by image recognition; both APIs return the evidence dict.
filter_barcode_evidence = filter_barcode


def apply_result_hook(result: dict, source: str, hook: str = "result_filter", *,
                      timeout_ms=3000, instruction_limit=200000, memory_limit_mb=8,
                      cancel_event=None) -> dict:
    """Apply an explicit JSON-table hook while preserving measured evidence.

    Only result/message are accepted from Lua; detections/checks/measurements
    cannot be rewritten. The severity order is OK < PREVIEW < NG.
    """
    if (not isinstance(result, dict) or not isinstance(result.get("result"), str)
            or result["result"] not in _STATES):
        return _error("invalid_input", "Hook input requires result OK, NG or PREVIEW")
    output = {key: copy.deepcopy(value) for key, value in result.items() if key != "output"}
    if "output" in result:
        output["output"] = result["output"]
    argument = {key: result[key] for key in (
        "result", "message", "measurements", "checks", "detections", "text",
        "overall", "operator", "barcode", "records", "recipe_name", "recipe",
    ) if key in result}
    response = _execute(source, hook, argument, "result", timeout_ms=timeout_ms,
                        instruction_limit=instruction_limit, memory_limit_mb=memory_limit_mb,
                        cancel_event=cancel_event)
    original_state = result["result"]
    if "error_code" in response:
        output["result"] = max((original_state, "PREVIEW"), key=_STATES.__getitem__)
        output["message"] = response["message"]
        output["error_code"] = response["error_code"]
        output["script_rule"] = {"result": "PREVIEW", "applied": False}
        return output
    proposal = response["value"]
    output["result"] = max((original_state, proposal["result"]), key=_STATES.__getitem__)
    output["message"] = proposal.get("message", result.get("message", "Lua result hook evaluated"))
    output["script_rule"] = {"result": proposal["result"], "applied": True,
                             "promotion_blocked": _STATES[proposal["result"]] < _STATES[original_state]}
    return output
