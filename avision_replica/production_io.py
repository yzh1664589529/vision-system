"""Opt-in production transports, strict receipts, and a durable per-run outbox.

JSON transports are replica protocols, not vendor PLC compatibility. Native MES
text/UDP and RTU coil receipts are deliberately not run-correlated acknowledgments.
All public I/O methods are blocking worker functions; no thread starts on import.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import errno
import hashlib
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import select
import socket
import ssl
import stat
import threading
import time
from urllib.parse import urlsplit
import uuid


CONFIG_LIMIT = 131072
ENTRY_LIMIT = 262144
PROTOCOLS = ("tcp", "udp", "serial", "http", "modbus_tcp", "modbus_rtu",
             "native_file", "native_udp")
TERMINAL = {"acknowledged", "written_local", "sent_unconfirmed", "device_confirmed",
            "uncertain", "failed"}
NATIVE = {"native_file", "native_udp", "modbus_rtu"}
TRIGGER_PROTOCOLS = ("tcp", "udp", "serial", "modbus_tcp", "modbus_rtu")


class CommunicationError(ValueError):
    pass


class CommunicationCancelled(CommunicationError):
    pass


def _fail(message):
    raise CommunicationError(message)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail("JSON 包含重复字段。")
        result[key] = value
    return result


def parse_json(data):
    """Strict UTF-8 JSON; reject duplicate keys and non-finite numbers."""
    try:
        return json.loads(data, object_pairs_hook=_unique,
                          parse_constant=lambda _: _fail("JSON 数值无效。"))
    except (UnicodeError, ValueError, TypeError, RecursionError) as exc:
        raise CommunicationError("JSON 格式无效。") from exc


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        _fail(f"{label}须为 {low} 至 {high} 的整数。")
    return value


def _number(value, low, high, label):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or not low <= value <= high):
        _fail(f"{label}须在 {low} 至 {high} 之间。")
    return value


def _text(value, limit, label, *, empty=False):
    if (not isinstance(value, str) or len(value.encode("utf-8")) > limit
            or (not empty and not value.strip())
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        _fail(f"{label}为空、过长或含控制字符。")
    return value


def _boolean(value, label):
    if type(value) is not bool:
        _fail(f"{label}须为布尔值。")
    return value


def _ip(value):
    if not isinstance(value, str):
        _fail("地址须为 IPv4 或 IPv6 文本。")
    try:
        ipaddress.ip_address(value)
    except (ValueError, TypeError):
        _fail("目标须为明确的 IPv4 或 IPv6 地址。")
    return value


def default_config():
    return dict(schema=1, enabled=False, routes=[], max_attempts=3,
                retry_delay_s=5, outbox_limit=10000, trigger=trigger_defaults())


def trigger_defaults(protocol="tcp"):
    if protocol not in TRIGGER_PROTOCOLS:
        _fail("不支持的触发协议。")
    item = dict(name="", enabled=False, protocol=protocol, timeout_s=1,
                max_bytes=4096, response_timeout_s=60)
    if protocol in ("tcp", "udp", "modbus_tcp"):
        item.update(host="", port=0)
    if protocol in ("serial", "modbus_rtu"):
        item.update(serial_port="", baudrate=9600, bytesize=8, parity="N", stopbits=1)
    if protocol.startswith("modbus_"):
        item.update(device_id=None, function="discrete_inputs", address=None,
                    poll_interval_s=0.1)
    return item


def _validate_serial(item, active):
    port = _text(item["serial_port"], 256, "串口名称", empty=not active)
    if "://" in port:
        parsed = urlsplit(port)
        try:
            valid = (parsed.scheme == "socket" and parsed.hostname
                     and parsed.port and not parsed.username and not parsed.password
                     and not parsed.path and not parsed.query and not parsed.fragment)
        except ValueError:
            valid = False
        if not valid:
            _fail("串口桥仅接受 socket://IP:端口。")
        _ip(parsed.hostname)
    _integer(item["baudrate"], 300, 4000000, "波特率")
    _integer(item["bytesize"], 7, 8, "数据位")
    if item["parity"] not in ("N", "E", "O"):
        _fail("串口校验须为 N、E 或 O。")
    if type(item["stopbits"]) is not int or item["stopbits"] not in (1, 2):
        _fail("串口停止位须为 1 或 2。")
    if item["protocol"] == "modbus_rtu" and item["bytesize"] != 8:
        _fail("Modbus RTU 需要 8 个数据位。")


def validate_trigger(data):
    if not isinstance(data, dict):
        _fail("触发配置须为对象。")
    defaults = trigger_defaults(data.get("protocol", "tcp"))
    if set(data) - set(defaults):
        _fail("触发配置包含未知字段。")
    item = dict(defaults, **data)
    active = _boolean(item["enabled"], "外部触发开关")
    name = _text(item["name"], 96, "触发源名称", empty=not active)
    if name != name.strip():
        _fail("触发源名称含首尾空格。")
    _number(item["timeout_s"], 0.05, 30, "触发报文超时")
    _number(item["response_timeout_s"], 0.1, 3600, "检测结果等待时限")
    _integer(item["max_bytes"], 128, 65507, "触发报文上限")
    if "host" in item:
        if active or item["host"]:
            _ip(item["host"])
        elif not isinstance(item["host"], str):
            _fail("触发地址格式无效。")
        _integer(item["port"], 1 if active and item["protocol"] == "modbus_tcp" else 0,
                 65535, "触发端口")
    if "serial_port" in item:
        _validate_serial(item, active)
    if item["protocol"].startswith("modbus_"):
        for key, low, high in (("device_id", 1, 247), ("address", 0, 65535)):
            if active or item[key] is not None:
                _integer(item[key], low, high, key)
        if item["function"] not in ("discrete_inputs", "holding_registers"):
            _fail("触发读取仅支持功能码 02 或 03。")
        _number(item["poll_interval_s"], 0.02, 60, "触发轮询间隔")
    return item


def route_defaults(protocol="tcp"):
    if protocol not in PROTOCOLS:
        _fail("不支持的通信协议。")
    common = dict(name="", enabled=False, protocol=protocol, timeout_s=3,
                  max_bytes=4096, receiver_idempotent=False)
    if protocol in ("tcp", "udp", "native_udp", "modbus_tcp"):
        common.update(host="", port=0)
    if protocol in ("tcp", "udp", "serial"):
        common["line_ending"] = "LF"
    if protocol in ("serial", "modbus_rtu"):
        common.update(serial_port="", baudrate=9600, bytesize=8, parity="N", stopbits=1)
    if protocol == "http":
        common.update(url="", token_env="")
    if protocol == "modbus_tcp":
        common.update(device_id=None, data_address=None, ack_address=None)
    if protocol == "modbus_rtu":
        common.update(device_id=None, ok_coil=None, ng_coil=None, pulse_ms=0)
    return common


def validate_config(data):
    """Return a detached, canonical configuration without inferring destinations."""
    if not isinstance(data, dict) or set(data) - set(default_config()):
        _fail("通信配置字段无效。")
    result = dict(default_config(), **data)
    if type(result["schema"]) is not int or result["schema"] != 1:
        _fail("不支持的通信配置版本。")
    _boolean(result["enabled"], "通信开关")
    _integer(result["max_attempts"], 1, 10, "最多尝试次数")
    _number(result["retry_delay_s"], 0, 3600, "重试间隔")
    _integer(result["outbox_limit"], 1, 100000, "待发箱记录上限")
    result["trigger"] = validate_trigger(result["trigger"])
    if not isinstance(result["routes"], list) or len(result["routes"]) > 16:
        _fail("通信目标须为最多 16 项的列表。")
    names, routes = set(), []
    for raw in result["routes"]:
        if not isinstance(raw, dict):
            _fail("通信目标格式无效。")
        defaults = route_defaults(raw.get("protocol"))
        if set(raw) - set(defaults):
            _fail("通信目标包含未知字段或明文凭据。")
        item = dict(defaults, **raw)
        name = _text(item["name"], 96, "目标名称")
        if name != name.strip() or name.casefold() in names:
            _fail("目标名称重复或含首尾空格。")
        names.add(name.casefold())
        active = _boolean(item["enabled"], "目标开关")
        _boolean(item["receiver_idempotent"], "接收端去重确认")
        _number(item["timeout_s"], 0.05, 30, "通信超时")
        _integer(item["max_bytes"], 128, 65507, "最大报文长度")
        protocol = item["protocol"]
        if protocol in NATIVE and item["receiver_idempotent"]:
            _fail("原生协议不携带运行号，不能启用自动重试。")
        if "host" in item:
            if active or item["host"]:
                _ip(item["host"])
            elif not isinstance(item["host"], str):
                _fail("目标地址格式无效。")
            _integer(item["port"], 1 if active else 0, 65535, "端口")
        if "line_ending" in item and item["line_ending"] not in ("LF", "CRLF"):
            _fail("行结束符须为 LF 或 CRLF。")
        if "serial_port" in item:
            _validate_serial(item, active)
        if protocol == "http":
            url = _text(item["url"], 2048, "MES 地址", empty=not active)
            env = _text(item["token_env"], 128, "令牌环境变量", empty=True)
            if env and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env):
                _fail("令牌只能填写环境变量名称。")
            if url:
                parsed = urlsplit(url)
                try:
                    valid = (parsed.scheme in ("http", "https") and parsed.hostname
                             and not parsed.username and not parsed.password
                             and not parsed.fragment and not parsed.query
                             and (parsed.port is None or 0 < parsed.port < 65536))
                except ValueError:
                    valid = False
                if not valid:
                    _fail("MES 地址须为无凭据、查询参数和片段的 HTTP/HTTPS 地址。")
                _ip(parsed.hostname)
                if env and parsed.scheme != "https" and not ipaddress.ip_address(
                        parsed.hostname).is_loopback:
                    _fail("携带令牌的远端 MES 必须使用 HTTPS。")
        for field in ("device_id", "data_address", "ack_address", "ok_coil", "ng_coil"):
            if field in item and (active or item[field] is not None):
                _integer(item[field], 1 if field == "device_id" else 0,
                         247 if field == "device_id" else 65535, field)
        if protocol == "modbus_tcp" and item["data_address"] is not None:
            data_address, ack_address = item["data_address"], item["ack_address"]
            if data_address + 123 > 65536 or (
                    ack_address is not None and (ack_address + 19 > 65536 or
                    max(data_address, ack_address) < min(data_address + 123, ack_address + 19))):
                _fail("Modbus 数据区与回执区越界或重叠。")
        if protocol == "modbus_rtu":
            _integer(item["pulse_ms"], 0, 5000, "脉冲时长")
            if active and item["ok_coil"] == item["ng_coil"]:
                _fail("合格与不合格线圈地址必须不同。")
            if item["pulse_ms"] / 1000 + 0.05 >= item["timeout_s"]:
                _fail("通信超时须大于脉冲时长。")
        routes.append(item)
    result["routes"] = routes
    if len(_json(result)) > CONFIG_LIMIT:
        _fail("通信配置过大。")
    return result


def _regular_read(path, limit):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1
            or getattr(info, "st_file_attributes", 0) & 0x400 or info.st_size > limit):
        _fail("配置或待发文件类型、大小无效。")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        _fail("配置或待发文件过大。")
    return data


def _directory(path):
    path.mkdir(parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or path.is_symlink() or (
            getattr(info, "st_file_attributes", 0) & 0x400):
        _fail("通信目录不允许链接或重解析点。")


def _atomic_write(path, payload, before_commit=None):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if before_commit:
            before_commit()
        os.replace(temporary, path)
        if os.name != "nt":
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


class CommunicationsStore:
    def __init__(self, path=None):
        if path is None:
            from engine import application_root
            path = application_root() / "communications-settings.json"
        self.path = Path(path)
        self._loaded, self._original = False, None

    def load(self):
        self._loaded = False
        original = _regular_read(self.path, CONFIG_LIMIT)
        data = default_config() if original is None else validate_config(parse_json(original))
        self._original, self._loaded = original, True
        return data

    def check_unchanged(self):
        if not self._loaded or _regular_read(self.path, CONFIG_LIMIT) != self._original:
            _fail("通信配置已在外部修改，请重新打开配置窗口。")

    def save(self, data, *, before_commit=None):
        data = validate_config(data)
        self.check_unchanged()
        payload = _json(data)
        def guard():
            self.check_unchanged()
            if before_commit:
                before_commit()
        _atomic_write(self.path, payload, guard)
        self._original = payload
        return data


def _record(payload, *, allow_empty_barcode=False):
    if not isinstance(payload, dict):
        _fail("检测记录须为对象。")
    fields = {"runId", "barcode", "project", "result", "time"}
    if not fields <= set(payload) or set(payload) - fields - {"barcodes"}:
        _fail("检测记录字段不完整或含未知字段。")
    record = {key: payload[key] for key in fields}
    for key, limit in (("runId", 128), ("barcode", 4096), ("project", 512), ("time", 64)):
        _text(record[key], limit, key, empty=allow_empty_barcode and key == "barcode")
    if not re.fullmatch(r"[A-Za-z0-9_.:-]+", record["runId"]):
        _fail("运行号仅允许字母、数字、下划线、点、冒号和短横线。")
    if record["result"] not in ("OK", "NG"):
        _fail("只有最终 OK/NG 记录允许发送。")
    try:
        timestamp = datetime.fromisoformat(record["time"].replace("Z", "+00:00"))
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError()
    except (ValueError, TypeError):
        _fail("检测时间须为带时区的 ISO 8601 时间。")
    if "barcodes" in payload:
        values = payload["barcodes"]
        if not isinstance(values, list) or not 1 <= len(values) <= 32:
            _fail("多个条码须为 1 至 32 项的列表。")
        record["barcodes"] = [_text(v, 4096, "条码") for v in values]
        if record["barcode"] != values[0]:
            _fail("主条码须与多个条码列表的首项一致。")
    record.update(schema=1, type="result")
    if len(_json(record)) > 60000:
        _fail("检测记录过大。")
    return record


def format_native_mes(payload):
    record = _record(payload)
    values = record.get("barcodes", [record["barcode"]])
    if any("&" in value or ":" in value for value in values):
        _fail("原生 MES 条码不能包含冒号或 & 分隔符。")
    return (record["result"] + ":" + "&".join(values)).encode("utf-8")


def _payload(record):
    return {k: v for k, v in record.items() if k not in ("schema", "type")}


def _check(cancel, deadline=None):
    if cancel is not None and cancel.is_set():
        raise CommunicationCancelled("通信已取消，未确认结果保留在待发箱。")
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("通信等待超时。")


def _wait(sock, *, write, cancel, deadline):
    while True:
        _check(cancel, deadline)
        ready = select.select([] if write else [sock], [sock] if write else [], [],
                              min(0.05, max(0, deadline - time.monotonic())))
        if ready[1 if write else 0]:
            return


@contextmanager
def _network(host, port, udp, cancel, deadline):
    family = socket.AF_INET6 if ipaddress.ip_address(host).version == 6 else socket.AF_INET
    with socket.socket(family, socket.SOCK_DGRAM if udp else socket.SOCK_STREAM) as sock:
        sock.setblocking(False)
        result = sock.connect_ex((host, port))
        if result not in (0, errno.EINPROGRESS, errno.EWOULDBLOCK, errno.EALREADY,
                          10035, 10036):
            raise OSError("无法连接通信目标。")
        if result:
            _wait(sock, write=True, cancel=cancel, deadline=deadline)
            if sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
                raise OSError("无法连接通信目标。")
        yield sock


def _send(sock, data, cancel, deadline):
    remaining = memoryview(data)
    while remaining:
        _wait(sock, write=True, cancel=cancel, deadline=deadline)
        sent = sock.send(remaining)
        if sent <= 0:
            raise ConnectionError("连接在发送时关闭。")
        remaining = remaining[sent:]


def _ack(data, record):
    value = parse_json(data)
    expected = dict(schema=1, type="ack", runId=record["runId"], success=True)
    if (not isinstance(value, dict) or value != expected
            or type(value.get("schema")) is not int or value.get("success") is not True):
        _fail("回执无效：须确认本次运行号并明确成功。")
    return value


def _line_ack(data, ending, record):
    if not data.endswith(ending) or b"\n" in data[:-len(ending)]:
        _fail("回执缺少完整结束符或含多条报文。")
    return _ack(data[:-len(ending)], record)


def _line_exchange(route, record, cancel, deadline):
    ending = b"\r\n" if route["line_ending"] == "CRLF" else b"\n"
    data = _json(record) + ending
    if len(data) > route["max_bytes"]:
        _fail("发送报文超过目标大小限制。")
    if route["protocol"] == "serial":
        return _serial_exchange(route, data, ending, record, cancel, deadline)
    udp = route["protocol"] == "udp"
    with _network(route["host"], route["port"], udp, cancel, deadline) as sock:
        if udp:
            _wait(sock, write=True, cancel=cancel, deadline=deadline)
            if sock.send(data) != len(data):
                _fail("UDP 数据报未完整发送。")
        else:
            _send(sock, data, cancel, deadline)
        response = bytearray()
        while True:
            _wait(sock, write=False, cancel=cancel, deadline=deadline)
            chunk = sock.recv(route["max_bytes"] + 1 - len(response))
            if not chunk:
                _fail("连接关闭前未取得完整回执。")
            response.extend(chunk)
            if len(response) > route["max_bytes"]:
                _fail("回执超过目标大小限制。")
            if udp or b"\n" in response:
                return _line_ack(bytes(response), ending, record)


def _serial_exchange(route, data, ending, record, cancel, deadline):
    try:
        import serial
    except ImportError as exc:
        raise CommunicationError("串口依赖 pyserial 未安装。") from exc
    with serial.serial_for_url(
            route["serial_port"], baudrate=route["baudrate"], bytesize=route["bytesize"],
            parity=route["parity"], stopbits=route["stopbits"], timeout=0.02,
            write_timeout=max(0.01, deadline - time.monotonic())) as connection:
        with _watch_deadline(connection.close, cancel, deadline):
            _check(cancel, deadline)
            if connection.write(data) != len(data):
                _fail("串口报文未完整发送。")
            response = bytearray()
            while True:
                _check(cancel, deadline)
                chunk = connection.read(min(max(1, connection.in_waiting),
                                            route["max_bytes"] + 1 - len(response)))
                response.extend(chunk)
                if len(response) > route["max_bytes"]:
                    _fail("串口回执过大。")
                if b"\n" in response:
                    return _line_ack(bytes(response), ending, record)


@contextmanager
def _watch_deadline(close, cancel, deadline):
    """Interrupt blocking library reads, including slow HTTP headers/bodies."""
    done = threading.Event()
    def watch():
        while not done.wait(0.02):
            if time.monotonic() >= deadline or (cancel is not None and cancel.is_set()):
                try:
                    close()
                except (OSError, ValueError):
                    pass
                return
    thread = threading.Thread(target=watch, name="communication-timeout", daemon=False)
    thread.start()
    try:
        yield
        _check(cancel, deadline)
    finally:
        done.set()
        thread.join()


def _http_exchange(route, record, cancel, deadline):
    parsed = urlsplit(route["url"])
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    data = _json(record)
    if len(data) > route["max_bytes"]:
        _fail("MES 请求超过大小限制。")
    headers = {"Content-Type": "application/json", "Accept": "application/json",
               "Idempotency-Key": record["runId"], "Connection": "close"}
    if route["token_env"]:
        token = os.environ.get(route["token_env"], "")
        if not token or len(token) > 4096 or not re.fullmatch(r"[\x21-\x7e]+", token):
            _fail("令牌环境变量缺失或内容无效。")
        headers["Authorization"] = "Bearer " + token
    with _network(parsed.hostname, port, False, cancel, deadline) as sock:
        sock.settimeout(max(0.01, deadline - time.monotonic()))
        connection = http.client.HTTPConnection(parsed.hostname, port)
        connection.sock = sock
        transport = [sock]
        def abort():
            # HTTPConnection releases its socket reference after a close-delimited
            # response, while HTTPResponse still reads through its socket file.
            current = transport[0]
            if current is not None:
                try:
                    current.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                current.close()
        try:
            with _watch_deadline(abort, cancel, deadline):
                if parsed.scheme == "https":
                    connection.sock = ssl.create_default_context().wrap_socket(
                        sock, server_hostname=parsed.hostname, do_handshake_on_connect=False)
                    transport[0] = connection.sock
                    connection.sock.do_handshake()
                connection.request("POST", parsed.path or "/", body=data, headers=headers)
                response = connection.getresponse()
                if response.status not in (200, 201):
                    _fail(f"MES 未明确接收，HTTP 状态码 {response.status}。")
                if response.getheader("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                    _fail("MES 回执必须为 JSON。")
                if response.getheader("Content-Encoding", "identity") != "identity":
                    _fail("MES 回执不支持压缩编码。")
                length = response.getheader("Content-Length")
                if length is not None and (not length.isdecimal() or int(length) > route["max_bytes"]):
                    _fail("MES 回执长度无效。")
                body = response.read(route["max_bytes"] + 1)
                if len(body) > route["max_bytes"]:
                    _fail("MES 回执超过大小限制。")
                return _ack(body, record)
        finally:
            connection.close()


def _modbus_client(route, deadline):
    try:
        from pymodbus.client import ModbusSerialClient, ModbusTcpClient
    except ImportError as exc:
        raise CommunicationError("Modbus 依赖 pymodbus 未安装。") from exc
    timeout = max(0.01, deadline - time.monotonic())
    if route["protocol"] == "modbus_tcp":
        return ModbusTcpClient(route["host"], port=route["port"], timeout=timeout, retries=0)
    return ModbusSerialClient(route["serial_port"], baudrate=route["baudrate"],
                              bytesize=route["bytesize"], parity=route["parity"],
                              stopbits=route["stopbits"], timeout=timeout, retries=0)


def _modbus_response(response):
    if response is None or response.isError():
        _fail("Modbus 返回异常或未收到有效响应。")
    return response


def _registers(data):
    data += b"\0" if len(data) % 2 else b""
    return [int.from_bytes(data[i:i + 2], "big") for i in range(0, len(data), 2)]


def _coil(client, address, value, device_id):
    response = _modbus_response(client.write_coil(address, value, device_id=device_id))
    if response.address != address or not response.bits or response.bits[0] is not value:
        _fail("Modbus 线圈响应与写入命令不符。")


def _modbus_exchange(route, record, cancel, deadline):
    client = _modbus_client(route, deadline)
    try:
        with _watch_deadline(client.close, cancel, deadline):
            if not client.connect():
                _fail("Modbus 连接失败。")
            _check(cancel, deadline)
            device = route["device_id"]
            if route["protocol"] == "modbus_rtu":
                selected = route["ok_coil"] if record["result"] == "OK" else route["ng_coil"]
                other = route["ng_coil"] if record["result"] == "OK" else route["ok_coil"]
                _coil(client, other, False, device)
                _check(cancel, deadline)
                _coil(client, selected, True, device)
                if route["pulse_ms"]:
                    # A started pulse must be cleared even if cancellation arrives.
                    end = time.monotonic() + route["pulse_ms"] / 1000
                    while time.monotonic() < end:
                        if cancel is not None and cancel.wait(min(0.02, end - time.monotonic())):
                            break
                        if cancel is None:
                            time.sleep(min(0.02, max(0, end - time.monotonic())))
                    _coil(client, selected, False, device)
                return {"deviceConfirmed": True, "runCorrelated": False}
            data = _json(record)
            if len(data) > min(240, route["max_bytes"]):
                _fail("Modbus 邮箱 JSON 最多 240 字节，不截断记录。")
            values = [0x4156, 1, len(data)] + _registers(data)
            response = _modbus_response(client.write_registers(
                route["data_address"], values, device_id=device))
            if response.address != route["data_address"] or response.count != len(values):
                _fail("Modbus 写入响应与邮箱范围不符。")
            expected = [0x414B, 1, 1] + _registers(hashlib.sha256(data).digest())
            while True:
                _check(cancel, deadline)
                response = _modbus_response(client.read_holding_registers(
                    route["ack_address"], count=19, device_id=device))
                if response.registers == expected:
                    return dict(schema=1, type="ack", runId=record["runId"], success=True)
                if cancel is None:
                    time.sleep(min(0.02, max(0, deadline - time.monotonic())))
                else:
                    cancel.wait(0.02)
    finally:
        client.close()


def _exchange(route, record, root, cancel):
    deadline = time.monotonic() + route["timeout_s"]
    _check(cancel, deadline)
    protocol = route["protocol"]
    if protocol in ("tcp", "udp", "serial"):
        return "acknowledged", _line_exchange(route, record, cancel, deadline)
    if protocol == "http":
        return "acknowledged", _http_exchange(route, record, cancel, deadline)
    if protocol.startswith("modbus_"):
        response = _modbus_exchange(route, record, cancel, deadline)
        return ("device_confirmed" if protocol == "modbus_rtu" else "acknowledged"), response
    data = format_native_mes(_payload(record))
    if len(data) > route["max_bytes"]:
        _fail("原生 MES 数据超过大小限制。")
    if protocol == "native_file":
        directory = root / "toMesData"
        _directory(directory)
        path = directory / "inspectresult.txt"
        _regular_read(path, route["max_bytes"])
        _atomic_write(path, data, lambda: _check(cancel, deadline))
        return "written_local", {"localFile": "toMesData/inspectresult.txt", "runCorrelated": False}
    with _network(route["host"], route["port"], True, cancel, deadline) as sock:
        _wait(sock, write=True, cancel=cancel, deadline=deadline)
        if sock.send(data) != len(data):
            _fail("原生 UDP 数据未完整发送。")
    return "sent_unconfirmed", {"runCorrelated": False}


@contextmanager
def _outbox_lock(directory):
    _directory(directory)
    path = directory / ".lock"
    if path.exists():
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1 or info.st_size > 1
                or getattr(info, "st_file_attributes", 0) & 0x400):
            _fail("通信锁文件无效。")
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise CommunicationError("通信待发箱正在使用，请稍后重试。") from exc
        try:
            if os.fstat(stream.fileno()).st_size == 0:
                stream.write(b"0")
                stream.flush()
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _fingerprint(route):
    return hashlib.sha256(_json(route)).hexdigest()


def _entry_path(directory, run_id):
    return directory / (hashlib.sha256(run_id.encode("utf-8")).hexdigest() + ".json")


class ProductionIO:
    """Serialize exchanges through a process-safe, persistent per-run outbox."""

    def __init__(self, config, *, root=None):
        if root is None:
            from engine import application_root
            root = application_root()
        self.root = Path(root)
        self.config = validate_config(config)
        self.outbox = self.root / "communication-outbox"

    @classmethod
    def from_config(cls, config, *, root=None):
        return cls(config, root=root)

    def _enabled(self):
        return {r["name"]: r for r in self.config["routes"]
                if self.config["enabled"] and r["enabled"]}

    def _load_entry(self, path):
        raw = _regular_read(path, ENTRY_LIMIT)
        if raw is None:
            return None
        entry = parse_json(raw)
        if (not isinstance(entry, dict) or set(entry) != {"schema", "record", "routes"}
                or type(entry["schema"]) is not int or entry["schema"] != 1):
            _fail("待发记录结构损坏。")
        stored = entry["record"]
        if not isinstance(stored, dict) or stored != _record(_payload(stored)):
            _fail("待发记录内容损坏。")
        if path != _entry_path(self.outbox, stored["runId"]):
            _fail("待发文件与运行号不匹配。")
        if not isinstance(entry["routes"], list) or not 1 <= len(entry["routes"]) <= 16:
            _fail("待发记录目标无效。")
        names = set()
        for route in entry["routes"]:
            fields = {"name", "fingerprint", "status", "attempts", "next_attempt_at", "error", "ack"}
            if not isinstance(route, dict) or set(route) != fields:
                _fail("待发目标结构损坏。")
            _text(route["name"], 96, "待发目标")
            if route["name"] in names:
                _fail("待发目标重复。")
            names.add(route["name"])
            if (not isinstance(route["fingerprint"], str)
                    or not re.fullmatch(r"[a-f0-9]{64}", route["fingerprint"])
                    or route["status"] not in TERMINAL | {"pending", "inflight"}):
                _fail("待发目标状态损坏。")
            _integer(route["attempts"], 0, 10, "已尝试次数")
            _number(route["next_attempt_at"], 0, 1e12, "下次重试时间")
            _text(route["error"], 2048, "通信错误", empty=True)
            if route["status"] == "acknowledged":
                _ack(_json(route["ack"]), stored)
        return entry

    def _save(self, path, entry):
        data = _json(entry)
        if len(data) > ENTRY_LIMIT:
            _fail("待发记录过大。")
        _atomic_write(path, data)

    def publish(self, payload, cancel_event=None):
        run_id = payload.get("runId", "") if isinstance(payload, dict) else ""
        empty = dict(runId=run_id, communicationStatus="disabled", acknowledgments=[])
        if not isinstance(payload, dict):
            _fail("检测记录须为对象。")
        if payload.get("result") not in ("OK", "NG"):
            return dict(empty, communicationStatus="skipped")
        if not self._enabled():
            return empty
        record = _record(payload)
        if cancel_event is not None and cancel_event.is_set():
            return dict(empty, communicationStatus="cancelled")
        with _outbox_lock(self.outbox):
            path = _entry_path(self.outbox, record["runId"])
            entry = self._load_entry(path)
            if entry is None:
                if sum(1 for _ in self.outbox.glob("*.json")) >= self.config["outbox_limit"]:
                    _fail("通信待发箱已满，请先归档已确认记录。")
                entry = dict(schema=1, record=record, routes=[
                    dict(name=r["name"], fingerprint=_fingerprint(r), status="pending",
                         attempts=0, next_attempt_at=0, error="", ack=None)
                    for r in self._enabled().values()])
                self._save(path, entry)
            elif entry["record"] != record:
                _fail("同一运行号已有不同内容，已拒绝重复发布。")
            # Repeated publish is observation only. Retries require retry_pending.
            if any(r["attempts"] for r in entry["routes"]):
                return self._report(entry)
            return self._deliver(path, entry, cancel_event)

    def retry_pending(self, cancel_event=None, *, limit=100):
        _integer(limit, 1, 1000, "单批重试记录数")
        if not self.outbox.exists():
            return []
        results = []
        with _outbox_lock(self.outbox):
            paths = sorted(self.outbox.glob("*.json"))
            if len(paths) > self.config["outbox_limit"]:
                _fail("通信待发箱记录超过配置上限。")
            entries, deferred = [], []
            enabled = self._enabled()
            for path in paths:
                if cancel_event is not None and cancel_event.is_set():
                    return []
                entry = self._load_entry(path)
                if all(r["status"] in TERMINAL - {"uncertain", "failed"} for r in entry["routes"]):
                    continue
                eligible = any(
                    state["status"] in ("pending", "inflight")
                    and state["next_attempt_at"] <= time.time()
                    and state["name"] in enabled
                    and state["fingerprint"] == _fingerprint(enabled[state["name"]])
                    for state in entry["routes"])
                if eligible:
                    entries.append((path, entry))
                elif len(deferred) < limit:
                    deferred.append(self._report(entry))
                if len(entries) >= limit:
                    break
            for path, entry in entries:
                if cancel_event is not None and cancel_event.is_set():
                    break
                results.append(self._deliver(path, entry, cancel_event))
            results.extend(deferred[:limit - len(results)])
        return results

    def _deliver(self, path, entry, cancel):
        enabled = self._enabled()
        cancelled = False
        for state in entry["routes"]:
            route = enabled.get(state["name"])
            if route is None or _fingerprint(route) != state["fingerprint"]:
                continue
            if state["status"] == "inflight":
                state["status"] = "pending" if route["receiver_idempotent"] else "uncertain"
                state["error"] = "上次发送未完成确认，保留原运行号。"
                self._save(path, entry)
            if state["status"] in TERMINAL or state["next_attempt_at"] > time.time():
                continue
            if cancel is not None and cancel.is_set():
                cancelled = True
                break
            if state["attempts"] >= self.config["max_attempts"]:
                state.update(status="failed", error="已达到最大尝试次数。")
                self._save(path, entry)
                continue
            state.update(status="inflight", attempts=state["attempts"] + 1, error="")
            self._save(path, entry)
            try:
                status, acknowledgment = _exchange(route, entry["record"], self.root, cancel)
                state.update(status=status, ack=acknowledgment, error="")
            except Exception as exc:
                cancelled = isinstance(exc, CommunicationCancelled) or (
                    cancel is not None and cancel.is_set())
                retryable = route["receiver_idempotent"] and route["protocol"] not in NATIVE
                state.update(
                    status=("pending" if state["attempts"] < self.config["max_attempts"] else "failed")
                    if retryable else "uncertain",
                    error=("通信已取消，接收状态待确认。" if cancelled else
                           str(exc) if isinstance(exc, CommunicationError) else
                           f"通信未确认（{type(exc).__name__}）。"),
                    next_attempt_at=time.time() + self.config["retry_delay_s"])
            self._save(path, entry)
            if cancelled:
                break
        return self._report(entry, cancelled=cancelled)

    def _report(self, entry, *, cancelled=False):
        enabled = self._enabled()
        acknowledgments = []
        for state in entry["routes"]:
            route = enabled.get(state["name"])
            status = state["status"]
            if status not in TERMINAL and (
                    route is None or _fingerprint(route) != state["fingerprint"]):
                status = "blocked"
            acknowledgments.append(dict(
                route=state["name"], status=status, attempts=state["attempts"],
                error=state["error"], acknowledged=status == "acknowledged", ack=state["ack"],
                configurationFingerprint=state["fingerprint"]))
        statuses = {r["status"] for r in acknowledgments}
        if cancelled:
            overall = "cancelled"
        elif statuses == {"acknowledged"}:
            overall = "acknowledged"
        elif "acknowledged" in statuses:
            overall = "partial"
        elif len(statuses) == 1:
            overall = next(iter(statuses))
        else:
            overall = "pending" if "pending" in statuses else "unconfirmed"
        return dict(runId=entry["record"]["runId"], communicationStatus=overall,
                    acknowledgments=acknowledgments)


class TriggerParser:
    """Bounded incremental line parser; does not listen or invoke detection."""

    def __init__(self, *, max_bytes=4096, include_scope=False):
        self.max_bytes = _integer(max_bytes, 16, 65507, "触发报文上限")
        self.include_scope = _boolean(include_scope, "触发范围标记")
        self._buffer = bytearray()

    def feed(self, data):
        if not isinstance(data, bytes):
            _fail("触发输入须为字节。")
        self._buffer.extend(data)
        if len(self._buffer) > self.max_bytes:
            self._buffer.clear()
            _fail("触发报文过大。")
        result = []
        try:
            while b"\n" in self._buffer:
                line, _, remaining = self._buffer.partition(b"\n")
                self._buffer = bytearray(remaining)
                text = line.removesuffix(b"\r").decode("utf-8")
                prefix, separator, barcode = text.partition(":")
                if not separator or prefix not in ("TEST", "触发检测1", "触发检测2"):
                    _fail("未知触发命令。")
                _text(barcode, self.max_bytes, "触发条码", empty=True)
                command = dict(command="TEST", step=2 if prefix == "触发检测2" else 1,
                               barcode=barcode)
                if self.include_scope:
                    command["scope"] = "cycle" if prefix == "TEST" else "step"
                result.append(command)
        except (UnicodeError, ValueError):
            self._buffer.clear()
            raise CommunicationError("触发报文无效。") from None
        return result


class ModbusTriggerPoller:
    """Explicit one-shot poll hook. The first valid sample only arms the edge."""

    def __init__(self, route, *, function, address):
        self.route = (validate_trigger(route) if "function" in route else
                      validate_config(dict(routes=[route]))["routes"][0])
        if self.route["protocol"] not in ("modbus_tcp", "modbus_rtu"):
            _fail("触发轮询需要 Modbus 通信目标。")
        if function not in ("discrete_inputs", "holding_registers"):
            _fail("触发读取仅支持功能码 02 或 03。")
        self.function = function
        self.address = _integer(address, 0, 65535, "触发地址")
        self._previous = None

    def poll(self, cancel_event=None):
        if not self.route["enabled"]:
            self._previous = None
            return dict(triggered=False, value=None, status="disabled")
        deadline = time.monotonic() + self.route["timeout_s"]
        _check(cancel_event, deadline)
        client = _modbus_client(self.route, deadline)
        try:
            with _watch_deadline(client.close, cancel_event, deadline):
                if not client.connect():
                    _fail("触发轮询连接失败。")
                method = (client.read_discrete_inputs if self.function == "discrete_inputs"
                          else client.read_holding_registers)
                response = _modbus_response(method(
                    self.address, count=1, device_id=self.route["device_id"]))
                values = response.bits if self.function == "discrete_inputs" else response.registers
                if not values or values[0] not in (0, 1):
                    _fail("触发响应须为明确的 0 或 1。")
                _check(cancel_event, deadline)
                value = int(values[0])
                triggered = self._previous == 0 and value == 1
                self._previous = value
                return dict(triggered=triggered, value=value, status="read")
        except Exception:
            self._previous = None
            raise
        finally:
            client.close()
