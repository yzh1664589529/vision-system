"""Opt-in trigger workers. Callbacks run on the worker; marshal them to Qt signals.

TCP/serial use UTF-8 LF frames. UDP uses one complete command per datagram.
One request may await a result; additional triggers are rejected, never queued.
Modbus reads only, reporting rising edges with an empty barcode to the host.
"""

import ipaddress
import select
import socket
import threading
import time
import uuid

from production_io import (
    CommunicationError, ModbusTriggerPoller, TriggerParser, _number, _record,
    _send, _watch_deadline, validate_config,
)


class TriggerService:
    def __init__(self, config, *, on_trigger, on_error=None):
        self.config = validate_config(config)
        self.settings = self.config["trigger"]
        if not callable(on_trigger) or (on_error is not None and not callable(on_error)):
            raise CommunicationError("触发回调无效。")
        self.on_trigger, self.on_error = on_trigger, on_error
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = None
        self._pending = None
        self.local_address = None
        self.last_error = ""

    @classmethod
    def from_config(cls, config, *, on_trigger, on_error=None):
        return cls(config, on_trigger=on_trigger, on_error=on_error)

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        with self._lock:
            if self.running:
                return False
            if not self.config["enabled"] or not self.settings["enabled"]:
                return False
            self._stop.clear()
            self._ready.clear()
            self._pending = None
            self.local_address = None
            self.last_error = ""
            self._thread = threading.Thread(target=self._run, name="production-trigger", daemon=True)
            self._thread.start()
            return True

    def wait_ready(self, timeout=2):
        _number(timeout, 0, 60, "触发启动等待时间")
        return self._ready.wait(timeout) and self.running and not self.last_error

    def stop(self, timeout=2):
        """Bounded join. False means a worker/callback has not actually stopped."""
        _number(timeout, 0, 60, "触发停止等待时间")
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        return not self.running

    def complete(self, trigger_id, payload):
        """Queue a reply without doing I/O on the caller's (possibly GUI) thread."""
        with self._lock:
            pending = self._pending
            if (self._stop.is_set() or pending is None or pending["id"] != trigger_id
                    or pending["reply"] is not None or time.monotonic() >= pending["deadline"]):
                return False
            if not isinstance(payload, dict):
                raise CommunicationError("触发结果须为对象。")
            barcode = payload.get("barcode")
            if barcode != pending["barcode"]:
                raise CommunicationError("检测结果条码与触发条码不一致。")
            if payload.get("result") in ("OK", "NG"):
                record = _record(payload, allow_empty_barcode=True)
                barcode = record["barcode"]
                if ":" in barcode or "&" in barcode:
                    raise CommunicationError("触发回执条码含保留分隔符。")
                reply = (record["result"] + ":" + barcode).encode("utf-8")
            else:
                reply = ("ERROR:" + pending["barcode"]).encode("utf-8")
            if len(reply) + 1 > self.settings["max_bytes"]:
                raise CommunicationError("触发回执超过长度上限。")
            pending["reply"] = reply
            return True

    def _error(self, exc):
        self.last_error = (str(exc) if isinstance(exc, CommunicationError) else
                           f"外部触发通信失败（{type(exc).__name__}）。")
        if self.on_error is not None and not self._stop.is_set():
            try:
                self.on_error(self.last_error)
            except Exception:
                self.last_error = "外部触发错误回调失败。"

    def _accept(self, command, peer):
        if any(c in command["barcode"] for c in ":&"):
            raise CommunicationError("触发条码含保留分隔符。")
        with self._lock:
            if self._stop.is_set():
                return False
            busy = self._pending is not None
            if not busy:
                trigger_id = uuid.uuid4().hex
                self._pending = dict(id=trigger_id, barcode=command["barcode"], peer=peer,
                                     deadline=time.monotonic() + self.settings["response_timeout_s"],
                                     reply=None)
        if busy:
            self._reply(peer, b"BUSY")
            return False
        event = dict(triggerId=trigger_id, barcode=command["barcode"], step=command["step"],
                     source=self.settings["name"], protocol=self.settings["protocol"],
                     scope=command.get("scope", "cycle"))
        try:
            self.on_trigger(event)
        except Exception as exc:
            self._error(exc)
            with self._lock:
                if self._pending is not None and self._pending["id"] == trigger_id:
                    self._pending["reply"] = ("ERROR:" + command["barcode"]).encode("utf-8")
        return True

    def _finish(self):
        with self._lock:
            pending = self._pending
            if pending is None:
                return
            reply = pending["reply"]
            if reply is None and time.monotonic() >= pending["deadline"]:
                reply = ("ERROR:" + pending["barcode"]).encode("utf-8")
            if reply is None:
                return
            # Keep the slot occupied until the worker has attempted the reply.
        try:
            self._reply(pending["peer"], reply)
        finally:
            with self._lock:
                if self._pending is pending:
                    self._pending = None

    def _reply(self, peer, data):
        if peer is None or self._stop.is_set():
            return
        kind, connection, address = peer
        deadline = time.monotonic() + self.settings["timeout_s"]
        try:
            if kind == "udp":
                connection.sendto(data, address)
            elif kind == "tcp":
                _send(connection, data + b"\n", self._stop, deadline)
            else:
                with _watch_deadline(connection.close, self._stop, deadline):
                    if connection.write(data + b"\n") != len(data) + 1:
                        raise CommunicationError("触发回执未完整发送。")
        except Exception as exc:
            if not self._stop.is_set():
                self._error(exc)
        finally:
            if kind == "tcp":
                connection.close()

    def _parse(self, data, *, datagram=False):
        if len(data) > self.settings["max_bytes"]:
            raise CommunicationError("触发报文超过长度上限。")
        if datagram and not data.endswith(b"\n"):
            data += b"\n"
        parser = TriggerParser(max_bytes=self.settings["max_bytes"], include_scope=True)
        commands = parser.feed(data)
        if len(commands) != 1 or parser._buffer:
            raise CommunicationError("每次只允许一条完整触发命令。")
        return commands[0]

    def _run(self):
        try:
            protocol = self.settings["protocol"]
            if protocol in ("tcp", "udp"):
                self._network_loop()
            elif protocol == "serial":
                self._serial_loop()
            else:
                self._modbus_loop()
        except Exception as exc:
            if not self._stop.is_set():
                self._error(exc)
        finally:
            with self._lock:
                if self._pending is not None:
                    peer = self._pending["peer"]
                    if peer is not None and peer[0] == "tcp":
                        peer[1].close()
                self._pending = None
            self._ready.set()

    def _network_loop(self):
        settings = self.settings
        udp = settings["protocol"] == "udp"
        family = socket.AF_INET6 if ipaddress.ip_address(settings["host"]).version == 6 else socket.AF_INET
        clients = {}
        with socket.socket(family, socket.SOCK_DGRAM if udp else socket.SOCK_STREAM) as server:
            server.bind((settings["host"], settings["port"]))
            server.setblocking(False)
            if not udp:
                server.listen(8)
            self.local_address = server.getsockname()
            self._ready.set()
            try:
                while not self._stop.is_set():
                    self._finish()
                    ready, _, _ = select.select([server, *clients], [], [], 0.02)
                    if self._stop.is_set():
                        break
                    for sock in ready:
                        if sock is server:
                            if udp:
                                try:
                                    data, address = server.recvfrom(65536)
                                except OSError as exc:
                                    # Windows reports an oversized UDP datagram as WSAEMSGSIZE.
                                    if getattr(exc, "winerror", None) == 10040:
                                        self._error(CommunicationError("触发数据报过大。"))
                                        continue
                                    raise
                                peer = ("udp", server, address)
                                try:
                                    self._accept(self._parse(data, datagram=True), peer)
                                except CommunicationError as exc:
                                    self._error(exc)
                                    self._reply(peer, b"ERROR")
                            else:
                                conn, _ = server.accept()
                                conn.setblocking(False)
                                if len(clients) >= 8 or self._pending is not None:
                                    self._reply(("tcp", conn, None), b"BUSY")
                                else:
                                    clients[conn] = (bytearray(), time.monotonic() + settings["timeout_s"])
                        else:
                            data, deadline = clients[sock]
                            try:
                                chunk = sock.recv(65536)
                            except ConnectionError:
                                chunk = b""
                            if not chunk:
                                clients.pop(sock)
                                sock.close()
                                continue
                            data.extend(chunk)
                            if b"\n" in data or len(data) > settings["max_bytes"]:
                                clients.pop(sock)
                                peer = ("tcp", sock, None)
                                try:
                                    self._accept(self._parse(bytes(data)), peer)
                                except CommunicationError as exc:
                                    self._error(exc)
                                    self._reply(peer, b"ERROR")
                    for conn, (_, deadline) in list(clients.items()):
                        if time.monotonic() >= deadline:
                            clients.pop(conn)
                            self._reply(("tcp", conn, None), b"ERROR")
            finally:
                for conn in clients:
                    conn.close()

    def _serial_loop(self):
        import serial
        settings = self.settings
        connection = serial.serial_for_url(
            settings["serial_port"], baudrate=settings["baudrate"], bytesize=settings["bytesize"],
            parity=settings["parity"], stopbits=settings["stopbits"], timeout=0.02,
            write_timeout=settings["timeout_s"], do_not_open=True)
        try:
            with _watch_deadline(connection.close, self._stop,
                                 time.monotonic() + settings["timeout_s"]):
                connection.open()
            self._ready.set()
            data, deadline = bytearray(), None
            peer = ("serial", connection, None)
            while not self._stop.is_set():
                self._finish()
                chunk = connection.read(min(max(1, connection.in_waiting),
                                            settings["max_bytes"] + 1 - len(data)))
                if chunk:
                    if not data:
                        deadline = time.monotonic() + settings["timeout_s"]
                    data.extend(chunk)
                    if b"\n" in data or len(data) > settings["max_bytes"]:
                        try:
                            self._accept(self._parse(bytes(data)), peer)
                        except CommunicationError as exc:
                            self._error(exc)
                            self._reply(peer, b"ERROR")
                        data.clear()
                        deadline = None
                if deadline is not None and time.monotonic() >= deadline:
                    self._reply(peer, b"ERROR")
                    data.clear()
                    deadline = None
        finally:
            connection.close()

    def _modbus_loop(self):
        settings = self.settings
        poller = ModbusTriggerPoller(settings, function=settings["function"],
                                    address=settings["address"])
        self._ready.set()
        while not self._stop.is_set():
            self._finish()
            try:
                result = poller.poll(self._stop)
                if result["triggered"]:
                    self._accept(dict(barcode="", step=1, scope="cycle"), None)
            except Exception as exc:
                if not self._stop.is_set():
                    self._error(exc)
            self._stop.wait(settings["poll_interval_s"])
