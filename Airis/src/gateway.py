from websockets.server import WebSocketServerProtocol # noqa
from urllib.parse import urlparse, unquote
from typing import Any, Dict, Optional
from collections import defaultdict
import websockets
import threading
import asyncio
import inspect
import json
import time

INTERRUPTED_TIMEOUT = 0.1


def _expand_json_strings(value):
    if isinstance(value, dict):
        return {key: _expand_json_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_json_strings(item) for item in value]
    if isinstance(value, str):
        try:
            return _expand_json_strings(json.loads(value))
        except (json.JSONDecodeError, TypeError):
            return value
    return value


def _decode_websocket_message(message):
    if isinstance(message, bytes):
        try:
            message = message.decode("utf-8")
        except UnicodeDecodeError:
            return repr(message)
    if not isinstance(message, str):
        return repr(message)

    try:
        decoded = json.loads(message)
    except json.JSONDecodeError:
        if r"\u" not in message:
            return message
        try:
            decoded = json.loads('"' + message.replace('"', '\\"') + '"')
        except json.JSONDecodeError:
            return message

    return json.dumps(_expand_json_strings(decoded), ensure_ascii=False)


class WebSocketServer:
    def __init__(self, config, logger):
        self.message_handlers: Dict[str, Any] = {}
        self.config = config
        self.logger = logger
        self.clients = defaultdict(dict)
        self.queue = asyncio.Queue()
        self.binary_queue = asyncio.Queue()
        self.handlers = {}
        self.suffix_handlers = {}
        self.loop = None

    def on(self, path: str, handler):
        self.handlers[path] = handler

    def on_suffix(self, suffix: str, handler):
        self.suffix_handlers[suffix] = handler

    async def run(self):
        self.loop = asyncio.get_running_loop()
        ws_url = self.config.get_json("system.websocket_url")
        parsed = urlparse(ws_url)
        host = parsed.hostname
        port = parsed.port
        async with websockets.serve(self._connection_handler, host, port):
            await asyncio.gather(self._sender_loop(), self._binary_sender_loop())

    def set_message_handler(self, path: str, handler):
        self.message_handlers[path] = handler

    def get_message_handler(self, path: str):
        return self.message_handlers.get(path)

    async def _connection_handler(self, websocket: WebSocketServerProtocol):
        path = websocket.path.lstrip("/")
        client_id = id(websocket)
        self.clients[path][client_id] = websocket
        self.logger.debug(f"[websocket] New connection {client_id} -> {path}")

        try:
            handler = self.handlers.get(path)
            if handler is None:
                for suffix, h in self.suffix_handlers.items():
                    if path.endswith(suffix):
                        handler = h
                        break
            if handler is not None:
                await handler(websocket, client_id)
        except websockets.ConnectionClosed:
            self.logger.debug(f"[websocket] {client_id} -> {path} connection closed.")
        except Exception as error:
            self.logger.error(
                f"[websocket] Handler failed for {client_id} -> {path}: {error}",
                exc_info=True,
            )
        finally:
            self.clients[path].pop(client_id, None)

    async def publish_async(self, path: str, data: Any, client_id: int = None):
        await self.queue.put((path, client_id, data))

    def publish(self, path: str, data: Any, client_id: int = None):
        if self.loop is None:
            raise RuntimeError("Event loop not ready")
        asyncio.run_coroutine_threadsafe(
            self.queue.put((path, client_id, data)),
            self.loop
        )

    def send_binary(self, targets, data: bytes):
        if self.loop is None:
            raise RuntimeError("Event loop not ready")
        asyncio.run_coroutine_threadsafe(
            self.binary_queue.put((list(targets), data)), self.loop
        )

    def send_text(self, targets, text: str):
        if self.loop is None:
            raise RuntimeError("Event loop not ready")
        asyncio.run_coroutine_threadsafe(
            self.binary_queue.put((list(targets), text)), self.loop
        )

    async def _binary_sender_loop(self):
        while True:
            targets, data = await self.binary_queue.get()
            for ws in targets:
                try:
                    await ws.send(data)
                except websockets.ConnectionClosed:
                    continue
                except Exception as error:
                    self.logger.warning(
                        f"[websocket] binary send failed: {error}", exc_info=True
                    )

    async def _sender_loop(self):
        while True:
            path, client_id, data = await self.queue.get()

            targets = []

            if client_id is not None:
                ws = self.clients.get(path, {}).get(client_id)
                if ws:
                    targets.append(ws)
            else:
                targets = list(self.clients.get(path, {}).values())

            msg = json.dumps(data)

            for ws in targets:
                try:
                    await ws.send(msg)
                except websockets.ConnectionClosed:
                    self.logger.debug(f"[websocket] {id(ws)} -> {path} connection closed.")
                    continue
                except Exception as error:
                    self.logger.warning(
                        f"[websocket] Failed to send to {id(ws)} -> {path}: {error}",
                        exc_info=True,
                    )
                    continue

                if path != "runtime":
                    try:
                        ProtocolRouter.Runtime.emit(
                            event="websocket/message",
                            data={
                                "path": path,
                                "direction": "S2C",
                                "client_id": id(ws),
                                "message": _decode_websocket_message(msg),
                            },
                        )
                    except Exception as error:
                        self.logger.warning(
                            f"[websocket] Failed to report {id(ws)} -> {path}: {error}",
                            exc_info=True,
                        )

class ProtocolRouter:
    ws = None
    _initialized = False
    logger = None
    state = None
    event_bus = None

    @classmethod
    def setup(cls, *, config, logger, state, event_bus):
        if cls._initialized:
            return

        cls.logger = logger
        cls.state = state
        cls.event_bus = event_bus
        cls.ws = WebSocketServer(config, logger)

        cls.ws.on("runtime", cls.Runtime.handle)
        cls.ws.on("game", cls.Game.handle)
        cls.ws.on_suffix("/voice", cls.Voice.handle)
        # ...

        cls._initialized = True

        threading.Thread(target=lambda: asyncio.run(cls.ws.run()), daemon=True).start()

    @classmethod
    def set_message_handler(cls, path: str, handler):
        cls.ws.set_message_handler(path, handler)

    class Runtime:
        @staticmethod
        async def handle(websocket: WebSocketServerProtocol, client_id: int):
            try:
                async for raw_msg in websocket:
                    ProtocolRouter.logger.debug(f"[websocket] {client_id} -> {raw_msg}")
                    ProtocolRouter.Runtime.emit(
                        event="websocket/message",
                        data={
                            "path": "runtime",
                            "direction": "C2S",
                            "client_id": client_id,
                            "message": _decode_websocket_message(raw_msg),
                        },
                    )

                    try:
                        message = json.loads(raw_msg)
                    except json.JSONDecodeError:
                        ProtocolRouter.logger.warning(f"Invalid JSON: {raw_msg}")
                        continue

                    if not isinstance(message, dict):
                        ProtocolRouter.logger.warning(f"Non-object JSON: {raw_msg}")
                        continue

                    handler = ProtocolRouter.ws.get_message_handler("runtime")
                    if handler is None:
                        ProtocolRouter.logger.error(
                            "You must set a message_handler for Runtime to handle incoming messages."
                        )
                        continue

                    try:
                        result = handler(client_id, message)
                        if inspect.isawaitable(result):
                            await result
                    except Exception as error:
                        ProtocolRouter.logger.error(
                            f"[runtime] handler error: {error}", exc_info=True
                        )

            except websockets.ConnectionClosed:
                pass
            except Exception as error:
                ProtocolRouter.logger.error(
                    f"[runtime] handle error: {error}", exc_info=True
                )

        @staticmethod
        def emit(event: str, data: dict[str, Any], meta: Optional[dict[str, Any]] = {}):
            ProtocolRouter.ws.publish(
                path="runtime",
                data={
                    "event": event,
                    "data": data,
                    "meta": {
                        "timestamp": time.time()
                    } | meta
                }
            )

    class Game:
        sessions: Dict[int, 'ProtocolRouter.Game.Session'] = {}  # client_id -> Session
        
        class Session:
            def __init__(self, client_id: int, websocket: WebSocketServerProtocol):
                self.client_id = client_id
                self.websocket = websocket
                self.game_name: Optional[str] = None
                self.registered_actions: dict = {}
                self.pending_action_id: Optional[str] = None
                self.pending_actions: Dict[str, asyncio.Future] = {}
                self.forced_action_names: list = []
                self.active_speech: dict = {}   # line_id -> {speaker, text, reply}
                self.speech_lock = threading.Lock()
                self.ended_speech_ids: set = set()

        @staticmethod
        async def handle(websocket: WebSocketServerProtocol, client_id: int):
            session = ProtocolRouter.Game.Session(client_id, websocket)
            ProtocolRouter.Game.sessions[client_id] = session
            ProtocolRouter.Runtime.emit(
                event="websocket/connected",
                data={"path": "game", "client_id": client_id},
            )

            try:
                async for raw_msg in websocket:
                    ProtocolRouter.Runtime.emit(
                        event="websocket/message",
                        data={
                            "path": "game",
                            "direction": "C2S",
                            "client_id": client_id,
                            "message": _decode_websocket_message(raw_msg),
                        },
                    )
                    try:
                        message = json.loads(raw_msg)
                    except json.JSONDecodeError:
                        ProtocolRouter.logger.warning(f"Invalid JSON: {raw_msg}")
                        continue
                    handler = ProtocolRouter.ws.get_message_handler("game")
                    if handler is None:
                        ProtocolRouter.logger.error(
                            "You must set a message_handler for Game to handle incoming messages."
                        )
                        continue

                    try:
                        result = handler(client_id, message)
                        if inspect.isawaitable(result):
                            await result
                    except Exception as error:
                        ProtocolRouter.logger.error(
                            f"[runtime] handler error: {error}", exc_info=True
                        )
            except websockets.ConnectionClosed:
                pass
            finally:
                ProtocolRouter.Game.sessions.pop(client_id, None)
                ProtocolRouter.Runtime.emit(
                    event="websocket/disconnected",
                    data={"path": "game", "client_id": client_id},
                )

        @staticmethod
        def run_action(session, data, is_cancelled=None):
            async def _action_worker():
                action_id = data["data"]["id"]

                loop = asyncio.get_running_loop()
                future = loop.create_future()

                session.pending_actions[action_id] = future

                await ProtocolRouter.ws.publish_async(
                    path="game",
                    client_id=session.client_id,
                    data=data
                )

                # is_cancelled = None 时保持原行为无限等待
                if is_cancelled is None:
                    return await future

                # 轮询等待回传 action/result, 可被打断
                while True:
                    if is_cancelled():
                        session.pending_actions.pop(action_id, None)
                        return {"success": False, "message": "interrupted"}
                    try:
                        return await asyncio.wait_for(
                            asyncio.shield(future), timeout=INTERRUPTED_TIMEOUT
                        )
                    except asyncio.TimeoutError:
                        continue

            return asyncio.run_coroutine_threadsafe(
                _action_worker(),
                ProtocolRouter.ws.loop
            ).result()

    class Voice:
        MAX_SPEAKERS = 32

        class Session:
            def __init__(self, websocket, game_name):
                self.websocket = websocket
                self.game_name = game_name
                self.speakers: Dict[int, str] = {}   # id -> name
                self.ready = False

        sessions: Dict[str, 'ProtocolRouter.Voice.Session'] = {}  # game_name -> Session

        @staticmethod
        async def handle(websocket: WebSocketServerProtocol, client_id: int):
            game_name = ProtocolRouter.Voice._parse_game_name(websocket.path.lstrip("/"))
            if game_name is None:
                await websocket.close()
                return

            session = ProtocolRouter.Voice.Session(websocket, game_name)
            ProtocolRouter.Voice.sessions[game_name] = session

            try:
                async for raw in websocket:
                    if isinstance(raw, str):
                        await ProtocolRouter.Voice._handle_control(session, raw)
                    else:
                        ProtocolRouter.Voice._handle_speaker_audio(session, raw)
            except websockets.ConnectionClosed:
                pass
            finally:
                if ProtocolRouter.Voice.sessions.get(game_name) is session:
                    ProtocolRouter.Voice.sessions.pop(game_name, None)

        @staticmethod
        async def _handle_control(session, text: str):
            try:
                message = json.loads(text)
            except json.JSONDecodeError:
                return
            command = message.get("command")
            data = message.get("data") or {}

            if command == "voice/start" and not session.ready:
                session.ready = True
                await session.websocket.send(json.dumps({
                    "command": "voice/ready",
                    "data": {"channels": 1},
                }))
            elif command == "voice/stop":
                session.ready = False
                await session.websocket.close()
            elif command == "voice/speakers/register":
                for speaker in data.get("speakers", []):
                    sid = speaker.get("id")
                    name = speaker.get("name")
                    if (
                        isinstance(sid, int) and 0 <= sid <= 0xFFFF
                        and isinstance(name, str)
                        and len(session.speakers) < ProtocolRouter.Voice.MAX_SPEAKERS
                    ):
                        session.speakers[sid] = name
            elif command == "voice/speakers/unregister":
                for sid in data.get("ids", []):
                    session.speakers.pop(sid, None)

        @staticmethod
        def _handle_speaker_audio(session, raw: bytes):
            # 4 字节头: u8 version=1 | u8 flags=0 | u16le speaker_id | f32le PCM
            if len(raw) < 4:
                return
            version = raw[0]
            speaker_id = int.from_bytes(raw[2:4], "little")
            if version != 1 or speaker_id not in session.speakers:
                return
            # PCM: raw[4:], 48kHz mono float32.
            # TODO: STT: 按 speaker_id 归属 + 累积 -> 转写.
            pass

        @staticmethod
        def _ready_targets():
            return [s.websocket for s in list(ProtocolRouter.Voice.sessions.values()) if s.ready]

        @staticmethod
        def broadcast_pcm(pcm: bytes):
            """发送语音 PCM(48kHz float32) 给所有已就绪的 voice 连接"""
            ProtocolRouter.ws.send_binary(ProtocolRouter.Voice._ready_targets(), pcm)

        @staticmethod
        def send_speaking(speaking: bool):
            ProtocolRouter.ws.send_text(
                ProtocolRouter.Voice._ready_targets(),
                json.dumps({"command": "voice/speaking", "data": {"speaking": speaking}}),
            )

        @staticmethod
        def send_cancelled():
            ProtocolRouter.ws.send_text(
                ProtocolRouter.Voice._ready_targets(),
                json.dumps({"command": "voice/cancelled"}),
            )

        @staticmethod
        def _parse_game_name(path: str):
            # path = "game/<url-encoded name>/voice"
            if path.startswith("game/") and path.endswith("/voice"):
                encoded = path[len("game/"):-len("/voice")]
                if encoded:
                    return unquote(encoded)
            return None
