"""
VOICE_CHAT.md: https://github.com/VedalAI/neuro-sdk/blob/main/API/VOICE_CHAT.md
https://github.com/VedalAI/neuro-sdk/blob/main/Godot/addons/neuro-sdk/voice/voice_chat.gd
MIT License
Thanks to VedalAI for the original code and specifications <3
"""

from typing import Callable, Dict, List, Optional
from urllib.parse import quote
import asyncio
import inspect
import json
import struct

import numpy as np
import websockets


WIRE_SAMPLE_RATE = 48000
SPEAKER_FRAME_VERSION = 1
SPEAKER_FRAME_HEADER_BYTES = 4
RECONNECT_INTERVAL = 3.0


class AirisVoiceClient:
    def __init__(self):
        self.base_url = ""
        self.game_name = ""
        self.is_voice_ready = False

        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._listen_task: Optional[asyncio.Task] = None
        self._speakers: Dict[int, str] = {}
        self._next_speaker_id = 1
        self._stopped = False
        self._refused = False

        # 回调 (signal -> callback)
        self._on_voice_ready: Optional[Callable[[], None]] = None
        self._on_voice_unavailable: Optional[Callable[[str], None]] = None
        self._on_speaking_changed: Optional[Callable[[bool], None]] = None
        self._on_speech_cancelled: Optional[Callable[[], None]] = None
        self._on_audio: Optional[Callable[[np.ndarray], None]] = None

    async def start_voice(self, base_url: str, game_name: str) -> None:
        """连接 voice websocket 并握手. 停止后再次调用可重新加入"""
        self.base_url = base_url
        self.game_name = game_name
        self._stopped = False
        self._refused = False
        self.is_voice_ready = False
        if self._listen_task is not None and not self._listen_task.done():
            self._listen_task.cancel()
        self._listen_task = asyncio.create_task(self._run())

    async def stop_voice(self) -> None:
        """离开 voice chat: 发送 voice/stop 并关闭连接"""
        self._stopped = True
        self.is_voice_ready = False
        if self._listen_task is not None:
            self._listen_task.cancel()
            self._listen_task = None
        if self._ws is not None and self._ws.open:
            try:
                await self._send_control("voice/stop")
                await self._ws.close()
            except Exception:
                pass
        self._ws = None

    def register_speaker(self, speaker_name: str) -> int:
        """注册一个远程玩家, 返回用于标记其音频的 id. 不要注册 Airis 自己"""
        id_ = self._next_speaker_id
        self._next_speaker_id += 1
        self._speakers[id_] = speaker_name
        if self.is_voice_ready:
            self._schedule(self._send_roster([id_]))
        return id_

    def rename_speaker(self, id_: int, speaker_name: str) -> None:
        if id_ not in self._speakers:
            return
        self._speakers[id_] = speaker_name
        if self.is_voice_ready:
            self._schedule(self._send_roster([id_]))

    def unregister_speaker(self, id_: int) -> None:
        if self._speakers.pop(id_, None) is None:
            return
        if self.is_voice_ready:
            self._schedule(self._send_control("voice/speakers/unregister", {"ids": [id_]}))

    async def send_speaker_audio(
        self,
        id_: int,
        samples,
        sample_rate: int = WIRE_SAMPLE_RATE,
        channels: int = 1,
    ) -> None:
        """发送一个玩家的一段语音(交错 PCM, 任意采样率/声道), 会转 48kHz 单声道"""
        if not self.is_voice_ready or self._ws is None or not self._ws.open:
            return
        if id_ not in self._speakers:
            return

        wire = self._to_wire_format(samples, sample_rate, channels)
        if wire.size == 0:
            return

        header = struct.pack("<BBH", SPEAKER_FRAME_VERSION, 0, id_)
        frame = header + wire.astype(np.float32).tobytes()
        await self._ws.send(frame)

    def on_voice_ready(self, callback) -> None:
        self._on_voice_ready = callback

    def on_voice_unavailable(self, callback) -> None:
        self._on_voice_unavailable = callback

    def on_speaking_changed(self, callback) -> None:
        self._on_speaking_changed = callback

    def on_speech_cancelled(self, callback) -> None:
        self._on_speech_cancelled = callback

    def on_audio(self, callback) -> None:
        """callback(samples: np.ndarray float32) 收到 Airis 的 48kHz 单声道语音"""
        self._on_audio = callback

    def _schedule(self, coro) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # 不在 async 上下文, 下次 voice/ready 会补发全量 roster
        loop.create_task(coro)

    async def _run(self) -> None:
        while not self._stopped:
            url = self._derive_voice_url(self.base_url, self.game_name)
            if not url:
                self._refused = True
                self.is_voice_ready = False
                await self._invoke(
                    self._on_voice_unavailable,
                    "Could not derive the voice chat websocket URL. "
                    "Make sure base_url and game_name are set.",
                )
                return

            try:
                self._ws = await websockets.connect(url)
            except Exception:
                self._ws = None
                if self._stopped or self._refused:
                    return
                await asyncio.sleep(RECONNECT_INTERVAL)
                continue

            try:
                await self._send_control("voice/start")
                async for raw in self._ws:
                    await self._handle_packet(raw)
            except websockets.ConnectionClosed:
                pass
            except asyncio.CancelledError:
                raise
            finally:
                was_ready = self.is_voice_ready
                self.is_voice_ready = False
                self._ws = None

            if was_ready:
                await self._invoke(self._on_speaking_changed, False)
            if self._stopped or self._refused:
                return
            await asyncio.sleep(RECONNECT_INTERVAL)

    async def _handle_packet(self, raw) -> None:
        if isinstance(raw, str):
            await self._handle_control(raw)
            return
        # bin: 无头 f32le PCM (48kHz mono), 必须是 4 字节倍数
        if len(raw) % 4 != 0:
            return
        samples = np.frombuffer(raw, dtype=np.float32)
        if samples.size > 0:
            await self._invoke(self._on_audio, samples)

    async def _handle_control(self, text: str) -> None:
        try:
            message = json.loads(text)
        except json.JSONDecodeError:
            return
        command = message.get("command")
        data = message.get("data") or {}

        if command == "voice/ready":
            self.is_voice_ready = True
            await self._send_roster()
            await self._invoke(self._on_voice_ready)
        elif command == "voice/unavailable":
            self._refused = True
            self.is_voice_ready = False
            await self._invoke(self._on_voice_unavailable, data.get("reason", "Voice chat unavailable"))
        elif command == "voice/speaking":
            await self._invoke(self._on_speaking_changed, data.get("speaking", False))
        elif command == "voice/cancelled":
            await self._invoke(self._on_speech_cancelled)

    async def _send_roster(self, only_ids: Optional[List[int]] = None) -> None:
        speakers = [
            {"id": id_, "name": name}
            for id_, name in self._speakers.items()
            if not only_ids or id_ in only_ids
        ]
        if not speakers:
            return
        await self._send_control("voice/speakers/register", {"speakers": speakers})

    async def _send_control(self, command: str, data: Optional[dict] = None) -> None:
        if self._ws is None or not self._ws.open:
            return
        message: dict = {"command": command, "game": self.game_name}
        if data:
            message["data"] = data
        await self._ws.send(json.dumps(message))

    async def _invoke(self, callback, *args) -> None:
        if callback is None:
            return
        if inspect.iscoroutinefunction(callback):
            await callback(*args)
        else:
            result = callback(*args)
            if inspect.isawaitable(result):
                await result

    @staticmethod
    def _derive_voice_url(base_url: str, game: str) -> str:
        if not base_url or not game:
            return ""
        url = base_url
        query = ""
        query_index = url.find("?")
        if query_index >= 0:
            query = url[query_index:]
            url = url[:query_index]

        url = url.rstrip("/")
        encoded_game = quote(game, safe="")

        game_index = url.rfind("/game/")
        if url.endswith("/game"):
            path = f"{url}/{encoded_game}/voice"
        elif game_index >= 0 and url.find("/", game_index + len("/game/")) < 0:
            path = f"{url}/voice"
        else:
            path = f"{url}/game/{encoded_game}/voice"

        return path + query

    @staticmethod
    def _to_wire_format(samples, sample_rate: int, channels: int) -> np.ndarray:
        """下混+重采样, 返回 48kHz 单声道 float32"""
        if channels < 1 or sample_rate < 1:
            return np.empty(0, dtype=np.float32)

        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 1:
            arr = arr.ravel()

        if channels > 1:
            frames = arr.size // channels
            arr = arr[: frames * channels].reshape(frames, channels).mean(axis=1)

        if sample_rate == WIRE_SAMPLE_RATE:
            return arr

        out_length = int(arr.size * WIRE_SAMPLE_RATE / sample_rate)
        if out_length <= 0:
            return np.empty(0, dtype=np.float32)

        step = sample_rate / WIRE_SAMPLE_RATE
        pos = np.arange(out_length) * step
        i0 = pos.astype(np.int64)
        i1 = np.minimum(i0 + 1, arr.size - 1)
        frac = pos - i0
        return arr[i0] + (arr[i1] - arr[i0]) * frac
    