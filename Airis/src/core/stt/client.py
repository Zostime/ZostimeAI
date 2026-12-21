import requests
import base64
import whisper
import wave
import io
import pyaudio
import numpy as np
from typing import Callable, Optional

from ..common.config import ConfigManager   #配置管理器
from ..common.logger import LogManager      #日志管理器

# ===============================
# STT客户端
# ===============================
class STTClient:
    def __init__(self, status_callback: Optional[Callable[[str], None]] = None):
        self.status_callback = status_callback
        self.config = ConfigManager()
        self.logger = LogManager("stt").get_logger()

        self.sample_rate = self.config.get_json("stt.sample_rate", 16000)
        self.channels = self.config.get_json("stt.channels", 1)
        self.chunk_size = self.config.get_json("stt.chunk_size", 1024)
        self.format = pyaudio.paInt16
        self.silence_threshold = self.config.get_json("stt.silence_threshold", 500)   # RMS 能量阈值
        self.silence_timeout = self.config.get_json("stt.silence_timeout", 1.0)       # 静音超时（秒）

        self.local = self.config.get_json("stt.local", True)
        self.model_name = self.config.get_json("stt.model")
        self.models_dir = self.config.get_path("stt.models_dir")
        self.language = self.config.get_json("stt.language")
        self.prompt=self.config.get_json("stt.prompt")
        self.temperature = self.config.get_json("stt.temperature")
        self.best_of = self.config.get_json("stt.best_of")
        self.beam_size = self.config.get_json("stt.beam_size")
        self.vad_filter = self.config.get_json("stt.vad_filter")

        #PyAudio实例
        self.p = pyaudio.PyAudio()
        self.stream = None
        self.detect_chunk = None

        if self.local:
            self.model = self._init_client()
        else:
            self.provider = self.config.get_json("stt.provider")
            self.api_key = self.config.get_env("STT_API_KEY")
            if self.provider == "siliconflow":
                self.api_base_url = "https://api.siliconflow.cn/v1/audio/transcriptions"
                self.cloud_model = self.config.get_json("stt.cloud_model", "FunAudioLLM/SenseVoiceSmall")
            elif self.provider == "cloudflare":
                self.account_id = self.config.get_env("STT_ACCOUNT_ID")
                self.cloudflare_model = self.config.get_json("stt.cloudflare_model", "@cf/openai/whisper-large-v3-turbo")
                self.api_base_url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/ai/run/"
    
    def _init_client(self) -> whisper.Whisper:
        try:
            model = whisper.load_model(self.model_name, download_root=str(self.models_dir))
        except Exception as e:
            raise ValueError(f"whisper初始化错误:{e}")
        return model

    def _write_status(self, message: str) -> None:
        if self.status_callback is not None:
            self.status_callback(message)

    def _is_silence(self, data: bytes) -> bool:
        """基于RMS能量的静音检测"""
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        rms = np.sqrt(np.mean(samples ** 2))
        return rms < self.silence_threshold

    def detect(self) -> bool:
        """
        录制音频：等待声音出现
        :return: 返回bool: 是否检测到音频
        """
        self.detect_chunk = None
        if self.stream:
            self.stream.close()

        self.stream = self.p.open(
            format=self.format,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )

        while True:
            try:
                self.detect_chunk = self.stream.read(self.chunk_size, exception_on_overflow=False)
            except IOError:
                continue
            if not self._is_silence(self.detect_chunk):
                return True

    def _record_until_silence(self) -> Optional[np.ndarray]:
        """
        录制音频：先等待声音出现，然后录音直到连续静音超过 silence_timeout 秒。
        返回归一化的 float32 音频数组，若未捕获到有效语音则返回 None。
        """
        if not self.stream or self.detect_chunk is None:
            raise RuntimeError("必须先调用 detect() 方法")

        #录音直到连续静音超时
        frames = [self.detect_chunk]
        silent_chunks = 0
        # 静音阈值对应的块数
        silence_limit = int((self.silence_timeout * self.sample_rate) / self.chunk_size)

        while True:
            try:
                data = self.stream.read(self.chunk_size, exception_on_overflow=False)
            except IOError:
                continue
            frames.append(data)

            if self._is_silence(data):
                silent_chunks += 1
            else:
                silent_chunks = 0

            if silent_chunks > silence_limit:
                self._write_status(f"\r检测到{self.silence_timeout}秒静音,录音结束.")
                break

        self.stream.stop_stream()
        self.stream.close()

        if not frames:
            return None

        #将字节数据转为归一化的float32数组
        pcm_bytes = b''.join(frames)
        audio_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        return audio_float32

    def _float32_to_wav_base64(self, audio_float32: np.ndarray) -> str:
        return str(base64.b64encode(self._float32_to_wav_bytes(audio_float32)).decode("utf-8"))

    def _float32_to_wav_bytes(self, audio_float32: np.ndarray) -> bytes:
        audio_int16 = (audio_float32 * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.p.get_sample_size(self.format))
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_int16.tobytes())
        return buf.getvalue()

    def listen_and_transcribe(self) -> Optional[str]:
        """主入口:录音->转写->返回文本, 若未检测到有效语音或转写失败则返回 None"""
        audio = self._record_until_silence()
        if audio is None or len(audio) == 0:
            self._write_status("\r未捕获到有效语音")
            return None
        return self.transcribe(audio)

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> Optional[str]:
        """转写归一化 float32 音频; 若非 16k 先按整数比抽取降采样到 self.sample_rate"""
        if audio is None or len(audio) == 0:
            return None
        if sample_rate != self.sample_rate:
            factor = sample_rate // self.sample_rate
            if factor > 1:
                audio = audio[::factor]
        self._write_status("\r正在转写...")
        if self.local:
            result = self.model.transcribe(
                audio=audio,
                fp16=False,
                language=self.language,
                prompt=self.prompt,
                temperature=self.temperature,
                best_of=self.best_of,
                beam_size=self.beam_size
            )   # type:ignore
            text = result["text"].strip()
            return text if text else None
        
        elif self.provider == "cloudflare":   # 使用 Cloudflare API
            headers = {"Authorization": f"Bearer {self.api_key}"}
            audio_base64 = self._float32_to_wav_base64(audio)
            response = (requests.post(
                url=f"{self.api_base_url}{self.cloudflare_model}",
                headers=headers,
                json={
                    "audio": audio_base64,
                    "task": "transcribe",
                    "vad_filter": self.vad_filter,
                    "language": self.language,
                    "initial_prompt": self.prompt,
                    "beam_size": self.beam_size
                }
            )).json()
            if not response.get("success"):
                self.logger.error(f"转录失败: {response.get('errors')}")
                return None
            text = response["result"]["text"].strip()
            return text if text else None
        
        elif self.provider == "siliconflow":    # 使用 SiliconFlow API
            wav_bytes = self._float32_to_wav_bytes(audio)   
            r = requests.post(
                self.api_base_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                data={"model": self.cloud_model},
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            ).json()
            text = (r.get("text") or "").strip()
            return text or None

    def __del__(self):
        """释放 PyAudio 资源"""
        if hasattr(self, 'p'):
            self.p.terminate()
