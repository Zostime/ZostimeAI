/*
VOICE_CHAT.md: https://github.com/VedalAI/neuro-sdk/blob/main/API/VOICE_CHAT.md
https://github.com/VedalAI/neuro-sdk/blob/main/Godot/addons/neuro-sdk/voice/voice_chat.gd
MIT License
Thanks to VedalAI for the original code and specifications <3
*/

import WebSocket from "isomorphic-ws";

const WIRE_SAMPLE_RATE = 48000;
const SPEAKER_FRAME_VERSION = 1;
const RECONNECT_INTERVAL = 3.0;

export type VoiceReadyCallback = () => void | Promise<void>;
export type VoiceUnavailableCallback = (reason: string) => void | Promise<void>;
export type SpeakingChangedCallback = (speaking: boolean) => void | Promise<void>;
export type SpeechCancelledCallback = () => void | Promise<void>;
export type AudioCallback = (samples: Float32Array) => void | Promise<void>;

export class AirisVoiceClient {
    isVoiceReady: boolean = false;
    baseUrl: string = "";
    gameName: string = "";

    private _ws: WebSocket | null = null;
    private _speakers = new Map<number, string>();
    private _nextSpeakerId = 1;
    private _stopped = false;
    private _refused = false;
    private _reconnectTimer: ReturnType<typeof setTimeout> | undefined = undefined;

    private _onVoiceReady: VoiceReadyCallback | null = null;
    private _onVoiceUnavailable: VoiceUnavailableCallback | null = null;
    private _onSpeakingChanged: SpeakingChangedCallback | null = null;
    private _onSpeechCancelled: SpeechCancelledCallback | null = null;
    private _onAudio: AudioCallback | null = null;

    /** 连接 voice websocket 并握手. 停止后再次调用可重新加入 */
    startVoice(baseUrl: string, gameName: string): void {
        this.baseUrl = baseUrl;
        this.gameName = gameName;
        this._stopped = false;
        this._refused = false;
        this.isVoiceReady = false;
        this._wsStart();
    }

    /** 离开 voice chat: 发送 voice/stop 并关闭连接 */
    stopVoice(): void {
        this._stopped = true;
        this.isVoiceReady = false;
        if (this._reconnectTimer) {
            clearTimeout(this._reconnectTimer);
            this._reconnectTimer = undefined;
        }
        if (this._ws) {
            if (this._ws.readyState === WebSocket.OPEN) {
                this._sendControl("voice/stop");
            }
            this._ws.close();
            this._ws = null;
        }
    }

    /** 注册一个远程玩家, 返回用于标记其音频的 id. 不要注册 Airis 自己 */
    registerSpeaker(speakerName: string): number {
        const id = this._nextSpeakerId++;
        this._speakers.set(id, speakerName);
        if (this.isVoiceReady) {
            this._sendRoster([id]);
        }
        return id;
    }

    renameSpeaker(id: number, speakerName: string): void {
        if (!this._speakers.has(id)) return;
        this._speakers.set(id, speakerName);
        if (this.isVoiceReady) {
            this._sendRoster([id]);
        }
    }

    unregisterSpeaker(id: number): void {
        if (!this._speakers.delete(id)) return;
        if (this.isVoiceReady) {
            this._sendControl("voice/speakers/unregister", { ids: [id] });
        }
    }

    /**
     * 发送一个玩家的一段语音(交错 PCM, 任意采样率/声道), 会转 48kHz 单声道
     * 建议块大小 20ms
     */
    sendSpeakerAudio(
        id: number,
        samples: Float32Array,
        sampleRate: number = WIRE_SAMPLE_RATE,
        channels: number = 1
    ): void {
        if (!this.isVoiceReady || !this._ws || this._ws.readyState !== WebSocket.OPEN) return;
        if (!this._speakers.has(id)) return;

        const wire = AirisVoiceClient._toWireFormat(samples, sampleRate, channels);
        if (wire.length === 0) return;

        const frame = new Uint8Array(4 + wire.length * 4);
        frame[0] = SPEAKER_FRAME_VERSION;
        frame[1] = 0;
        new DataView(frame.buffer).setUint16(2, id, true);  // little-endian
        frame.set(AirisVoiceClient._f32ToBytes(wire), 4);
        this._ws.send(frame.buffer);
    }

    onVoiceReady(callback: VoiceReadyCallback): void { this._onVoiceReady = callback; }
    onVoiceUnavailable(callback: VoiceUnavailableCallback): void { this._onVoiceUnavailable = callback; }
    onSpeakingChanged(callback: SpeakingChangedCallback): void { this._onSpeakingChanged = callback; }
    onSpeechCancelled(callback: SpeechCancelledCallback): void { this._onSpeechCancelled = callback; }
    /** callback(samples: Float32Array) 收到 Airis 的 48kHz 单声道语音. */
    onAudio(callback: AudioCallback): void { this._onAudio = callback; }

    private _wsStart(): void {
        if (this._ws) {
            try { this._ws.close(); } catch { /* ignore */ }
            this._ws = null;
        }

        const url = AirisVoiceClient._deriveVoiceUrl(this.baseUrl, this.gameName);
        if (!url) {
            this._refused = true;
            this.isVoiceReady = false;
            this._onVoiceUnavailable?.(
                "Could not derive the voice chat websocket URL. Make sure baseUrl and gameName are set."
            );
            return;
        }

        const ws = new WebSocket(url);
        this._ws = ws;

        ws.addEventListener("open", () => {
            this._sendControl("voice/start");
        });

        ws.addEventListener("message", (event: any) => {
            this._handlePacket(event.data);
        });

        ws.addEventListener("close", () => {
            const wasReady = this.isVoiceReady;
            this.isVoiceReady = false;
            this._ws = null;
            if (wasReady) {
                this._onSpeakingChanged?.(false);
            }
            if (!this._stopped && !this._refused) {
                this._reconnectTimer = setTimeout(() => this._wsStart(), RECONNECT_INTERVAL * 1000);
            }
        });

        ws.addEventListener("error", () => {
            // 重连在 close 里处理
        });
    }

    private _handlePacket(data: any): void {
        if (typeof data === "string") {
            this._handleControl(data);
            return;
        }

        let bytes: Uint8Array;
        if (data instanceof ArrayBuffer) {
            bytes = new Uint8Array(data);
        } else if (ArrayBuffer.isView(data)) {
            bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        } else {
            return;
        }

        if (bytes.length % 4 !== 0) return;  // 必须是 4 字节倍数
        const samples = AirisVoiceClient._bytesToF32(bytes);
        if (samples.length > 0) {
            this._onAudio?.(samples);
        }
    }

    private _handleControl(text: string): void {
        let message: any;
        try {
            message = JSON.parse(text);
        } catch {
            return;
        }
        const command = message.command;
        const data = message.data || {};

        if (command === "voice/ready") {
            this.isVoiceReady = true;
            this._sendRoster();
            this._onVoiceReady?.();
        } else if (command === "voice/unavailable") {
            this._refused = true;
            this.isVoiceReady = false;
            this._onVoiceUnavailable?.(data.reason ?? "Voice chat unavailable");
        } else if (command === "voice/speaking") {
            this._onSpeakingChanged?.(data.speaking ?? false);
        } else if (command === "voice/cancelled") {
            this._onSpeechCancelled?.();
        }
    }

    private _sendRoster(onlyIds?: number[]): void {
        const speakers: { id: number; name: string }[] = [];
        for (const [id, name] of this._speakers) {
            if (onlyIds && !onlyIds.includes(id)) continue;
            speakers.push({ id, name });
        }
        if (speakers.length === 0) return;
        this._sendControl("voice/speakers/register", { speakers });
    }

    private _sendControl(command: string, data?: object): void {
        if (!this._ws || this._ws.readyState !== WebSocket.OPEN) return;
        const message: any = { command, game: this.gameName };
        if (data) message.data = data;
        this._ws.send(JSON.stringify(message));
    }

    private static _deriveVoiceUrl(baseUrl: string, game: string): string {
        if (!baseUrl || !game) return "";

        let url = baseUrl;
        let query = "";
        const queryIndex = url.indexOf("?");
        if (queryIndex >= 0) {
            query = url.substring(queryIndex);
            url = url.substring(0, queryIndex);
        }

        url = url.replace(/\/+$/, "");
        const encodedGame = encodeURIComponent(game);

        const gameIndex = url.lastIndexOf("/game/");
        let path: string;
        if (url.endsWith("/game")) {
            path = `${url}/${encodedGame}/voice`;
        } else if (gameIndex >= 0 && url.indexOf("/", gameIndex + "/game/".length) < 0) {
            path = `${url}/voice`;
        } else {
            path = `${url}/game/${encodedGame}/voice`;
        }

        return path + query;
    }

    private static _toWireFormat(samples: Float32Array, sampleRate: number, channels: number): Float32Array {
        if (channels < 1 || sampleRate < 1) return new Float32Array(0);

        let mono = samples;
        if (channels > 1) {
            const frames = Math.floor(samples.length / channels);
            mono = new Float32Array(frames);
            for (let i = 0; i < frames; i++) {
                let sum = 0;
                for (let c = 0; c < channels; c++) {
                    sum += samples[i * channels + c];
                }
                mono[i] = sum / channels;
            }
        }

        if (sampleRate === WIRE_SAMPLE_RATE) return mono;

        const outLength = Math.floor(mono.length * WIRE_SAMPLE_RATE / sampleRate);
        if (outLength <= 0) return new Float32Array(0);

        const step = sampleRate / WIRE_SAMPLE_RATE;
        const resampled = new Float32Array(outLength);
        for (let i = 0; i < outLength; i++) {
            const pos = i * step;
            const i0 = Math.floor(pos);
            const i1 = Math.min(i0 + 1, mono.length - 1);
            const frac = pos - i0;
            resampled[i] = mono[i0] + (mono[i1] - mono[i0]) * frac;
        }
        return resampled;
    }

    private static _f32ToBytes(samples: Float32Array): Uint8Array {
        const bytes = new Uint8Array(samples.length * 4);
        const view = new DataView(bytes.buffer);
        for (let i = 0; i < samples.length; i++) {
            view.setFloat32(i * 4, samples[i], true);  // little-endian
        }
        return bytes;
    }

    private static _bytesToF32(bytes: Uint8Array): Float32Array {
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        const samples = new Float32Array(bytes.length / 4);
        for (let i = 0; i < samples.length; i++) {
            samples[i] = view.getFloat32(i * 4, true);  // little-endian
        }
        return samples;
    }
}
