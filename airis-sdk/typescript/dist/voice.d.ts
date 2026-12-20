export type VoiceReadyCallback = () => void | Promise<void>;
export type VoiceUnavailableCallback = (reason: string) => void | Promise<void>;
export type SpeakingChangedCallback = (speaking: boolean) => void | Promise<void>;
export type SpeechCancelledCallback = () => void | Promise<void>;
export type AudioCallback = (samples: Float32Array) => void | Promise<void>;
export declare class AirisVoiceClient {
    isVoiceReady: boolean;
    baseUrl: string;
    gameName: string;
    private _ws;
    private _speakers;
    private _nextSpeakerId;
    private _stopped;
    private _refused;
    private _reconnectTimer;
    private _onVoiceReady;
    private _onVoiceUnavailable;
    private _onSpeakingChanged;
    private _onSpeechCancelled;
    private _onAudio;
    /** 连接 voice websocket 并握手. 停止后再次调用可重新加入 */
    startVoice(baseUrl: string, gameName: string): void;
    /** 离开 voice chat: 发送 voice/stop 并关闭连接 */
    stopVoice(): void;
    /** 注册一个远程玩家, 返回用于标记其音频的 id. 不要注册 Airis 自己 */
    registerSpeaker(speakerName: string): number;
    renameSpeaker(id: number, speakerName: string): void;
    unregisterSpeaker(id: number): void;
    /**
     * 发送一个玩家的一段语音(交错 PCM, 任意采样率/声道), 会转 48kHz 单声道
     * 建议块大小 20ms
     */
    sendSpeakerAudio(id: number, samples: Float32Array, sampleRate?: number, channels?: number): void;
    onVoiceReady(callback: VoiceReadyCallback): void;
    onVoiceUnavailable(callback: VoiceUnavailableCallback): void;
    onSpeakingChanged(callback: SpeakingChangedCallback): void;
    onSpeechCancelled(callback: SpeechCancelledCallback): void;
    /** callback(samples: Float32Array) 收到 Airis 的 48kHz 单声道语音. */
    onAudio(callback: AudioCallback): void;
    private _wsStart;
    private _handlePacket;
    private _handleControl;
    private _sendRoster;
    private _sendControl;
    private static _deriveVoiceUrl;
    private static _toWireFormat;
    private static _f32ToBytes;
    private static _bytesToF32;
}
