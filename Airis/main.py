import threading
import datetime
import keyboard
import queue
import time
import json
import sys
from html.parser import HTMLParser
import textwrap
import os
import psutil
import numpy as np

from src.core.prompts.manager import PromptBuilder
from src.core.memory.manager import MemoryManager
from src.core.common.config import ConfigManager
from src.core.common.logger import LogManager
from src.core.tts.client import TTSClient
from src.core.stt.client import STTClient
from src.core.llm.client import LLMClient

from src.gateway import ProtocolRouter
from src.output import OutputManager
from src.event_bus import EventBus

# 配置
USER = "Zostime"
ENABLE_TOOLS = True # 某些 LLM 不支持 tool_calls 则设为 False

def write_stt_status(message: str, end: str = '') -> None:
    message = message.lstrip("\r")
    OUTPUT.write("stdout", f"\r\x1b[2K{message}", end=end)

def emit_tts_state(state: str) -> None:
    ProtocolRouter.Runtime.emit(
        event=f"tts/{state}",
        data={}
    )
    if state == "start":
        ProtocolRouter.Voice.send_speaking(True)
    elif state == "end":
        ProtocolRouter.Voice.send_speaking(False)
    elif state == "interrupt":
        ProtocolRouter.Voice.send_cancelled()

def forward_tts_to_voice(int16_data: bytes) -> None:
    """24kHz int16 -> 48kHz float32 (线性插值 2x), 广播到 voice socket"""
    samples = np.frombuffer(int16_data, dtype=np.int16).astype(np.float32) / 32768.0
    n = samples.shape[0]
    if n < 2:
        return
    out = np.empty(2 * n - 1, dtype=np.float32)
    out[0::2] = samples
    out[1::2] = (samples[:-1] + samples[1:]) * 0.5
    ProtocolRouter.Voice.broadcast_pcm(out.tobytes())

class EventHandlers:
    @staticmethod
    def input_handler(event):
        data = event["data"]
        if data.get("type") == "force_action":
            action_names = data.get("action_names")
            if (
                not data.get("session_id")
                or not isinstance(action_names, list)
                or not action_names
                or any(not isinstance(name, str) or not name.strip() for name in action_names)
            ):
                LOGGER.logger.error(
                    "拒绝无效的 force_action 输入: 必须提供 session_id 和非空 action_names"
                )
                return

        INTERRUPT.clear()
        AGENT.memory = AGENT.build_memory_context(
            data['content'],
            source=(
                data["source"]
                if data.get("type") in ("force_action", "context")
                else None
            ),
        )

        task = {
            "type": data['type'],
            "source": data['source'],
            "content": data['content'],
            "ephemeral_context": data['ephemeral_context'],
            "priority": data['priority'],
            "reply": data.get("reply", "maybe")
        }
        if data['type'] == "force_action":
            task["session_id"] = data["session_id"]
            task["action_names"] = data.get("action_names", [])
            task["state"] = data.get("state", "")
        llm_queue.put(task)

    # noinspection PyUnusedLocal
    @staticmethod
    def interrupt_handler(event):
        TTS.interrupt()

class InterruptManager:
    def __init__(self):
        self.event = threading.Event()
        threading.Thread(target=self.listener, daemon=True).start()

    def trigger(self):
        self.event.set()
        EVENT_BUS.emit(event_type="interrupt")

    def clear(self):
        self.event.clear()

    def is_interrupted(self):
        return self.event.is_set()

    def listener(self):
        while True:
            if CONFIG.get_json("system.enabled_stt"):
                STT.detect()
            else:
                keyboard.wait("ctrl+f1")

            AGENT.pending_refeed = (
                AGENT.current_tasks
                if (not AGENT.idle and should_barge_in())
                else None
            )
            self.trigger()
            AGENT.interrupt()
            self.handle_user_input()

    @staticmethod
    def handle_user_input():
        OUTPUT.write("stdout", "")
        if CONFIG.get_json("system.enabled_stt"):
            while True:
                write_stt_status("开始录音...")
                user_input = STT.listen_and_transcribe()
                if user_input is not None:
                    write_stt_status(f"{USER}:{user_input}", end='\n')
                    break
                else:
                    write_stt_status("未识别到音频")
                    time.sleep(1)
        else:
            user_input = input(f"{USER}:")

        EVENT_BUS.emit(
            event_type="input",
            data={
                "type": "user_input",
                "source": USER,
                "content": user_input,
                "reply": "maybe",
                "ephemeral_context": False,
                "priority": "high",
            },
        )

class Agent:
    def __init__(self):
        self.memory_filter_ssml = True
        self.pending_inputs = queue.Queue()

        self._cancel = threading.Event()
        self.llm_task_lock = threading.Lock()

        self.builtin_tools: set[str] = set()

        # State.Agent
        self.memory = "无相关记忆"
        self.idle = True
        self.context_lock = threading.Lock()
        self.unread_events = queue.Queue(
            maxsize=CONFIG.get_json("system.max_unread_events")
        )

        self.pending_context = queue.Queue()    #直接注入进user_input或者触发main
        self.pending_refeed = None

        # 以下的状态更新为当前轮次
        self.current_messages = None
        self.current_tasks = None
        self.has_called_tool = False
        self.turn_reply = "maybe"

        # thread start
        threading.Thread(target=self.input_dispatcher, daemon=True).start()

    def main(self, tasks):
        """接受 tasks 并处理 LLM + func_call 请求"""
        with self.llm_task_lock:
            self._cancel.clear()
            if isinstance(tasks, dict):
                tasks = [tasks]

            self.idle = False
            self.current_tasks = tasks
            self.has_called_tool = False

            try:
                messages = self.build_conversation_messages(tasks)
                unread_background = []
                force_action_pending = any(
                    task.get("type") == "force_action" for task in tasks
                )
                force_action_sessions = {
                    task.get("session_id")
                    for task in tasks
                    if task.get("type") == "force_action"
                    and task.get("session_id") is not None
                }
                persisted_force_sessions = set()

                # Determine the reply behavior for force_action tasks
                turn_reply = "maybe"
                for task in tasks:
                    if task.get("type") == "force_action":
                        turn_reply = task.get("reply", "maybe")
                        break
                self.turn_reply = turn_reply

                while True:
                    # 实时消费 context
                    with self.context_lock:
                        new_bg = []
                        while not self.unread_events.empty():
                            new_bg.append(self.unread_events.get_nowait())
                        fresh = []
                        while not self.pending_context.empty():
                            fresh.append(self.pending_context.get_nowait())

                    # silent=true: 实时刷新 system prompt
                    if new_bg:
                        unread_background.extend(new_bg)
                        messages[0] = {
                            "role": "system",
                            "content": self.build_system_prompt(unread_background),
                        }
                    # silent=false: 实时注入 user input
                    for game_name, msg in fresh:
                        messages.append(
                            {"role": "user", "name": game_name, "content": msg}
                        )
                        ProtocolRouter.Runtime.emit(
                            event="debug/info",
                            data=f"实时注入 context [{game_name}]: {msg}"
                        )

                    tools, tool_map, tool_choice = self.collect_tools(
                        tasks, force_action_pending
                    )
                    with self.context_lock:
                        self.current_messages = [
                            message.copy() for message in messages
                        ]
                    result = self.stream_llm_response(messages, tools, tool_choice, tasks, reply=turn_reply)
                    if result is None or self.is_interrupted():
                        break

                    tokens_used = result.get("tokens_used")
                    if tokens_used is None:
                        LOGGER.logger.warning("本次请求输入/输出 token 数不可用")
                    else:
                        ProtocolRouter.Runtime.emit(
                            event="llm/usage",
                            data={
                                "prompt_tokens": tokens_used.prompt_tokens,
                                "completion_tokens": tokens_used.completion_tokens,
                            }
                        )

                    tool_calls = result.get("tool_calls") or []
                    if not tool_calls:
                        break
                    self.has_called_tool = True
                    self.append_assistant_tool_message(messages, result, tool_calls)
                    successful_sessions = self.execute_tool_calls(
                        tool_calls, tool_map, messages
                    )
                    successful_force_sessions = (
                        successful_sessions & force_action_sessions
                    )
                    if successful_force_sessions:
                        force_action_pending = False
                        new_force_sessions = (
                            successful_force_sessions - persisted_force_sessions
                        )
                        if new_force_sessions:
                            self.persist_force_action_context(
                                tasks, new_force_sessions
                            )
                            persisted_force_sessions.update(new_force_sessions)

                    if self.is_interrupted():
                        break

                    TTS.finished()
                    TTS.player_idle.wait()
            except Exception as error:
                TTS.feed(f"Someone tell {USER} there is a problem with my AI.")
                LOGGER.logger.error(
                    f"处理 LLM 请求时发生未知错误: {error}", exc_info=True
                )
            finally:
                try:
                    TTS.finished()
                    TTS.player_idle.wait()
                finally:
                    self.idle = True

    def input_dispatcher(self):
        """空闲时若有待处理输入直接唤醒Main LLM, 否则积累输入"""
        while True:
            with self.context_lock:
                pending_inputs = list(self.pending_inputs.queue)

            if self.idle and pending_inputs:
                ProtocolRouter.Runtime.emit(
                    event="debug/info", data=f"triggle main LLM"
                )

                tasks = []
                for _ in range(len(pending_inputs)):
                    try:
                        tasks.append(self.pending_inputs.get_nowait())
                    except queue.Empty:
                        break
                if not tasks:
                    tasks = [{"source": "Airis", "content": "", "ephemeral_context": False}]
                self.main(tasks)
            else:
                time.sleep(0.1)

    def interrupt(self):
        """中断 LLM 工具链"""
        self._cancel.set()

    def is_interrupted(self) -> bool:
        return self._cancel.is_set()

    def filter_memory_content(self, content: str) -> str:
        filtered_content = content
        if self.memory_filter_ssml:
            text_parts = []
            parser = HTMLParser(convert_charrefs=True)
            parser.handle_data = text_parts.append
            parser.feed(content)
            parser.close()
            filtered_content = "".join(text_parts)
        return filtered_content

    @staticmethod
    def game_memory_id(game_name: str) -> str:
        return f"game:{game_name}"

    def build_memory_context(self, user_input, source=None) -> str:
        user_ltm = MEMORY.search_ltm(user_input, USER)  # [{'memory': str, 'score': datetime}, ...]
        assistant_ltm = MEMORY.search_ltm(user_input, 'Airis')
        game_ltm = []
        if source is not None:
            game_ltm = MEMORY.search_ltm(
                user_input,
                self.game_memory_id(source),
            )

        note = MEMORY.note.read()

        # LTM排序(相关性高在前)
        user_ltm = sorted(user_ltm, key=lambda x: x.get("score", 0.5), reverse=True)
        assistant_ltm = sorted(assistant_ltm, key=lambda x: x.get("score", 0.5), reverse=True)
        game_ltm = sorted(game_ltm, key=lambda x: x.get("score", 0.5), reverse=True)

        parts = ["[记忆上下文]"]

        if user_ltm:
            parts.append("\n用户长期记忆:")
            for entry in user_ltm:
                memory = entry.get("memory")
                score = entry.get("score")
                parts.append(f"- [{score:.2f}] {memory}")

        if assistant_ltm:
            parts.append("\n助手长期记忆:")
            for entry in assistant_ltm:
                memory = entry.get("memory")
                score = entry.get("score")
                parts.append(f"- [{score:.2f}] {memory}")

        if game_ltm:
            parts.append(f"\n来自{source}的长期记忆:")
            for entry in game_ltm:
                memory = entry.get("memory")
                score = entry.get("score")
                parts.append(f"- [{score:.2f}] {memory}")

        if note:
            parts.append("\nNOTE:")
            parts.append(note)

        if len(parts) == 1:
            return "没有相关记忆"

        return "\n".join(parts)

    def build_system_prompt(self, unread_events):
        events_text = (
            "\n".join(f"- {e}" for e in unread_events)
            if unread_events else "(无 context)"
        )
        return PROMPT.build(profile="main", context={
            "system.md": {},
            "personality.md": {},
            "memory.md": {
                "memory": self.memory,
            },
            "runtime_state.md": {
                "current_time": datetime.datetime.now(),
                "unread_events": events_text,
            }
        })

    def build_conversation_messages(self, tasks):
        messages = [{"role": "system", "content": self.build_system_prompt([])}]
        user_stm = MEMORY.search_stm(USER)
        assistant_stm = MEMORY.search_stm("Airis")
        user_stm = sorted(user_stm, key=lambda item: item.get("timestamp", 0))
        assistant_stm = sorted(
            assistant_stm,
            key=lambda item: item.get("timestamp", 0)
        )

        for user_entry, assistant_entry in zip(user_stm, assistant_stm):
            messages.extend([
                {
                    "role": "user",
                    "name": USER,
                    "content": user_entry["memory"]
                },
                {"role": "assistant", "content": assistant_entry["memory"]}
            ])

        game_sources = dict.fromkeys(
            task["source"]
            for task in tasks
            if task.get("type") == "force_action"
            and task.get("source") is not None
        )
        for source in game_sources:
            game_stm = MEMORY.search_stm(self.game_memory_id(source))
            game_entries = sorted(
                game_stm,
                key=lambda item: item.get("timestamp", 0),
            )
            for entry in game_entries:
                messages.append({
                    "role": "user",
                    "name": source,
                    "content": entry["memory"],
                })

        for task in tasks:
            content = task["content"]
            if task.get("type") == "force_action" and task.get("state"):
                content = f"游戏状态:\n{task['state']}\n\n动作要求:\n{content}"
            messages.append({
                "role": "user",
                "name": task["source"],
                "content": content,
            })
        return messages

    def persist_force_action_context(self, tasks, session_ids):
        for task in tasks:
            if (
                task.get("type") != "force_action"
                or task.get("session_id") not in session_ids
                or task.get("ephemeral_context", False)
            ):
                continue

            memory = (
                f"已完成来自{task['source']}的强制动作请求\n"
                f"游戏状态:\n{task.get('state', '')}\n"
                f"动作要求:\n{task['content']}"
            )
            MEMORY.add_memory(
                memory,
                user_id=self.game_memory_id(task["source"]),
            )

    def collect_tools(self, tasks, force_action_pending):
        tools = []
        tool_map = {}
        forced_actions = {}
        game_tool_count = 0

        for task_index, task in enumerate(tasks):
            if task.get("type") == "force_action":
                session_id = task.get("session_id")
                action_names = task.get("action_names") or []
                if session_id is None or not action_names:
                    raise ValueError(
                        "force_action task must include session_id and action_names "
                        f"(task_index={task_index}, source={task.get('source')!r}, "
                        f"session_id={session_id!r}, "
                        f"action_names={task.get('action_names')!r})"
                    )
                forced_actions.setdefault(session_id, set()).update(action_names)

        for session in ProtocolRouter.Game.sessions.values():
            is_builtin = session.game_name in self.builtin_tools
            for action in session.registered_actions.values():
                allowed_names = forced_actions.get(session.client_id)
                if not is_builtin and forced_actions and (
                    allowed_names is None or action["name"] not in allowed_names
                ):
                    continue

                safe_name = f"{session.client_id}_{action['name']}"
                tools.append({
                    "type": "function",
                    "function": {
                        "name": safe_name,
                        "description": action["description"],
                        "parameters": action.get("schema") or {
                            "type": "object",
                            "properties": {}
                        }
                    }
                })
                tool_map[safe_name] = (session, action["name"])
                if not is_builtin:
                    game_tool_count += 1

        if forced_actions and game_tool_count == 0:
            raise ValueError("force_action task has no registered action names")

        tool_choice = (
            "required" if forced_actions and force_action_pending else "auto"
        )
        return tools, tool_map, tool_choice

    def stream_llm_response(self, messages, tools, tool_choice, tasks, reply="maybe"):
        sources = [task["source"] for task in tasks]
        stream_data = {"source": sources[0]}
        if len(sources) > 1:
            stream_data["sources"] = sources
        response = ""

        contents = [task["content"] for task in tasks]
        ProtocolRouter.Runtime.emit(
            event="llm/stream_start",
            data={"sources": sources, "contents": contents}
        )
        try:
            generator = LLM.chat_stream(
                messages=messages,
                tools=tools if ENABLE_TOOLS else None,
                tool_choice=tool_choice,
                stream_options={"include_usage": True}
            )
            buffer = ""
            sentence_endings = (".", "。", "!", "！", "?", "？", "\n")

            while True:
                if self.is_interrupted():
                    generator.close()
                    return None

                try:
                    chunk = next(generator)
                except StopIteration as stop:
                    result = stop.value
                    if reply != "never":    # reply = "never"|"maybe"|"always"
                        TTS.feed(buffer)
                    if not result.get("tool_calls"):
                        persistent_tasks = [
                            task for task in tasks
                            if not task.get("ephemeral_context", False)
                        ]
                        if persistent_tasks:
                            if len(persistent_tasks) == len(tasks):
                                MEMORY.add_memory(
                                    self.filter_memory_content(
                                        result["full_content"]
                                    ),
                                    user_id="Airis"
                                )
                            for task in persistent_tasks:
                                if task.get("type") != "force_action":
                                    MEMORY.add_memory(
                                        task["content"],
                                        user_id=task["source"],
                                    )
                    return result

                buffer += chunk
                if any(ending in buffer for ending in sentence_endings):
                    if reply != "never":
                        TTS.feed(buffer)
                    response += buffer
                    buffer = ""

                ProtocolRouter.Runtime.emit(
                    event="llm/stream", data={"chunk": chunk}
                )
        finally:
            ProtocolRouter.Runtime.emit(
                event="llm/stream_end",
                data={"sources": stream_data, "response": response}
            )

    def append_assistant_tool_message(self, messages, result, tool_calls):
        messages.append({
            "role": "assistant",
            "content": result.get("full_content"),
            "tool_calls": [
                {
                    "id": tool_call["id"],
                    "type": "function",
                    "function": {
                        "name": tool_call["name"],
                        "arguments": json.dumps(tool_call["arguments"])
                    }
                }
                for tool_call in tool_calls
            ]
        })

    def execute_tool_calls(self, tool_calls, tool_map, messages):
        successful_sessions = set()
        for tool_call in tool_calls:
            if self.is_interrupted():
                break

            try:
                tool_name = tool_call["name"]
                mapped_action = tool_map.get(tool_name)
                if mapped_action is None:
                    matches = [
                        action
                        for action in tool_map.values()
                        if action[1] == tool_name
                    ]
                    if len(matches) == 1:
                        LOGGER.logger.warning(
                            f"LLM returned unqualified action name {tool_name!r}; "
                            "using its unique registered session"
                        )
                        mapped_action = matches[0]
                    elif matches:
                        raise ValueError(
                            f"Action name {tool_name!r} is ambiguous across "
                            "multiple sessions"
                        )
                    else:
                        raise KeyError(f"Action name {tool_name!r} is not registered")

                session, real_name = mapped_action
                result = ProtocolRouter.Game.run_action(
                    session=session,
                    data={
                        "command": "action",
                        "data": {
                            "id": tool_call["id"],
                            "name": real_name,
                            "data": json.dumps(tool_call.get("arguments", {}))
                        }
                    },
                    is_cancelled=self.is_interrupted
                )

                if result.get("success"):
                    successful_sessions.add(session.client_id)
                    session.forced_action_names.clear()
                output = result.get("message", "")
            except Exception as error:
                output = f"工具执行失败: {error}"
            
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": str(output)
            })
            ProtocolRouter.Runtime.emit(
                event="llm/tool_call",
                data={"name": tool_call["name"]}
            )
        return successful_sessions

def llm_worker():
    while True:
        task = llm_queue.get()
        if task is None:
            break
        
        if task['type'] == "force_action":  # 直接输入 Main LLM
            priority = task['priority']

            tasks = []  # tasks 组装
            while True:
                try:
                    tasks.append(AGENT.pending_inputs.get_nowait())
                except queue.Empty:
                    break
            tasks.append(task)

            if TTS.player_idle.is_set():
                pass

            elif priority == "low":
                TTS.player_idle.wait()

            elif priority == "medium":
                TTS.sentence_boundary_idle.wait()
                if not INTERRUPT.is_interrupted():
                    INTERRUPT.trigger()

            elif priority == "high":
                TTS.word_boundary_idle.wait()
                if not INTERRUPT.is_interrupted():
                    INTERRUPT.trigger()

            elif priority == "critical":
                if not INTERRUPT.is_interrupted():
                    INTERRUPT.trigger()
                
            AGENT.main(tasks)

        else:
            refeed = AGENT.pending_refeed
            AGENT.pending_refeed = None
            with AGENT.context_lock:
                for t in (refeed or []):
                    AGENT.pending_inputs.put(t)   
                AGENT.pending_inputs.put(task)    
            if refeed:
                ProtocolRouter.Runtime.emit(
                    event="debug/info",
                    data=f"[barge-in] re-fed {len(refeed)} task(s)",
                )

def should_barge_in() -> bool:
    if AGENT.turn_reply == "never":
        result = False
    elif AGENT.has_called_tool:   # 先前输入还未有工具调用
        result = False
    elif TTS.first_audio_playback_time is None: # TTS还未播放
        result = True
    else:   # 若TTS播放后在阈值内接到新输入
        result = (time.time() - TTS.first_audio_playback_time) < CONFIG.get_json("system.barge_in_window")
    ProtocolRouter.Runtime.emit(
        event="debug/info",
        data=f"[barge-in] decide={result} reply={AGENT.turn_reply} "
             f"tool={AGENT.has_called_tool} tts_at={TTS.first_audio_playback_time}",
    )
    return result

def tts_worker():
    text_parts = []
    parser = HTMLParser(convert_charrefs=True)
    parser.handle_data = text_parts.append
    while True:
        word = TTS.subtitle_queue.get()
        OUTPUT.write("stderr", word, end='')
        parser.feed(word)
        plain_text = "".join(text_parts)
        text_parts.clear()
        if plain_text:
            OUTPUT.write("stdout", plain_text, end='')
            ProtocolRouter.Runtime.emit(
                event="tts/subtitle_chunk",
                data={"content": plain_text}
            )

async def game_message_handler(client_id, message):
    def _end_speech(line_id):
        with session.speech_lock:
            info = session.active_speech.pop(line_id, None)   # 幂等
        if info is None:
            return
        session.ended_speech_ids.add(line_id)
        reply, speaker, text = info["reply"], info["speaker"], info["text"]
        
        if reply == "never":
            return
        if reply == "always":
            AGENT.interrupt()
            INTERRUPT.trigger()
            EVENT_BUS.emit(
                event_type="input",
                data={"type": "context", "source": speaker, "content": text,
                    "ephemeral_context": False, "reply": "always", "priority": "high"},
            )
        else:   # reply == "maybe"
            EVENT_BUS.emit(
                event_type="input",
                data={"type": "context", "source": speaker, "content": text,
                    "ephemeral_context": False, "reply": "maybe", "priority": "low"},
            )

    session = ProtocolRouter.Game.sessions.get(client_id)
    if session is None:
        ProtocolRouter.logger.warning(
            f"[game] no session for client {client_id}, drop message"
        )
        return

    command = message.get("command")
    data = message.get("data")
    game = message.get("game")

    if command == "startup":
        session.game_name = game

    elif command == "context":
        message = data.get("message", "")
        silent = data.get("silent", False)
        context_event = f"来自{game}的msg:{message}"
        with AGENT.context_lock:
            if not silent and TTS.player_idle.is_set() and AGENT.idle:
                # idle -> 触发 Main
                ProtocolRouter.event_bus.emit(
                    event_type="input",
                    data={
                        "type": "context",
                        "source": game,
                        "content": message,
                        "ephemeral_context": False,
                        "priority": "low",
                    }
                )
            elif silent:
                # 背景 -> realtime prompt
                try:
                    AGENT.unread_events.put_nowait(context_event)
                except queue.Full:
                    AGENT.unread_events.get_nowait()
                    AGENT.unread_events.task_done()
                    AGENT.unread_events.put_nowait(context_event)
            else:
                # 工具链中|正在说话 -> 实时注入 user input
                AGENT.pending_context.put_nowait((game, message))

        if message:
            MEMORY.add_memory(message, Agent.game_memory_id(game))

    elif command == "actions/register":
        for act in data.get("actions", []):
            session.registered_actions[act["name"]] = act

    elif command == "actions/unregister":
        for name in data.get("action_names", []):
            session.registered_actions.pop(name, None)

    elif command == "actions/force":
        query = data.get("query", "")
        action_names = data.get("action_names", [])
        state = data.get("state", "")
        priority = data.get("priority", "low")
        ephemeral_context = data.get("ephemeral_context", False)
        reply = "never" if data.get("silent", False) else "maybe"  

        session.forced_action_names = list(action_names)

        AGENT.interrupt()   # 中断 LLM
        ProtocolRouter.event_bus.emit(
            event_type="input",
            data={
                "type": "force_action",
                "source": game,
                "content": query,
                "state": state,
                "ephemeral_context": ephemeral_context,
                "session_id": session.client_id,
                "action_names": action_names,
                "reply": reply,
                "priority": priority
            }
        )  # 触发LLM

    elif command == "action/result":
        action_id = data.get("id")
        if not action_id:
            return
        future = session.pending_actions.pop(action_id, None)
        if future and not future.done():
            future.set_result(data)

    elif command == "speech/started":
        line_id = data.get("id")
        speaker = data.get("speaker")
        text = data.get("text")
        timeout = (data.get("expected_duration_ms") or 30000) / 1000.0
        reply = data.get("reply", "maybe")
        responder = data.get("responder")

        if line_id in session.ended_speech_ids:
            return

        with session.speech_lock:
            session.active_speech[line_id] = {
                "speaker": speaker, "text": text, "reply": reply
            }

        if text:
            MEMORY.add_memory(text, Agent.game_memory_id(game))


        threading.Timer(timeout, lambda line_id=line_id: _end_speech(line_id)).start()

    elif command == "speech/ended":
        _end_speech(data.get("id"))

def runtime_message_handler(client_id, message):
    event = message.get("event").split('/')
    data = message.get("data")
    meta = message.get("meta")

    if event[0] == "get":
        path = data.get("resource")

        def _get_result(resourse):
            ProtocolRouter.Runtime.emit(
                event="runtime/get_results",
                data={"resource": resourse}
            )

        if path == "prompts":
            with AGENT.context_lock:
                prompts = AGENT.current_messages
            _get_result(prompts)
        elif path == "system":
            process = psutil.Process(os.getpid())
            _get_result(textwrap.dedent(f"""\
                usage info: 
                    CPU: {process.cpu_percent(interval=1)}%
                    RAM: {process.memory_info().rss / 1024**2:.2f} MB
            """)
            )
        elif path == "games":
            _get_result("".join(
                f"- {session.game_name} (client_id: {client_id})\n"
                for client_id, session in ProtocolRouter.Game.sessions.items()
            ))
        elif path == "note":
            _get_result(MEMORY.note.read())
        else:
            _get_result(f"unknown resource: {path}")


if __name__ == '__main__':
    llm_queue = queue.Queue()

    try:
        CONFIG = ConfigManager()
        LOGGER = LogManager("system")
        
        OUTPUT = OutputManager()
        OUTPUT.register("stdout", enabled=True)
        OUTPUT.register("stderr", enabled=False, stream=sys.stderr)

        LLM = LLMClient()
        TTS = TTSClient(state_callback=emit_tts_state, audio_callback=forward_tts_to_voice)
        STT = STTClient(status_callback=write_stt_status)
        MEMORY = MemoryManager()
        PROMPT = PromptBuilder()

        EVENT_BUS = EventBus(LOGGER.logger)
        EVENT_BUS.on("input", EventHandlers.input_handler)
        EVENT_BUS.on("interrupt", EventHandlers.interrupt_handler)

        INTERRUPT = InterruptManager()
        ProtocolRouter.setup(
            config=CONFIG,
            logger=LOGGER.logger,
            event_bus=EVENT_BUS
        )
        ProtocolRouter.set_message_handler("game", game_message_handler)
        ProtocolRouter.set_message_handler("runtime", runtime_message_handler)
        ProtocolRouter.Voice.stt = STT

        threading.Thread(target=llm_worker, daemon=True).start()
        threading.Thread(target=tts_worker, daemon=True).start()

        AGENT = Agent()
        AGENT.builtin_tools.add("note")

        LOGGER.logger.info("初始化完成")
        threading.Event().wait()  # loop

    except KeyboardInterrupt:
        llm_queue.put(None)
        exit()
