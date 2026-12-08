import threading
import asyncio
import json
import os

from ..common.config import ConfigManager   #配置管理器
from airis_sdk import AirisClient, Action

class NoteManager:
    def __init__(self):
        self.config = ConfigManager()
        self.websocket_url = self.config.get_json("system.websocket_url")
        self.max_char = int(self.config.get_json("memory.note.max_char", 128))
        self.file_path = self.config.get_path("memory.note.path")
        threading.Thread(
            target=lambda: asyncio.run(self._init()),
            daemon=True
        ).start()

    async def _init(self):
        os.makedirs(self.file_path, exist_ok=True)
        client = AirisClient()
        await client.connect(f"{self.websocket_url}/game")
        await client.startup("note")

        await client.register_actions([
            Action(
                name="take_note",
                description=(
                    "将笔记写入持久笔记存储。默认追加；"
                    "只有需要替换整份笔记时才指定 overwrite。"
                ),
                schema={
                    "type": "object",
                    "properties": {
                        "message": {
                            "type": "string",
                            "description": "需要记入笔记的内容",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["append", "overwrite", "remove"],
                            "default": "append",
                            "description": "append=追加, overwrite=整份覆盖, remove=删除包含 message 的行",
                        },
                    },
                    "required": ["message"],
                },
            )
        ])

        async def on_action(payload):
            action_name = payload.get("name")
            action_id = payload.get("id")
            data = json.loads(payload.get("data"))

            if action_name == "take_note":
                try:
                    content = data.get("message", data.get("content"))
                    mode = data.get("mode", "append")

                    if mode not in ("append", "overwrite", "remove"):
                        await client.send_action_result(
                            action_id, False,
                            'error: "mode" 只支持 "append" / "overwrite" / "remove"'
                        )
                    elif not isinstance(content, str):
                        await client.send_action_result(
                            action_id, False, 'error: "content" 必须是字符串'
                        )
                    elif mode == "remove":
                        lines = self.read().splitlines()
                        kept = [line for line in lines if content not in line]
                        removed = len(lines) - len(kept)
                        with open(os.path.join(self.file_path, "note.txt"), "w", encoding="utf-8") as f:
                            if kept:
                                f.write("\n".join(kept) + "\n")
                        await client.send_action_result(action_id, True, f"removed {removed} line(s)")
                    else:
                        existing_content = self.read() if mode == "append" else ""
                        updated_content = existing_content + content + "\n"
                        content_length = len(updated_content)
                        if content_length > self.max_char:
                            await client.send_action_result(
                                action_id,
                                False,
                                f"error: 内容超过最大长度限制 ({self.max_char} 字符, 尝试减少字数或者选择覆盖)"
                            )
                            return

                        with open(
                                os.path.join(self.file_path, "note.txt"),
                                "a" if mode == "append" else "w",
                                encoding="utf-8"
                        ) as f:
                            f.write(content + "\n")

                        await client.send_action_result(action_id, True, "write success")
                except Exception as e:
                    await client.send_action_result(action_id, False, f"error: {e}")

        client.on_action(on_action)
        await asyncio.Event().wait()
        await client.disconnect()

    def read(self):
        path = os.path.join(self.file_path, "note.txt")
        if not os.path.exists(path):
            return ""
        with open(path, "r", encoding="utf-8") as f:
            return f.read()