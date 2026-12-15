import queue
import threading


class State:
    class Agent:
        def __init__(self):
            self.memory: str = "无相关记忆"
            self.idle: bool = True
            self.unread_events: queue.Queue
            self.context_lock = threading.Lock()

            self.pending_refeed = None

            # 以下的状态更新为当前轮次
            self.current_messages = None
            self.current_tasks = None
            self.has_called_tool = False
            self.turn_reply = "maybe"

    class Env:
        def __init__(self):
            self.is_speaking: bool = False
            self.input: dict = {
                "content": "",
                "source": "",
                "ephemeral_context": False,
                "timestamp": None
            }

    def __init__(self):
        self.agent = State.Agent()
        self.env = State.Env()
