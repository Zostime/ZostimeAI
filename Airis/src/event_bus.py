from typing import Any
import threading
import queue

class EventBus:
    def __init__(self, logger):
        self.logger = logger
        self._event_queue = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()
        self._handlers = {}
        self._lock = threading.Lock()

    def on(self, event_type: str, handler) -> None:
        with self._lock:
            if event_type not in self._handlers:
                self._handlers[event_type] = []
            self._handlers[event_type].append(handler)

    def emit(self,
             event_type: str,
             data: Any = None
             ) -> None:
        event = {
            "type": event_type,
            "data": data
        }
        self._event_queue.put(event)

    def _loop(self):
        while True:
            event = self._event_queue.get()
            if event is None:
                break

            with self._lock:
                handlers = list(self._handlers.get(event["type"], [])) + \
                           list(self._handlers.get("*", []))

            for handler in handlers:
                try:
                    handler(event)
                except Exception as e:
                    self.logger.error(f"[Event Error] {event['type']} -> {e}")
