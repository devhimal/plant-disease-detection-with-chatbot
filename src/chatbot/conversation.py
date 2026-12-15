"""Conversation history and session context management for the chatbot."""

import time


class Message:
    """A single chat message."""

    def __init__(self, role, content):
        self.role = role
        self.content = content
        self.timestamp = time.time()

    def to_dict(self):
        return {"role": self.role, "content": self.content}


class Conversation:
    """In-memory conversation history for a single active session."""

    def __init__(self, max_turns=20):
        self.messages = []
        self.max_turns = max_turns  # max number of user+assistant turns to retain
        self.welcome_sent = False

    def add(self, role, content):
        self.messages.append(Message(role, content))
        self._trim()

    def _trim(self):
        while len(self.messages) > self.max_turns * 2:
            self.messages.pop(0)

    def history(self):
        """Return history as list of dicts (role, content), excluding system."""
        return [m.to_dict() for m in self.messages]

    def clear(self):
        self.messages = []

    def last_user_message(self):
        for m in reversed(self.messages):
            if m.role == "user":
                return m.content
        return None

    def last_assistant_message(self):
        for m in reversed(self.messages):
            if m.role == "assistant":
                return m.content
        return None
