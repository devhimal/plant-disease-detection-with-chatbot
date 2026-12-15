"""PlantCare AI Assistant - chat processing with CNN detection context integration."""

from .conversation import Conversation
from .nvidia_client import NVIDIAClient, NVIDIAClientError
from .prompts import (WELCOME_MESSAGE, GENERAL_SUGGESTIONS, detection_context_text,
                      disease_suggestions, build_messages)


class PlantCareAssistant:
    """Agricultural assistant that combines NVIDIA NIM chat with CNN detection context.

    The CNN remains the authoritative disease classifier. The assistant only
    uses the CNN result as context; it never fabricates or overrides it.
    """

    def __init__(self, api_key=None, model=None, max_tokens=None, temperature=None):
        try:
            self.client = NVIDIAClient(api_key=api_key, model=model,
                                       max_tokens=max_tokens, temperature=temperature)
            self.available = True
        except NVIDIAClientError:
            self.client = None
            self.available = False
        self.conversation = Conversation()

    def welcome(self):
        """Return the welcome message and seed it into the conversation."""
        self.conversation.add("assistant", WELCOME_MESSAGE)
        return WELCOME_MESSAGE

    def suggestions_for(self, detection):
        """Suggested follow-up questions based on the latest detection."""
        if detection and detection.get("disease"):
            return disease_suggestions(detection["disease"])
        return list(GENERAL_SUGGESTIONS)

    def set_detection_context(self, detection):
        """Store the latest CNN detection as context for the conversation.

        This does not add a message to the visible history; it is injected as
        a system-context line on every subsequent request.
        """
        self.conversation.detection = detection

    def get_detection_context(self):
        return getattr(self.conversation, "detection", None)

    def clear(self):
        """Clear conversation history and detection context."""
        self.conversation.clear()
        if hasattr(self.conversation, "detection"):
            del self.conversation.detection

    def stream_response(self, user_message, image_data_url=None):
        """Stream an assistant response for the given user message.

        Yields text chunks. The caller is responsible for storing turns in
        self.conversation. On API failure, yields a single error message
        (never exposes the API key).
        """
        if not self.available:
            yield ("I'm sorry, the AI assistant is not configured. "
                   "Please set the NVIDIA_API_KEY environment variable "
                   "(see .env.example) to enable chat.")
            return

        detection = self.get_detection_context()
        messages = build_messages(detection, self.conversation.history(),
                                  user_message, image_data_url=image_data_url)

        try:
            for chunk in self.client.stream_chat(messages):
                yield chunk
        except NVIDIAClientError as exc:
            # Surface a user-friendly message without leaking credentials.
            yield f"I'm sorry, I couldn't reach the agricultural assistant right now. ({exc})"
        except Exception as exc:  # noqa: BLE001 - keep chat alive on unexpected errors
            yield ("I'm sorry, something went wrong while generating a response. "
                   "Please try again.")
