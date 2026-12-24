from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


class ConversationMemory:
    """Stores recent user and assistant message turns for multi-turn context."""

    def __init__(self, max_turns: int = 10) -> None:
        self._max_turns = max_turns
        self._messages: list[BaseMessage] = []

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        """Record a user/assistant exchange and trim to the configured turn limit."""
        if self._max_turns <= 0:
            return

        self._messages.append(HumanMessage(content=user_message))
        self._messages.append(AIMessage(content=assistant_message))

        max_messages = self._max_turns * 2
        if len(self._messages) > max_messages:
            self._messages = self._messages[-max_messages:]

    def get_messages(self) -> list[BaseMessage]:
        """Return a copy of the stored conversation messages."""
        return list(self._messages)

    def clear(self) -> None:
        """Remove all stored conversation history."""
        self._messages.clear()
