"""The OpenAI chat completions format: the part of it the gateway supports.

Text messages only (system, user, assistant), non-streaming. Unknown request fields are
ignored, so OpenAI clients that send extra options still work.
"""

import time
import uuid
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Message(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = "auto"
    messages: list[Message] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False

    @model_validator(mode="after")
    def _has_conversation(self):
        if all(m.role == "system" for m in self.messages):
            raise ValueError("messages needs at least one user or assistant message")
        return self

    def params(self) -> dict:
        """Generation parameters that were set, in one shape for every provider."""
        stop = [self.stop] if isinstance(self.stop, str) else self.stop
        params = {"temperature": self.temperature, "top_p": self.top_p,
                  "max_tokens": self.max_completion_tokens or self.max_tokens,
                  "stop": stop, "seed": self.seed}
        return {k: v for k, v in params.items() if v is not None}

    def user_text(self) -> str:
        return "\n".join(m.content for m in self.messages if m.role == "user")


@dataclass
class Completion:
    """One model answer, provider-neutral."""
    text: str
    finish_reason: str  # stop | length | content_filter
    tokens_in: int
    tokens_out: int  # includes thinking tokens: they are billed as output


def to_openai_response(completion: Completion, model: str) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": completion.text},
            "finish_reason": completion.finish_reason,
        }],
        "usage": {
            "prompt_tokens": completion.tokens_in,
            "completion_tokens": completion.tokens_out,
            "total_tokens": completion.tokens_in + completion.tokens_out,
        },
    }
