"""OpenAI backend; the agent owns tools and executes their calls."""

import os

from inquiry_loop.response_types import ModelResponse, ModelTokenLimitError, reasoning_usage
import time

from inquiry_loop.paths import ENV_FILE


def configured_openai_model(model=None):
    from dotenv import load_dotenv

    load_dotenv(ENV_FILE, override=False)
    return model or os.environ.get("AGENT_MODEL", "gpt-4o-mini")


def available_models(term):
    from openai import APIConnectionError, APIStatusError, OpenAI, OpenAIError

    configured_openai_model()  # Load the same environment as the inference adapters.
    term = term.casefold()
    try:
        with OpenAI() as client:
            return sorted({model.id for model in client.models.list() if term in model.id.casefold()})
    except APIStatusError as exc:
        raise ValueError(f"OpenAI rejected the model listing (HTTP {exc.status_code}). Check API project access.") from None
    except APIConnectionError:
        raise ValueError("Could not reach OpenAI to list models. Check the API endpoint and connectivity.") from None
    except OpenAIError:
        raise ValueError("Could not initialize the OpenAI model listing. Check the API credentials and endpoint.") from None


def create_completion(create, **options):
    """Normalize only explicit context errors shared by both OpenAI APIs."""
    try:
        return create(**options)
    except Exception as exc:
        if getattr(exc, "code", None) != "context_length_exceeded":
            raise
        raise ModelTokenLimitError(
            "OpenAI context window exceeded. Shorten the prompt or conversation.", cause="context",
            max_tokens=options.get("max_completion_tokens", options.get("max_tokens"))) from None


class OpenAIModel:
    # Models that support vision (multimodal input with images)
    VISION_MODELS = {
        "gpt-4o", "gpt-4o-mini", "gpt-4-vision-preview", "gpt-4-turbo", "gpt-4-turbo-vision",
        "gpt-4.1", "gpt-4.1-mini", "o1", "o1-mini", "o3", "o3-mini"
    }
    
    def __init__(self, *, tool_schemas, model=None):
        from openai import OpenAI

        self.model = configured_openai_model(model)
        self.tool_schemas = tool_schemas
        self.client = OpenAI()
        self.recovery_timeout = getattr(getattr(self.client, "timeout", None), "read", None)
        
        # Detect vision support based on model name
        self.supports_vision = any(
            model_prefix in self.model.lower() 
            for model_prefix in ("gpt-4", "o1", "o3")
        )

    def respond(self, messages, *, allow_tools=True, retry_timeout=None, output_limit=None, **completion_options):
        if output_limit is not None:
            completion_options["max_completion_tokens"] = output_limit
        if retry_timeout is not None:
            completion_options["timeout"] = retry_timeout
        self.last_stats = {}
        started = time.perf_counter()
        tools = ({"tools": self.tool_schemas, "tool_choice": "auto", "parallel_tool_calls": False}
                 if allow_tools and self.tool_schemas else {})
        response = create_completion(self.client.chat.completions.create,
            model=self.model, messages=messages, **tools, **completion_options,
        )
        finish = getattr(response.choices[0], 'finish_reason', None)
        if finish == 'length':
            message = getattr(response.choices[0], "message", None)
            if getattr(message, "refusal", None):
                raise ValueError("The model refused the request. No tool was executed.")
            usage = getattr(response, "usage", None)
            raise ModelTokenLimitError(
                "OpenAI reached its context or output-token limit. Partial output was discarded.",
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
                max_tokens=completion_options.get("max_completion_tokens", completion_options.get("max_tokens")),
                text=getattr(message, "content", None), length_stop=True, **reasoning_usage(usage),
                has_tools=getattr(message, "tool_calls", None) or getattr(message, "function_call", None))
        if finish not in (None, 'stop', 'tool_calls'):
            raise ValueError(f'OpenAI did not complete normally (finish_reason={finish!r}).')
        message = response.choices[0].message
        self.last_stats = {
            **reasoning_usage(getattr(response, "usage", None)),
            "prompt_tokens": getattr(getattr(response, "usage", None), "prompt_tokens", None),
            "generation_tokens": getattr(getattr(response, "usage", None), "completion_tokens", None),
            "generation_seconds": time.perf_counter() - started,
            "speed_kind": "request",
        }
        return ModelResponse.from_parts(list(message.tool_calls or []), message.content or "",
                                        self.last_stats, finish)

    def respond_stream(self, messages, *, allow_tools=False, retry_timeout=None, **completion_options):
        """Stream one tool-free benchmark completion and retain request metrics."""
        started = time.perf_counter()
        self.last_stats = {}
        if retry_timeout is not None:
            completion_options["timeout"] = retry_timeout
        if allow_tools or self.tool_schemas or completion_options.get("tools") or completion_options.get("functions"):
            raise ValueError("OpenAI benchmark streaming does not support tools.")
        if completion_options.get("n") not in (None, 1):
            raise ValueError("OpenAI benchmark streaming requires a single completion.")
        completion_options["stream"] = True
        completion_options["stream_options"] = {
            **(completion_options.get("stream_options") or {}), "include_usage": True,
        }

        stats = self.last_stats = {
            "requested_model": self.model,
            "resolved_model": None,
            "system_fingerprint": None,
            "prompt_tokens": None,
            "generation_tokens": None,
            "cached_prompt_tokens": None,
            "ttft_seconds": None,
            "finish_reason": None,
            "speed_kind": "request",
        }
        parts = []
        saw_tool_delta = False
        stream = None
        try:
            stream = create_completion(self.client.chat.completions.create,
                model=self.model, messages=messages, **completion_options,
            )
            for chunk in stream:
                for choice in chunk.choices:
                    delta = getattr(choice, "delta", None)
                    content = getattr(delta, "content", None)
                    if content is not None:
                        if stats["ttft_seconds"] is None and content.strip():
                            stats["ttft_seconds"] = time.perf_counter() - started
                        parts.append(content)
                    if getattr(delta, "tool_calls", None) or getattr(delta, "function_call", None) is not None:
                        saw_tool_delta = True
                    finish = getattr(choice, "finish_reason", None)
                    if finish is not None:
                        stats["finish_reason"] = finish

                for key, attr in (("resolved_model", "model"), ("system_fingerprint", "system_fingerprint")):
                    if value := getattr(chunk, attr, None):
                        stats[key] = value
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    stats.update(reasoning_usage(usage))
                    details = getattr(usage, "prompt_tokens_details", None)
                    for key, count in (
                        ("prompt_tokens", getattr(usage, "prompt_tokens", None)),
                        ("generation_tokens", getattr(usage, "completion_tokens", None)),
                        ("cached_prompt_tokens", getattr(details, "cached_tokens", None)),
                    ):
                        if type(count) is int and count >= 0:
                            stats[key] = count
        finally:
            elapsed = stats["generation_seconds"] = time.perf_counter() - started
            tokens = stats["generation_tokens"]
            stats["generation_tps"] = tokens / elapsed if tokens is not None and elapsed > 0 else None
            if stream is not None:
                stream.close()

        # Finish and tool deltas may precede the usage-only chunk.
        finish = stats["finish_reason"]
        if finish == "length":
            raise ModelTokenLimitError(
                "OpenAI reached its context or output-token limit. Partial streamed output was discarded.",
                prompt_tokens=stats["prompt_tokens"], completion_tokens=stats["generation_tokens"],
                max_tokens=completion_options.get("max_completion_tokens", completion_options.get("max_tokens")),
                text="".join(parts), has_tools=saw_tool_delta, length_stop=True, **reasoning_usage(stats))
        if saw_tool_delta or finish in ("tool_calls", "function_call"):
            raise ValueError("OpenAI returned a tool call in a tool-free benchmark stream.")
        if finish != "stop":
            raise ValueError(f"OpenAI stream did not complete normally (finish_reason={finish!r}).")
        return ModelResponse.from_parts([], "".join(parts), stats, finish)

    def close(self):
        self.client.close()
