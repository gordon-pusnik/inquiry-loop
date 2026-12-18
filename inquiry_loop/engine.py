"""Shared model construction and text chat for non-agent callers."""

from inquiry_loop.response_types import ModelResponse, RunContext


def create_model(llm: str = "openai", *, stub: bool = False, model_path=None,
                 base_url=None, model=None, tool_schemas=None):
    """Load only the selected backend. Tools require explicit schemas."""
    schemas = [] if tool_schemas is None else tool_schemas
    if stub:
        from inquiry_loop.backends.stub_eng import StubModel

        return StubModel()
    if llm == "openai":
        from inquiry_loop.backends.openai_eng import OpenAIModel, configured_openai_model
        from inquiry_loop.backends.openai_responses_eng import OpenAIResponsesModel, uses_responses

        selected = configured_openai_model(model)
        if uses_responses(selected):
            return OpenAIResponsesModel(tool_schemas=schemas, model=selected)
        options = {} if model is None else {"model": model}
        return OpenAIModel(tool_schemas=schemas, **options)
    if llm == "airllm":
        from inquiry_loop.backends.airllm_eng import AirLLMModel

        return AirLLMModel(tool_schemas=schemas, model_path=model_path)
    if llm == "moe":
        from inquiry_loop.backends.moe_eng import MoeModel

        return MoeModel(tool_schemas=schemas, base_url=base_url, model=model)
    if llm == "strata":
        from inquiry_loop.backends.strata_eng import StrataModel

        return StrataModel(tool_schemas=schemas, base_url=base_url, model=model)
    if llm == "mlx":
        from inquiry_loop.backends.mlx_eng import MLXModel

        return MLXModel(tool_schemas=schemas, model=model, model_path=model_path)
    if llm == "llama":
        from inquiry_loop.backends.llama_eng import LlamaModel

        return LlamaModel(tool_schemas=schemas, model_path=model_path)
    raise ValueError(f"Unknown LLM backend: {llm}")


def chat(messages: list[dict[str, str]], model, *, context=None, metrics=None, retry_allowed=True) -> ModelResponse:
    """Run one text completion. The caller owns history, limits, and model lifetime."""
    if not messages:
        raise ValueError("Chat requires at least one message.")
    prompt = []
    for message in messages:
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError("Chat messages require a system, user, or assistant role and text content.")
        if "tool_calls" in message or "function_call" in message:
            raise ValueError("Chat messages cannot contain tool or function calls.")
        entry = {"role": role, "content": content}
        if context is not None and role == 'user' and message.get('image'):
            entry['image'] = message['image']
        prompt.append(entry)
    if prompt[-1]["role"] != "user" or not prompt[-1]["content"].strip():
        raise ValueError("Chat must end with a nonempty user message.")

    context = context if context is not None else RunContext()
    request = context.model_messages(model, prompt)
    raw_response = context.respond(model, request, metrics=metrics, retry_allowed=retry_allowed, allow_tools=False,
                                   answer_mode="chat")
    response = ModelResponse.coerce(raw_response, getattr(model, "last_stats", None))
    if response.tool_calls or response.finish_reason in ("tool_calls", "function_call"):
        raise ValueError("Chat received an unexpected tool call.")
    if not response.text.strip():
        raise ValueError("Chat received an empty response.")
    context.record_replay_items(messages, response)
    return response
