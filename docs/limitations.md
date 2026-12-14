# Known Limitations

## Image input by backend

In Code mode, [`read_file_image`](cli.md#general-agent) reads the file and returns metadata and encoded image bytes. The [browser preview](web.md#workflows) uses that result directly. A preview confirms that the tool read the file, not that the model saw it.

**Direct attachments** from the [CLI](cli.md#attach-an-image) or [browser](web.md#workflows) are user messages. OpenAI Responses accepts them through `supports_user_images`. OpenAI Chat Completions and llama.cpp use `supports_vision`. Strata accepts direct attachments when its model list advertises image input for the selected model or the model's exact ID is configured in `STRATA_VISION_MODELS`. The selected model and endpoint must support image input. MLX-LM remains text-only.

**Workspace image reads** use only the adapter’s `supports_vision` flag. The table describes what Inquiry Loop attempts to send after a tool call, not whether a particular model or API accepts or understands it.

| Adapter | What the agent sends after an image read |
| --- | --- |
| OpenAI Chat Completions | Image and metadata when the lowercased model ID contains `gpt-4`, `o1`, or `o3`; otherwise metadata only. This is a name check, not a capability probe. |
| llama.cpp | Image and metadata when the local server reports vision support. If detection fails, metadata only. |
| MLX-LM | Metadata only. Inquiry Loop does not integrate `mlx-vlm`. |
| Strata | Metadata only, even if the server hosts a vision model. |
| OpenAI Responses, AirLLM, offline stub | No vision flag; the agent defaults to metadata only. |

If the model receives only metadata, it can report dimensions or file size but cannot inspect the pixels. With a hosted vision backend, image bytes can leave your machine. Treat tool results and saved traces as sensitive even when the model receives only metadata.
