# Inquiry Loop desktop on Fedora

The Rust/Tauri window displays the [web interface](web.md) served by a Python process on this computer. Each launch reserves a loopback port. Closing the window shuts down that server. The desktop uses the checkout's `.env` and the web session database by default. Use `--no-trace` or a separate `--db PATH` if desired.

## Install from source

Use a trusted checkout, Python 3.11 or newer, and current stable Rust with Cargo. Install the [Tauri build dependencies](https://v2.tauri.app/start/prerequisites/) and Zenity for folder selection. Run the installer as your regular user from the repository root.

```bash
sudo dnf install gcc gcc-c++ make pkgconf-pkg-config python3 python3-pip zenity \
  webkit2gtk4.1-devel openssl-devel curl wget file libappindicator-gtk3-devel \
  librsvg2-devel libxdo-devel
./desktop/install.sh
```

Keep the checkout in place. The installer creates a virtual environment and release build under `desktop/`, a launcher in `~/.local/bin`, and a menu entry in `~/.local/share/applications`. Rerun it after updates.

Open **Inquiry Loop** from Applications. Choose a local folder for Code or cancel to launch without a workspace. The default stub needs no credentials. Select a model in **Model library**, then enter `/code` to work on files. To see startup errors or choose a backend directly, use the terminal.

```bash
client="$HOME/.local/bin/inquiry-loop-desktop"
"$client" --workspace . --llm llama --model-path ~/models/model.gguf
"$client" --workspace . --llm moe --base-url http://127.0.0.1:8091/v1
"$client" --workspace . --llm strata --base-url http://127.0.0.1:8080/v1
"$client" --workspace . --llm openai
```

Run one command at a time. Install llama.cpp separately for GGUFs. MoE and Strata require running servers. Set `MOE_BASE_URL`, `STRATA_BASE_URL`, or `OPENAI_API_KEY` in the checkout's `.env` for menu launches. See [engine setup](cli.md) for model IDs and authentication. MLX requires Apple silicon.

## Remote inference with local edits

On Fedora, forward just the inference service. For MoE listening on port 8091 on the remote host, leave this running in a separate terminal.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18091:127.0.0.1:8091 user@inference-host
```

From the Fedora project directory, run

```bash
~/.local/bin/inquiry-loop-desktop --workspace "$PWD" --llm moe \
  --base-url http://127.0.0.1:18091/v1
```

For Strata, forward its listening port and select `--llm strata`. You can also supply a reachable trusted HTTPS endpoint directly. The client does not manage the tunnel. Stop SSH with Ctrl+C when done.

Check `/status`, switch to `/code`, ask for a small edit, and review it with `git diff` on Fedora. File operations run locally with your permissions. The inference host can receive prompts, file contents, and other tool results. Use only trusted models and endpoints.
