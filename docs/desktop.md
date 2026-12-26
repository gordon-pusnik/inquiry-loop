# Inquiry Loop desktop on macOS and Fedora

The Rust/Tauri window displays the [web interface](web.md) served by a Python process on this computer. Each launch reserves a loopback port. Closing the window shuts down that server. The desktop uses the checkout's `.env` and the web session database by default. Use `--no-trace` or a separate `--db PATH` if desired.

## Rust toolchain

The locked dependencies require Rust and Cargo 1.97 or newer. Older Cargo versions may report a failed download of `cargo-platform v0.3.5` when they cannot parse its manifest. On macOS and Fedora, `./desktop/install.sh` checks both versions before installing Python dependencies. If either is too old, the installer uses rustup to install a minimal Rust 1.101.0 toolchain once and selects it for this build. Existing defaults stay unchanged. Without rustup, install a compatible Rust and Cargo first.

## Install on a Mac

Use a trusted checkout on each Mac, Xcode Command Line Tools, current stable Rust with Cargo, and Python 3.11 or newer. The installer prefers Python 3.12 on macOS when available. Set `PYTHON` to override it. Run from the repository root as your regular user.

```bash
./desktop/install.sh
open "$HOME/Applications/Inquiry Loop.app"
```

In Finder, use **Go → Home → Applications**. Choose a folder on this Mac for Code mode, or cancel for Chat and Research. The folder picker runs without a Dock icon. The green Tauri window icon appears when the client opens. Check `~/Library/Logs/Inquiry Loop.log` if the window does not appear. The launcher is built locally and depends on the checkout. It is not a portable or notarized distribution.

- **Same Mac as the inference server** — Leave the server running. For the default MoE address, set `MOE_BASE_URL=http://127.0.0.1:8091/v1` in this checkout's `.env`.
- **Another Mac** — Follow the [SSH instructions](#remote-inference-with-local-edits) below on the client Mac. For Finder launches set `MOE_BASE_URL=http://127.0.0.1:18091/v1` on that Mac and keep the tunnel open.
- **Local MLX** — On Apple silicon you can also select MLX directly without a separate inference server.

Use `python3 agent.py --dashboard --engine moe` on the inference Mac to [monitor shared requests](cli.md#standalone-terminal-dashboard).

## Install on Fedora

Use a trusted checkout, Python 3.11 or newer, and current stable Rust with Cargo. Install the [Tauri build dependencies](https://v2.tauri.app/start/prerequisites/) and Zenity for folder selection. Run the installer as your regular user from the repository root.

```bash
sudo dnf install gcc gcc-c++ make pkgconf-pkg-config python3 python3-pip zenity \
  webkit2gtk4.1-devel openssl-devel curl wget file libappindicator-gtk3-devel \
  librsvg2-devel libxdo-devel
./desktop/install.sh
```

## Using either client

Keep the checkout in place. The installer creates a virtual environment and release build under `desktop/`, a launcher in `~/.local/bin`, and a menu entry in `~/.local/share/applications`. Rerun it after updates.

Open **Inquiry Loop** from Applications. Choose a local folder for Code or cancel to launch without a workspace. MoE is the default. Use `DEFAULT_LLM=stub` in `.env` for offline testing. Select a model in **Model library**, then enter `/code` to work on files. To see startup errors or choose a backend directly, use the terminal.

```bash
client="$HOME/.local/bin/inquiry-loop-desktop"
"$client" --workspace . --llm llama --model-path ~/models/model.gguf
"$client" --workspace . --llm moe --base-url http://127.0.0.1:8091/v1
"$client" --workspace . --llm strata --base-url http://127.0.0.1:8080/v1
"$client" --workspace . --llm openai
```

Run one command at a time. Install llama.cpp separately for GGUFs. MoE and Strata require running servers. Set `MOE_BASE_URL`, `STRATA_BASE_URL`, or `OPENAI_API_KEY` in the checkout's `.env` for menu launches. See [engine setup](cli.md) for model IDs and authentication. MLX requires Apple silicon.

## Remote inference with local edits

For launches from the desktop menu or Finder, save these settings in the client checkout’s `.env` and restart the app after starting the tunnel. Use your actual local forwarding port.

```dotenv
DEFAULT_LLM=moe
MOE_BASE_URL=http://127.0.0.1:18091/v1
```

The launcher reads the settings on each start. Remove any manually added `--llm` from the desktop shortcut if you want `.env` to control the backend. An exported `DEFAULT_LLM` also takes precedence over the file.

On the client Mac or Linux machine, forward just the inference service. For MoE listening on port 8091 on the remote host, leave this running in a separate terminal.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18091:127.0.0.1:8091 user@inference-host
```

From the local project directory, run

```bash
~/.local/bin/inquiry-loop-desktop --workspace "$PWD" --llm moe \
  --base-url http://127.0.0.1:18091/v1
```

For Strata, forward its listening port and select `--llm strata`. You can also supply a reachable trusted HTTPS endpoint directly. The client does not manage the tunnel. Stop SSH with Ctrl+C when done.

Check `/status`, switch to `/code`, ask for a small edit, and review it with `git diff` on the client. File operations run locally with your permissions. The inference host can receive prompts, file contents, and other tool results. Use only trusted models and endpoints.
