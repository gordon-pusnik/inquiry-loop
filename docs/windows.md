# Windows desktop handoff

**M5 is complete on Windows 11 x64. M1, M2b, M2c and the M3 live workspace check also passed. Live MoE Chat works over SSH. Additional M2a provider checks remain open.** The Windows user confirmed the source install, both tests, the visible desktop interface and the expected offline Chat reply on December 26, 2026. The M1 baseline is commit `de25868`.

The goal is the same workflow as on Fedora, Debian and macOS. The Windows PC owns the workspace, runs the Python backend and displays the Tauri window. The MacBook can serve inference over SSH. Only the inference endpoint needs forwarding. Run Codex directly in the Windows checkout to build and test locally.

## M1 — Desktop foundation, complete

- `desktop/install.ps1` builds the Rust window, installs the Python dependencies in `desktop\.venv` and creates a per-user Start menu shortcut.
- `desktop/launch_windows.py` runs under `pythonw.exe`, opens the native folder picker and starts the shared backend without a console window. Cancel the picker to continue without a folder.
- `inquiry_loop/desktop.py` reserves a loopback port and starts `desktop/target/release/inquiry-loop-window.exe` when the server is ready. The Tauri window uses WebView2. Closing it shuts down the backend. Launch via the shortcut because the window executable needs the backend port.
- M1 used temporary Chat. M2b enables saved conversations by default. M3 enables Code and skills. M5 adds optional Docker execution in Code.

### Verified baseline

These commands passed on the user's Windows 11 machine. Run them from the repository root in PowerShell. See [Windows prerequisites and installation](desktop.md#windows-11-x64-preview) for setup.

```powershell
.\desktop\install.ps1 -Offline
.\desktop\.venv\Scripts\python.exe -m unittest tests.test_windows_desktop
.\desktop\smoke-windows.ps1
```

The Python test uses a real server and a simulated window. The interactive smoke test opens the installed shortcut and checks the request log and shutdown after the user confirms the UI and reply. The expected reply is **Offline stub reply.** The earlier macOS regression run passed all 676 Python tests and both JavaScript checks. The full suite has yet to be validated on Windows.

Startup logs are replaced on each launch at `%LOCALAPPDATA%\Inquiry Loop\desktop.log`. Copy the log before relaunching if a test fails. The source install depends on its checkout. If moving from an extracted ZIP to a Git clone, run the installer from the new checkout to repoint the shortcut.

## M2 — Remote inference, dashboard and saved conversations

### First Windows test

**Remove the offline override.** The M1 shortcut created with `-Offline` passes `--llm stub`, which takes priority over `.env`. Close the app and run `.\desktop\install.ps1` without that flag. Repeat this after any later offline smoke test.

1. On the MacBook, start MoE on loopback port 8091. Run `python3 agent.py --dashboard --engine moe` there to watch server requests without opening a local chat session.
2. On Windows, open PowerShell and keep the following tunnel running. Substitute the Mac's SSH login and host. This connection goes **from Windows to the Mac**. No SSH server on Windows is needed.

   ```powershell
   ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18091:127.0.0.1:8091 user@macbook
   ```

3. Set these values in the Windows checkout's local `.env`. Use the forwarded port and retain any required API credentials locally. Never commit `.env`.

   ```dotenv
   DEFAULT_LLM=moe
   MOE_BASE_URL=http://127.0.0.1:18091/v1
   ```

4. Open Inquiry Loop from Start, check `/status` and send a distinctive prompt. Confirm a real response, a matching request on the Mac dashboard and updated readings in the desktop dashboard. Record any failure before changing the shared inference paths.

### M2a results on Windows 11 x64, December 26, 2026

- The installed shortcut launched without the stub override. The folder picker stayed hidden during automated launch. Dismissing it opened the desktop without a workspace. WebView2 requested the page and state. Through that running desktop's HTTP API, Qwen4 on the Mac returned `WINDOWS-LIVE`. The dashboard request count rose from 85 to 86 with 30 prompt tokens and 3 output tokens.
- A separate web session switched from stub to the active MoE model. Stopping and restarting a temporary loopback relay in front of the SSH tunnel allowed testing recovery without closing SSH. Chat succeeded again in the same session. The offline regression test below simulates a connection error and checks the error event and retry.
- Stop marked the turn interrupted after the remote call returned. The Mac finished generating and its cancellation counter stayed unchanged. The next prompt succeeded. See [Stop behavior](web.md).
- The user confirmed a live MoE reply in the Windows desktop Chat window. Visual confirmation of the dashboard and live Strata, OpenAI and Research provider checks remain pending.

Run the simulated connection test from the repository root with `.\desktop\.venv\Scripts\python.exe -m unittest tests.test_moe.MoeTests.test_windows_forwarded_chat_reconnect_and_dashboard`.

### M2b results on Windows 11 x64

The user confirmed that desktop save and resume work as expected. The native process test verified same-session exclusion, independent sessions and lock release after abrupt exit. The simulated window test exercised temporary Chat, saving, restarting, resuming and the original M2b restriction on Code checkpoints. Two real Tauri launches with a temporary database also passed. Through the desktop HTTP API, the Mac received a saved conversation about 17 blue and 6 green folders and answered 23 after resume. A separate code-word recall prompt failed despite the complete restored history appearing in the outgoing request.

Run `.\desktop\.venv\Scripts\python.exe -m unittest tests.test_sessions tests.test_windows_desktop` for offline coverage. Restart any desktop opened before M2b. Its temporary history cannot be recovered after closing. Reopen with the same workspace and use `/sessions` and `/resume ID` for saved conversations.

### M2c results on Windows 11 x64

Restart any CLI, web or desktop process launched before this change. In a second PowerShell window at the repository root, run one of these commands.

```powershell
# Watch running instances under this Windows account. Desktop appears as WEB.
.\desktop\.venv\Scripts\python.exe agent.py --dashboard

# Read the Mac engine directly through the tunnel, even with no Windows client open.
.\desktop\.venv\Scripts\python.exe agent.py --dashboard --engine moe --once

# Run offline transport and terminal tests.
.\desktop\.venv\Scripts\python.exe -m unittest tests.test_monitor tests.test_terminal_overview
```

Use Tab or n for the next instance, p for the previous one, Space to pause or resume, r to refresh and q to quit. Use `--json` for a single snapshot or `--pid PID` to select one process.

A separate dashboard process discovered a live Tauri session and an untraced CLI session together. PID filtering returned the saved desktop session prefix. Local and direct MoE queries agreed on Qwen4 and 98 requests. Native tests covered repeated polls, rejection of an incorrect token and cleanup after abrupt process exit. A Windows terminal exercise covered pause, refresh, resume and quit.

### Implementation and acceptance checks

- **M2a — Inference.** Validate MoE first, then Strata and OpenAI. Test Chat, Research with configured providers, model switching, cancellation, tunnel failure and recovery. Check the existing default selection in `inquiry_loop/startup.py` and the shared backends before adding Windows-specific logic.
- **M2b — Persistence, complete.** Windows uses a nonblocking byte-range lock per session. POSIX continues to use `flock`. The desktop and web app save sessions by default. Explicit `--no-trace` keeps the conversation temporary. M3 also supports resuming Code sessions with the original workspace selected.
- **M2c — Monitoring, complete.** Windows uses local named pipes with per-user discovery and native keyboard controls. macOS and Linux retain Unix sockets.

**Exit check:** From Start, send a real prompt to the Mac, watch the request, close the client, reopen it and resume the saved conversation. Confirm an offline launch still works.

## M3 — Local coding workspace

**Implemented and tested on Windows 11 x64.** Reopen the source install and choose a local project folder. Select Code or enter `/code`. Use `/status` to check the workspace and root `AGENTS.md`, and `/skills` to inspect available skills. Cancel the picker for Chat without a workspace. The Start menu shortcut needs no rebuild.

Windows uses the shared Code tools with native handles for local-drive paths. The tools reject reserved paths, device names, alternate data streams, hard-linked files, symlinks and junctions. Choose a local project without redirected parent directories. Read the file again after an external change. Line edits and exact text replacements preserve CRLF. Git for Windows must be on PATH outside the selected workspace. The Git allowlist supports status, log, diff and show. For a large diff, request a specific file with `git diff -- FILE`. See [M5](#m5--docker-development-tools) for compilation and testing.

**Native checks.** In a disposable Git repository, a live Tauri Code session used the Mac MoE engine to read and edit `greeting.py`. The reviewed diff changed only `return 'winter'` to `return 'summer'`. Byte comparison confirmed the original CRLF endings. Attempts to write through a parent path and an NTFS junction left the outside file unchanged. Additional tests covered Unicode, case aliases, session storage, stale writes and deletes, parent replacement, hard links, skill export and Git inspection. The simulated desktop test exercises Chat, Code, skill discovery, restart and resume.

```powershell
.\desktop\.venv\Scripts\python.exe -m unittest tests.test_windows_workspace tests.test_windows_desktop
```

**Remaining test limitation.** This PC denied creation of symbolic links with WinError 1314. Native junctions exercised the same reparse-point rejection, but the symlink-specific fixtures still need a Windows account with symlink creation privileges. The Windows model-cache tests belong to M4.

## M4 — Local inference

Support Windows llama.cpp executables, GGUF discovery, model downloads and cache locking. Check `inquiry_loop/backends/llama_eng.py` and `inquiry_loop/providers/cache_locks.py`. Test CPU first, then CUDA on compatible NVIDIA hardware. MLX remains on Apple silicon.

**Exit check:** Switch between a local GGUF and remote MoE without restarting. Verify dashboard readings, model unloading and child-process cleanup. Record CPU and GPU results separately.

## M5 — Docker development tools

**Complete.** On December 27, 2026, the user confirmed that the Windows 11 desktop can write, compile and run code with Docker Desktop and WSL2. M5 was completed ahead of M4 so the Windows client can build and test projects while the Mac handles inference.

1. Start Docker Desktop with the WSL2 backend and Linux containers. Check that `docker version` shows a Linux server. Make sure `docker.exe` is on the Windows PATH outside the selected project.
2. Build the local image from the Inquiry Loop checkout. This initial build needs network access.

   ```powershell
   docker build -f docker/development.Dockerfile -t inquiry-loop-dev:local .
   ```

3. Set `INQUIRY_DEV_IMAGE=inquiry-loop-dev:local` in the checkout's ignored `.env`. Keep the existing MoE settings and SSH tunnel. Reopen Inquiry Loop from Start, choose a local project and select **Code**. Check `/status` for **Enabled for Code (inquiry-loop-dev:local)**. Use `--no-dev-image` for one CLI or web launch without development tools.
4. Ask the agent to compile and test the project with `run_workspace`. Use Linux paths inside the container. Build outputs are Linux binaries and last only for the current request. Save source changes with `edit_lines` or `write_file`.

The runner connects to Docker Desktop's local Linux engine named pipe. It copies regular files into an offline, unprivileged container without mounting the host folder. Protected paths, session files, junctions, links and common build caches are excluded. See [development tool limits](cli.md#compile-and-run-workspace-code).

**Live results.** A Tauri session using the Mac MoE engine compiled a disposable C project, saw the missing semicolon, fixed the Windows source, recompiled and ran the program. It printed `M5-WINDOWS`. The CRLF source persisted, and the executable stayed in the container. Separate checks passed for Make, Python, C++, Rust/Cargo and Go. Cancellation removed the test container. The native Docker integration test also checked UID 65534, loopback-only networking, a Unicode path, excluded files and skill script input.

To repeat the integration test from PowerShell, set the test image for this shell. Without this variable, the live Docker test is skipped.

```powershell
$env:INQUIRY_TEST_DEV_IMAGE = "inquiry-loop-dev:local"
.\desktop\.venv\Scripts\python.exe -m unittest tests.test_development tests.test_windows_desktop
```

## M6 — Standalone distribution

Package the Tauri app, Python runtime and dependencies into a Windows installer. Move writable configuration, logs and sessions to per-user storage. Plan upgrades, signing, uninstall behavior and migration from the source install.

**Exit check:** On a clean Windows 11 x64 machine without Python, Rust or a checkout, install, launch, use remote Chat, upgrade and uninstall. Confirm user data is handled as documented.

## Working across milestones

Keep CLI, web and desktop behavior aligned where supported. Use shared implementations and narrow platform checks. Search for `paths.WINDOWS` and `windows_preview` to find M1 restrictions. Retire each restriction only as its replacement passes tests. Run the relevant Windows checks and existing regression tests, update documentation and record which results came from native Windows versus simulation.
