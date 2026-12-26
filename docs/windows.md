# Windows desktop handoff

**M1 is complete on Windows 11 x64. Start with M2, remote MoE Chat over SSH.** The Windows user confirmed the source install, both tests, the visible desktop interface and the expected offline Chat reply on December 26, 2026. The M1 baseline is commit `de25868`.

The goal is the same workflow as on Fedora, Debian and macOS. The Windows PC owns the workspace, runs the Python backend and displays the Tauri window. The MacBook can serve inference over SSH. Only the inference endpoint needs forwarding. Run Codex directly in the Windows checkout to build and test locally.

## M1 — Desktop foundation, complete

- `desktop/install.ps1` builds the Rust window, installs the Python dependencies in `desktop\.venv` and creates a per-user Start menu shortcut.
- `desktop/launch_windows.py` runs under `pythonw.exe`, opens the native folder picker and starts the shared backend without a console window. Cancel the picker to continue without a folder.
- `inquiry_loop/desktop.py` reserves a loopback port and starts `desktop/target/release/inquiry-loop-window.exe` when the server is ready. The Tauri window uses WebView2. Closing it shuts down the backend. Launch via the shortcut because the window executable needs the backend port.
- Chat is temporary. A selected folder appears in the status panel. Code, skills, Docker tools, saved conversations and local session monitoring remain disabled on Windows.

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

### Implementation and acceptance checks

- **M2a — Inference.** Validate MoE first, then Strata and OpenAI. Test Chat, Research with configured providers, model switching, cancellation, tunnel failure and recovery. Check the existing default selection in `inquiry_loop/startup.py` and the shared backends before adding Windows-specific logic.
- **M2b — Persistence.** Replace the POSIX-only session lock in `inquiry_loop/session_store.py` with a cross-platform implementation. Verify two processes cannot run the same session concurrently, independent sessions can run, and a crashed process releases its lock. Then remove the forced Windows `no_trace` setting in `inquiry_loop/web/__main__.py` while preserving explicit `--no-trace`. Update the temporary Chat notice and tests.
- **M2c — Monitoring.** Verify direct engine metrics separately from local session discovery. The latter currently skips publishing in `inquiry_loop/monitor.py` because it uses Unix sockets and user IDs. Add a Windows per-user transport and compatible terminal controls for local monitoring.

**Exit check:** From Start, send a real prompt to the Mac, watch the request, close the client, reopen it and resume the saved conversation. Confirm an offline launch still works.

## M3 — Local coding workspace

Port protected reads, inventory, edits, creation, deletion, Git operations, root `AGENTS.md` and skill discovery and management. Start with `workspace_files.py`, `line_edits.py`, `workspace_instructions.py` and `skills/` under `inquiry_loop/`. Account for drive letters, case-insensitive paths, CRLF, Unicode, junctions, symlinks and changes between reading and writing. Retain the existing protections against access outside the selected folder.

**Exit check:** Enable Code and skills in the shared controller and UI only after containment tests pass. Have the remote model edit a disposable Windows repository, review the local Git diff and confirm that attempted escapes leave outside files untouched.

## M4 — Local inference

Support Windows llama.cpp executables, GGUF discovery, model downloads and cache locking. Check `inquiry_loop/backends/llama_eng.py` and `inquiry_loop/providers/cache_locks.py`. Test CPU first, then CUDA on compatible NVIDIA hardware. MLX remains on Apple silicon.

**Exit check:** Switch between a local GGUF and remote MoE without restarting. Verify dashboard readings, model unloading and child-process cleanup. Record CPU and GPU results separately.

## M5 — Docker development tools

Adapt `inquiry_loop/development.py` for Docker Desktop with WSL2 and Linux containers. Test workspace copies, exclusions, permissions, offline execution, cancellation and cleanup before lifting the Windows development-image override. Linux container builds produce Linux binaries. Native Windows compilation is separate work.

**Exit check:** Ask the agent to edit, compile, test and fix a small project. Verify source edits persist on Windows, scratch artifacts stay isolated and cancellation leaves no running container.

## M6 — Standalone distribution

Package the Tauri app, Python runtime and dependencies into a Windows installer. Move writable configuration, logs and sessions to per-user storage. Plan upgrades, signing, uninstall behavior and migration from the source install.

**Exit check:** On a clean Windows 11 x64 machine without Python, Rust or a checkout, install, launch, use remote Chat, upgrade and uninstall. Confirm user data is handled as documented.

## Working across milestones

Keep CLI, web and desktop behavior aligned where supported. Use shared implementations and narrow platform checks. Search for `paths.WINDOWS` and `windows_preview` to find M1 restrictions. Retire each restriction only as its replacement passes tests. Run the relevant Windows checks and existing regression tests, update documentation and record which results came from native Windows versus simulation.
