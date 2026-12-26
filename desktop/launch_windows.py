"""Windowless Start menu entry point. Run with the checkout's pythonw.exe -I."""

import os
from pathlib import Path
import sys
import traceback


def pick_workspace():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        return filedialog.askdirectory(
            parent=root, mustexist=True,
            title="Inquiry Loop | Select a folder or cancel for Chat (Windows preview, no file tools)",
        )
    finally:
        root.destroy()


def launch():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    log = Path(os.environ["LOCALAPPDATA"]) / "Inquiry Loop" / "desktop.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    # pythonw has no standard streams. Configure them before importing Uvicorn.
    sys.stdout = sys.stderr = log.open("w", encoding="utf-8", buffering=1)
    try:
        from inquiry_loop.web.__main__ import main

        folder = pick_workspace()
        if folder:
            sys.argv.extend(["--workspace", folder])
        main(desktop=True)
    except (Exception, SystemExit) as exc:
        if isinstance(exc, SystemExit) and not exc.code:
            return
        traceback.print_exc()
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, f"Startup failed. See {log}", "Inquiry Loop", 0x10)
        raise


if __name__ == "__main__":
    launch()
