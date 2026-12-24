"""On-demand local worker preview shared by the CLI and browser."""

import argparse
from datetime import datetime
from http.client import HTTPConnection, HTTPException
import json
import os


def status_rows():
    """Only display validated aggregate fields, even for a misconfigured port."""
    offline = {"Worker": "Unavailable", "Runtime": "Unknown",
               "Active requests": "Unknown", "Last probe (UTC)": "Unknown"}
    try:
        port = int(os.environ.get("INQUIRY_WORKER_PORT", "8790"))
        if not 1 <= port <= 65535:
            return offline
        connection = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            connection.request("GET", "/status")
            with connection.getresponse() as response:
                if response.status != 200:
                    return offline
                body = response.read(4097)
        finally:
            connection.close()
        if len(body) > 4096:
            return offline
        data = json.loads(body)
        state, active, stamp = data["state"], data["active"], data["observed_at"]
        if state not in ("ready", "loading", "unknown", "timeout", "unavailable"):
            return offline
        if active is not None and (state != "ready" or type(active) is not int or not 0 <= active <= 2147483647):
            return offline
        if not isinstance(stamp, str) or not stamp.endswith("Z"):
            return offline
        observed = datetime.fromisoformat(stamp[:-1])
        if observed.tzinfo is not None:
            return offline
        return {"Worker": "Online", "Runtime": state.capitalize(),
                "Active requests": "Unknown" if active is None else str(active),
                "Last probe (UTC)": observed.strftime("%Y-%m-%d %H:%M:%S")}
    except (OSError, HTTPException, ValueError, TypeError, KeyError, RecursionError, OverflowError):
        return offline


def main(argv):
    argparse.ArgumentParser(prog="agent.py --worker-status",
                            description="Check the optional local Go worker once.").parse_args(argv)
    rows = status_rows()
    for label, value in rows.items():
        print(f"{label:<19} {value}")
    return 0 if rows["Worker"] == "Online" else 1
