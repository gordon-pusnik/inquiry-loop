"""Check launcher generation without installing dependencies or opening a GUI."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class DesktopInstallTests(unittest.TestCase):
    def test_launchers_preserve_workspace_paths(self):
        for platform in ("Darwin", "Linux"):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp).resolve()
                root = home / "source tree"
                desktop = root / "desktop"
                tools = desktop / ".venv/bin"
                tools.mkdir(parents=True)
                shutil.copy(Path(__file__).resolve().parents[1] / "desktop/install.sh", desktop)

                def stub(name, body):
                    script = tools / name
                    script.write_text("#!/bin/bash\n" + body + "\n")
                    script.chmod(0o755)

                stub("uname", f"echo {platform}")
                mac = platform == "Darwin"
                version = "1.75.0" if mac else "1.97.0"
                stub("cargo", f'echo cargo {version}')
                stub("rustc", f'echo rustc {version}')
                stub("rustup", """echo "$*" >> "$HOME/rustup.log"
if [[ $1 == toolchain ]]; then touch "$HOME/ready"; fi
test -f "$HOME/ready"
""")
                stub("python", """if [[ $1 == -P ]]; then printf '%s\\n' "$PYTHONPATH" "$@"; fi""")
                stub("osacompile", 'mkdir -p "$2"')
                stub("plutil", 'echo "$*" > "$HOME/bundle.log"')
                stub("codesign", 'echo "$*" >> "$HOME/bundle.log"')
                stub("zenity", 'echo "/tmp/my project"')
                env = dict(os.environ, HOME=str(home), PYTHON=str(tools / "python"),
                           PATH=f"{tools}:{os.environ['PATH']}")
                subprocess.run(["bash", desktop / "install.sh"], env=env, check=True, capture_output=True)
                log = home / "rustup.log"
                if mac:
                    app = home / "Applications/Inquiry Loop.app"
                    self.assertEqual((home / "bundle.log").read_text().splitlines(), [
                        f"-replace LSUIElement -bool true {app}/Contents/Info.plist",
                        f"--force --sign - {app}",
                    ])
                    commands = log.read_text().splitlines()
                    self.assertIn("toolchain install 1.101.0 --profile minimal --no-self-update", commands)
                    self.assertTrue(commands[-1].startswith("run 1.101.0 cargo build --locked"))
                else:
                    self.assertFalse(log.exists())
                self.assertEqual((home / "Applications/Inquiry Loop.app").exists(), mac)
                self.assertEqual((home / ".local/share/applications").exists(), not mac)
                args = ["--workspace", "/tmp/my project"] if mac else ["--pick-workspace"]
                output = subprocess.check_output([home / ".local/bin/inquiry-loop-desktop", *args],
                                                 env=env, text=True)
                self.assertEqual(output.splitlines(), [str(root), "-P", "-m", "inquiry_loop.desktop",
                                                       "--workspace", "/tmp/my project"])
