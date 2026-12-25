#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
root="$PWD"
platform=$(uname -s)
# cargo-platform 0.3.5 uses edition 2024 and requires Rust 1.97.
compatible_rust() {
    local version
    version=$("$1" --version 2>/dev/null) || return 1
    [[ $version =~ ^[^[:space:]]+[[:space:]]+([0-9]+)\.([0-9]+)\. ]] || return 1
    (( BASH_REMATCH[1] > 1 || (BASH_REMATCH[1] == 1 && BASH_REMATCH[2] >= 97) ))
}

cargo_cmd=(cargo)
if ! compatible_rust cargo || ! compatible_rust rustc; then
    if ! command -v rustup >/dev/null; then
        echo "Desktop requires Rust and Cargo 1.97 or newer. Install rustup or upgrade your toolchain." >&2
        exit 1
    fi
    toolchain=1.101.0
    echo "Using Rust $toolchain for the desktop build."
    if ! rustup run "$toolchain" cargo --version >/dev/null 2>&1; then
        rustup toolchain install "$toolchain" --profile minimal --no-self-update
    fi
    cargo_cmd=(rustup run "$toolchain" cargo)
fi

python=${PYTHON:-python3}
if [[ "$platform" == Darwin && -z "${PYTHON:-}" ]] && command -v python3.12 >/dev/null; then
    python=python3.12
fi
"$python" -c 'import sys; sys.exit("Set PYTHON to Python 3.11 or newer") if sys.version_info < (3, 11) else None'
"$python" -m venv desktop/.venv
desktop/.venv/bin/python -m pip install -r requirements-web.txt
"${cargo_cmd[@]}" build --locked --release --manifest-path desktop/Cargo.toml
mkdir -p "$HOME/.local/bin"
launcher="$HOME/.local/bin/inquiry-loop-desktop"
# Keep the caller's working directory for relative --workspace paths.
{
    printf '#!/usr/bin/env bash\nexport PYTHONPATH=%q\n' "$root"
    if [[ "$platform" != Darwin ]]; then
        cat <<'PICKER'
if [[ ${1:-} == --pick-workspace ]]; then
    shift
    if folder=$(zenity --file-selection --directory --title="Choose a Code workspace or cancel for Chat and Research"); then
        set -- --workspace "$folder" "$@"
    fi
fi
PICKER
    fi
    printf 'exec %q -P -m inquiry_loop.desktop "$@"\n' "$root/desktop/.venv/bin/python"
} > "$launcher"
chmod +x "$launcher"
if [[ "$platform" == Darwin ]]; then
    mkdir -p "$HOME/Applications" "$HOME/Library/Logs"
    app="$HOME/Applications/Inquiry Loop.app"
    osacompile -o "$app" desktop/launch.applescript
    # Keep the picker out of the Dock while allowing it to present dialogs.
    plutil -replace LSUIElement -bool true "$app/Contents/Info.plist"
    codesign --force --sign - "$app"
    touch "$app"
    echo "Installed $app"
    exit 0
fi
mkdir -p "$HOME/.local/share/applications"
cat > "$HOME/.local/share/applications/dev.inquiryloop.desktop.desktop" <<ENTRY
[Desktop Entry]
Type=Application
Name=Inquiry Loop
Exec="$launcher" --pick-workspace
Icon=$root/inquiry_loop/web/static/favicon.png
Categories=Development;
Terminal=false
ENTRY
