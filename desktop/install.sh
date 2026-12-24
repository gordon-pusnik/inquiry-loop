#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
root="$PWD"
python3 -m venv desktop/.venv
desktop/.venv/bin/python -m pip install -r requirements-web.txt
cargo build --locked --release --manifest-path desktop/Cargo.toml
mkdir -p "$HOME/.local/bin" "$HOME/.local/share/applications"
launcher="$HOME/.local/bin/inquiry-loop-desktop"
# Keep the caller's working directory for relative --workspace paths.
{
    printf '#!/usr/bin/env bash\nexport PYTHONPATH=%q\n' "$root"
    cat <<'PICKER'
if [[ ${1:-} == --pick-workspace ]]; then
    shift
    if folder=$(zenity --file-selection --directory --title="Choose a Code workspace or cancel for Chat and Research"); then
        set -- --workspace "$folder" "$@"
    fi
fi
PICKER
    printf 'exec %q -P -m inquiry_loop.desktop "$@"\n' "$root/desktop/.venv/bin/python"
} > "$launcher"
chmod +x "$launcher"
cat > "$HOME/.local/share/applications/dev.inquiryloop.desktop.desktop" <<ENTRY
[Desktop Entry]
Type=Application
Name=Inquiry Loop
Exec="$launcher" --pick-workspace
Icon=$root/inquiry_loop/web/static/favicon.png
Categories=Development;
Terminal=false
ENTRY
