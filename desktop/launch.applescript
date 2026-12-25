on run
    set homeDir to POSIX path of (path to home folder)
    set launcher to homeDir & ".local/bin/inquiry-loop-desktop"
    set logFile to homeDir & "Library/Logs/Inquiry Loop.log"
    set workspaceArgs to ""
    try
        activate
        set workspace to choose folder with prompt "Choose a local Code workspace, or cancel for Chat and Research"
        set workspaceArgs to " --workspace " & quoted form of (POSIX path of workspace)
    on error number -128
        set workspaceArgs to ""
    end try
    -- Detach so the Tauri window owns the UI and the applet can exit.
    do shell script "test -x " & quoted form of launcher & " || exit 1; export PATH=/opt/homebrew/bin:/usr/local/bin:$PATH; umask 077; nohup " & quoted form of launcher & workspaceArgs & " </dev/null >" & quoted form of logFile & " 2>&1 &"
end run
