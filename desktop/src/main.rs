#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use tauri::{WebviewUrl, WebviewWindowBuilder};

fn open_link(url: &tauri::Url, launch: impl FnOnce(&str)) {
    if matches!(url.scheme(), "http" | "https") && url.has_host() {
        launch(url.as_str());
    }
}

fn launch_browser(url: &str) {
    use std::process::Command;

    #[cfg(target_os = "macos")]
    {
        if Command::new("/usr/bin/open")
            .args(["-a", "Google Chrome", url])
            .status()
            .is_ok_and(|status| status.success())
        {
            return;
        }
    }

    #[cfg(target_os = "macos")]
    let opener = "/usr/bin/open";
    #[cfg(target_os = "linux")]
    let opener = "xdg-open";
    #[cfg(target_os = "windows")]
    let opener = "explorer.exe";
    if let Err(error) = Command::new(opener).arg(url).status() {
        eprintln!("Could not launch browser: {error}");
    }
}

fn dispatch_link(target: &tauri::Url) {
    open_link(target, |url| {
        let url = url.to_owned();
        std::thread::spawn(move || launch_browser(&url));
    });
}

fn route_navigation(
    app: &tauri::Url,
    target: &tauri::Url,
    external: impl FnOnce(&tauri::Url),
) -> bool {
    if target.origin() == app.origin() {
        return true;
    }
    // WebKit checks navigation policy before requesting a new window for _blank.
    external(target);
    false
}

fn main() {
    let Some(port) = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse::<u16>().ok())
        .filter(|port| *port > 0)
    else {
        eprintln!("Start Inquiry Loop using the desktop launcher.");
        return;
    };
    let url: tauri::Url = format!("http://127.0.0.1:{port}/").parse().unwrap();
    let app_url = url.clone();
    tauri::Builder::default()
        .setup(move |app| {
            WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                .title("Inquiry Loop")
                .inner_size(1200.0, 820.0)
                .on_navigation(move |target| route_navigation(&app_url, target, dispatch_link))
                .on_new_window(|target, _| {
                    dispatch_link(&target);
                    tauri::webview::NewWindowResponse::Deny
                })
                .build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("Could not run Inquiry Loop");
}

#[test]
fn only_web_links_reach_the_browser() {
    let mut opened = Vec::new();
    for link in [
        "https://example.org/report?a=1&b=2#section",
        "http://example.org/",
        "file:///tmp/example",
        "javascript:alert(1)",
        "custom://example.org/",
    ] {
        open_link(&link.parse().unwrap(), |url| opened.push(url.to_owned()));
    }
    assert_eq!(
        opened,
        [
            "https://example.org/report?a=1&b=2#section",
            "http://example.org/"
        ]
    );
}

#[test]
fn navigation_keeps_app_local_and_hands_off_citations() {
    let app = "http://127.0.0.1:1234/".parse().unwrap();
    let citation = "https://example.org/research".parse().unwrap();
    assert!(route_navigation(&app, &app, |_| panic!(
        "opened app externally"
    )));
    let mut opened = Vec::new();
    assert!(!route_navigation(&app, &citation, |url| opened.push(url.clone())));
    assert_eq!(opened, [citation]);
}
