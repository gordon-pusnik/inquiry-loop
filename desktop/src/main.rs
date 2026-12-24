use tauri::{WebviewUrl, WebviewWindowBuilder};

fn main() {
    let port = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse::<u16>().ok())
        .filter(|port| *port > 0)
        .expect("Launch through inquiry-loop-desktop");
    let url: tauri::Url = format!("http://127.0.0.1:{port}/").parse().unwrap();
    let origin = url.origin();
    tauri::Builder::default()
        .setup(move |app| {
            WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                .title("Inquiry Loop")
                .inner_size(1200.0, 820.0)
                .on_navigation(move |target| target.origin() == origin)
                .build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("Could not run Inquiry Loop");
}
