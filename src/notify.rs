//! Desktop notifications for warnings (`--notify`).
//!
//! A tracing layer forwards every WARN/ERROR event to a background thread.
//! The first event of a burst is shown immediately; anything that follows
//! within `window` is collapsed into a single "N more warnings" notification.

use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::{Layer, layer::Context};

const BODY_MAX: usize = 400;

pub struct NotifyLayer {
    tx: Sender<String>,
}

impl NotifyLayer {
    /// Show warnings as desktop notifications over D-Bus.
    pub fn desktop(window: Duration) -> Self {
        Self::with_sender(window, show_desktop)
    }

    pub fn with_sender<F>(window: Duration, send: F) -> Self
    where
        F: Fn(&str, &str) + Send + 'static,
    {
        let (tx, rx) = channel();
        std::thread::Builder::new()
            .name("notify".into())
            .spawn(move || run(rx, window, send))
            .expect("failed to spawn notify thread");
        Self { tx }
    }
}

fn show_desktop(summary: &str, body: &str) {
    let mut n = notify_rust::Notification::new();
    n.appname("claude-code-proxy").summary(summary).body(body);
    #[cfg(all(unix, not(target_os = "macos")))]
    n.urgency(notify_rust::Urgency::Critical);
    if let Err(e) = n.show() {
        // not via tracing: a failing notification must not notify again
        eprintln!("claude-code-proxy: desktop notification failed: {e}");
    }
}

fn run<F: Fn(&str, &str)>(rx: Receiver<String>, window: Duration, send: F) {
    while let Ok(first) = rx.recv() {
        send("claude-code-proxy warning", &first);

        let deadline = Instant::now() + window;
        let mut more = 0usize;
        let mut last = None;
        loop {
            match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(m) => {
                    more += 1;
                    last = Some(m);
                }
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        if let Some(last) = last {
            let s = if more == 1 { "" } else { "s" };
            send(
                &format!("claude-code-proxy: {more} more warning{s}"),
                &format!("latest:\n{last}"),
            );
        }
    }
}

#[derive(Default)]
struct Fields {
    message: String,
    text: Option<String>,
    other: Vec<String>,
}

impl Visit for Fields {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.record(field, value.to_string());
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.record(field, format!("{value:?}"));
    }
}

impl Fields {
    fn record(&mut self, field: &Field, value: String) {
        match field.name() {
            "message" => self.message = value,
            "text" => self.text = Some(value),
            name => self.other.push(format!("{name}={value}")),
        }
    }

    fn render(self) -> String {
        let mut out = self.message;
        if !self.other.is_empty() {
            out.push('\n');
            out.push_str(&self.other.join(" "));
        }
        if let Some(text) = self.text {
            out.push('\n');
            out.push_str(&text);
        }
        if out.chars().count() > BODY_MAX {
            out = out.chars().take(BODY_MAX).collect::<String>() + "…";
        }
        out
    }
}

impl<S: Subscriber> Layer<S> for NotifyLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        if *event.metadata().level() > Level::WARN {
            return;
        }
        let mut fields = Fields::default();
        event.record(&mut fields);
        let _ = self.tx.send(fields.render());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tracing_subscriber::layer::SubscriberExt;

    type Sent = Arc<Mutex<Vec<(String, String)>>>;

    fn layer(window: Duration) -> (NotifyLayer, Sent) {
        let sent: Sent = Arc::default();
        let rec = sent.clone();
        let layer = NotifyLayer::with_sender(window, move |s, b| {
            rec.lock().unwrap().push((s.into(), b.into()));
        });
        (layer, sent)
    }

    fn wait_for(sent: &Sent, n: usize) -> Vec<(String, String)> {
        for _ in 0..100 {
            if sent.lock().unwrap().len() >= n {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        sent.lock().unwrap().clone()
    }

    #[test]
    fn warning_is_notified_with_fields_and_text() {
        let (layer, sent) = layer(Duration::from_millis(50));
        let sub = tracing_subscriber::registry().with(layer);
        tracing::subscriber::with_default(sub, || {
            tracing::warn!(
                path = "v1/messages",
                text = "<system-reminder>x</system-reminder>",
                "system-reminder removed"
            );
        });
        let got = wait_for(&sent, 1);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, "claude-code-proxy warning");
        assert_eq!(
            got[0].1,
            "system-reminder removed\npath=v1/messages\n<system-reminder>x</system-reminder>"
        );
    }

    #[test]
    fn info_is_not_notified() {
        let (layer, sent) = layer(Duration::from_millis(20));
        let sub = tracing_subscriber::registry().with(layer);
        tracing::subscriber::with_default(sub, || tracing::info!("routine"));
        std::thread::sleep(Duration::from_millis(100));
        assert!(sent.lock().unwrap().is_empty());
    }

    #[test]
    fn burst_is_collapsed() {
        let (layer, sent) = layer(Duration::from_millis(200));
        let sub = tracing_subscriber::registry().with(layer);
        tracing::subscriber::with_default(sub, || {
            for i in 0..5 {
                tracing::warn!(n = i, "w");
            }
        });
        let got = wait_for(&sent, 2);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].1, "w\nn=0");
        assert_eq!(got[1].0, "claude-code-proxy: 4 more warnings");
        assert_eq!(got[1].1, "latest:\nw\nn=4");
    }

    #[test]
    fn long_body_is_truncated() {
        let mut f = Fields {
            message: "m".into(),
            text: Some("x".repeat(1000)),
            ..Default::default()
        };
        f.other.clear();
        let out = f.render();
        assert_eq!(out.chars().count(), BODY_MAX + 1);
        assert!(out.ends_with('…'));
    }
}
