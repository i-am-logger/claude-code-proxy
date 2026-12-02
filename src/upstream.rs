//! In-process Anthropic API pass-through for the spawned `claude` child.
//!
//! With `--strip-reminders`, the child is started with `ANTHROPIC_BASE_URL`
//! pointing at `/anthropic/{token}` on this server. Requests are forwarded
//! to the upstream API unchanged, except that `<system-reminder>` blocks are
//! removed from `POST v1/messages` and `v1/messages/count_tokens` bodies.
//! Responses (including SSE) are streamed back untouched.
//!
//! The random path token keeps other local processes from using the route.
//! The child's own auth headers are forwarded as-is; nothing is stored.

use crate::reminders::strip_request;
use crate::seen::{Outcome, Seen};
use axum::{
    body::{Body, Bytes},
    extract::{Path, RawQuery, State},
    http::{HeaderMap, HeaderName, Method, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde_json::Value;
use std::sync::Arc;
use subtle::ConstantTimeEq;
use tracing::{debug, info, warn};

pub struct Upstream {
    pub base: String,
    pub token: String,
    pub client: reqwest::Client,
    pub seen: Seen,
}

/// Paths whose JSON bodies carry Messages API content.
pub fn is_messages_path(path: &str) -> bool {
    matches!(
        path.trim_matches('/'),
        "v1/messages" | "v1/messages/count_tokens"
    )
}

fn is_hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            | "host"
            | "content-length"
    )
}

/// Returns the (possibly rewritten) body and how many blocks were removed.
pub fn rewrite_body(
    method: &Method,
    path: &str,
    headers: &HeaderMap,
    body: Bytes,
    seen: &Seen,
) -> (Bytes, usize) {
    if method != Method::POST || !is_messages_path(path) {
        return (body, 0);
    }
    if headers.contains_key(header::CONTENT_ENCODING) {
        warn!(path, "encoded request body; system-reminders not stripped");
        return (body, 0);
    }
    let mut json = match serde_json::from_slice::<Value>(&body) {
        Ok(v) => v,
        Err(e) => {
            warn!(path, error = %e, "request body is not JSON; system-reminders not stripped");
            return (body, 0);
        }
    };

    let found = strip_request(&mut json);
    for f in &found {
        let outcome = if f.removed {
            Outcome::Removed
        } else {
            Outcome::Kept
        };
        let new = seen.insert(outcome, &f.text);
        match (new, outcome) {
            (true, Outcome::Removed) => {
                warn!(path, location = %f.location, text = %f.text, "new system-reminder removed");
            }
            (true, Outcome::Kept) => warn!(
                path,
                location = %f.location,
                text = %f.text,
                "new system-reminder kept: removing it would leave the content empty"
            ),
            (false, Outcome::Removed) => {
                info!(path, location = %f.location, "known system-reminder removed");
            }
            (false, Outcome::Kept) => info!(
                path,
                location = %f.location,
                "known system-reminder kept: removing it would leave the content empty"
            ),
        }
        if !new {
            debug!(path, location = %f.location, text = %f.text, "system-reminder text");
        }
    }
    let removed = found.iter().filter(|f| f.removed).count();
    if removed == 0 {
        return (body, 0);
    }
    match serde_json::to_vec(&json) {
        Ok(v) => (Bytes::from(v), removed),
        Err(e) => {
            warn!(path, error = %e, "re-serializing failed; forwarding original body with system-reminders");
            (body, 0)
        }
    }
}

fn bad_gateway(msg: String) -> Response {
    (
        StatusCode::BAD_GATEWAY,
        axum::Json(serde_json::json!({
            "type": "error",
            "error": {"type": "api_error", "message": msg}
        })),
    )
        .into_response()
}

pub async fn forward(
    State(up): State<Arc<Upstream>>,
    Path((token, path)): Path<(String, String)>,
    RawQuery(query): RawQuery,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if token.as_bytes().ct_eq(up.token.as_bytes()).unwrap_u8() != 1 {
        return StatusCode::NOT_FOUND.into_response();
    }

    let (body, _) = rewrite_body(&method, &path, &headers, body, &up.seen);

    let mut url = format!("{}/{}", up.base.trim_end_matches('/'), path);
    if let Some(q) = query {
        url.push('?');
        url.push_str(&q);
    }

    let mut req = up.client.request(method, &url).body(body);
    for (name, value) in &headers {
        if !is_hop_by_hop(name) {
            req = req.header(name, value);
        }
    }

    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            warn!(path, error = %e, "upstream request failed");
            return bad_gateway(format!("upstream request failed: {e}"));
        }
    };

    let mut out = Response::builder().status(resp.status());
    for (name, value) in resp.headers() {
        if !is_hop_by_hop(name) {
            out = out.header(name, value);
        }
    }
    out.body(Body::from_stream(resp.bytes_stream()))
        .unwrap_or_else(|e| {
            warn!(path, error = %e, "bad upstream response");
            bad_gateway(format!("bad upstream response: {e}"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, routing::any};
    use std::sync::Mutex;

    type Recorded = Arc<Mutex<Vec<(String, HeaderMap, Bytes)>>>;

    /// Fake upstream: records each request, answers with an SSE body.
    async fn fake_upstream() -> (String, Recorded) {
        let seen: Recorded = Arc::default();
        let rec = seen.clone();
        let app = Router::new().route(
            "/{*path}",
            any(
                move |uri: axum::http::Uri, headers: HeaderMap, body: Bytes| {
                    let rec = rec.clone();
                    async move {
                        rec.lock().unwrap().push((uri.to_string(), headers, body));
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "text/event-stream")],
                            "event: message_stop\ndata: {}\n\n",
                        )
                    }
                },
            ),
        );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        (format!("http://{addr}"), seen)
    }

    async fn proxy(base: String) -> String {
        let up = Arc::new(Upstream {
            base,
            token: "tok".into(),
            client: reqwest::Client::new(),
            seen: crate::seen::Seen::memory(),
        });
        let app = Router::new()
            .route("/anthropic/{token}/{*path}", any(forward))
            .with_state(up);
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        format!("http://{addr}/anthropic")
    }

    const BODY: &str = r#"{"model":"m","stream":true,"messages":[{"role":"user","content":[{"type":"text","text":"<system-reminder>nudge</system-reminder>\n"},{"type":"text","text":"fix bug"}]}]}"#;

    #[tokio::test]
    async fn messages_request_is_stripped_and_response_streamed_back() {
        let (base, seen) = fake_upstream().await;
        let url = proxy(base).await;

        let resp = reqwest::Client::new()
            .post(format!("{url}/tok/v1/messages?beta=true"))
            .header("x-api-key", "k")
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .body(BODY)
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), 200);
        assert_eq!(resp.headers()["content-type"], "text/event-stream");
        assert_eq!(
            resp.text().await.unwrap(),
            "event: message_stop\ndata: {}\n\n"
        );

        let seen = seen.lock().unwrap();
        let (uri, headers, body) = &seen[0];
        assert_eq!(uri, "/v1/messages?beta=true");
        assert_eq!(headers["x-api-key"], "k");
        assert_eq!(headers["anthropic-version"], "2023-06-01");
        let json: Value = serde_json::from_slice(body).unwrap();
        assert_eq!(
            json["messages"][0]["content"],
            serde_json::json!([{"type":"text","text":"fix bug"}])
        );
        assert_eq!(json["stream"], true);
    }

    #[tokio::test]
    async fn other_paths_pass_through_unchanged() {
        let (base, seen) = fake_upstream().await;
        let url = proxy(base).await;

        reqwest::Client::new()
            .post(format!("{url}/tok/v1/other"))
            .body(BODY)
            .send()
            .await
            .unwrap();

        assert_eq!(seen.lock().unwrap()[0].2, BODY.as_bytes());
    }

    #[tokio::test]
    async fn wrong_token_is_not_forwarded() {
        let (base, seen) = fake_upstream().await;
        let url = proxy(base).await;

        let resp = reqwest::Client::new()
            .post(format!("{url}/nope/v1/messages"))
            .body(BODY)
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), 404);
        assert!(seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn unreachable_upstream_is_bad_gateway() {
        let url = proxy("http://127.0.0.1:1".into()).await;
        let resp = reqwest::Client::new()
            .post(format!("{url}/tok/v1/messages"))
            .body(BODY)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 502);
    }

    #[test]
    fn encoded_body_is_not_touched() {
        let mut h = HeaderMap::new();
        h.insert(header::CONTENT_ENCODING, "gzip".parse().unwrap());
        let (out, n) = rewrite_body(
            &Method::POST,
            "v1/messages",
            &h,
            Bytes::from(BODY),
            &crate::seen::Seen::memory(),
        );
        assert_eq!((out.as_ref(), n), (BODY.as_bytes(), 0));
    }
}

#[cfg(test)]
mod log_tests {
    use super::*;
    use std::io::Write;
    use std::sync::Mutex;

    #[derive(Clone, Default)]
    struct Buf(Arc<Mutex<Vec<u8>>>);
    impl Write for Buf {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn logs(body: &str) -> String {
        logs_with(body, &Seen::memory())
    }

    fn logs_with(body: &str, seen: &Seen) -> String {
        let buf = Buf::default();
        let w = buf.clone();
        let sub = tracing_subscriber::fmt()
            .with_writer(move || w.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .finish();
        tracing::subscriber::with_default(sub, || {
            rewrite_body(
                &Method::POST,
                "v1/messages",
                &HeaderMap::new(),
                Bytes::from(body.to_string()),
                seen,
            );
        });
        String::from_utf8(buf.0.lock().unwrap().clone()).unwrap()
    }

    #[test]
    fn removal_is_a_warning_with_text() {
        let out = logs(
            r#"{"messages":[{"role":"user","content":"hi <system-reminder>injected</system-reminder>"}]}"#,
        );
        assert!(out.contains("WARN"), "{out}");
        assert!(out.contains("system-reminder removed"), "{out}");
        assert!(
            out.contains("<system-reminder>injected</system-reminder>"),
            "{out}"
        );
    }

    #[test]
    fn kept_reminder_is_a_warning() {
        let out = logs(
            r#"{"messages":[{"role":"user","content":"<system-reminder>only</system-reminder>"}]}"#,
        );
        assert!(
            out.contains("WARN") && out.contains("system-reminder kept"),
            "{out}"
        );
    }

    #[test]
    fn non_json_body_is_a_warning() {
        let out = logs("not json");
        assert!(out.contains("WARN") && out.contains("not JSON"), "{out}");
    }

    #[test]
    fn clean_request_logs_nothing() {
        assert_eq!(logs(r#"{"messages":[{"role":"user","content":"hi"}]}"#), "");
    }

    const REMOVABLE: &str = r#"{"messages":[{"role":"user","content":"hi <system-reminder>injected</system-reminder>"}]}"#;
    const KEEP_ONLY: &str =
        r#"{"messages":[{"role":"user","content":"<system-reminder>injected</system-reminder>"}]}"#;

    #[test]
    fn repeat_reminder_is_info_not_warning() {
        let seen = Seen::memory();
        let first = logs_with(REMOVABLE, &seen);
        let second = logs_with(REMOVABLE, &seen);
        assert!(
            first.contains("WARN") && first.contains("new system-reminder removed"),
            "{first}"
        );
        assert!(!second.contains("WARN"), "{second}");
        assert!(
            second.contains("INFO") && second.contains("known system-reminder removed"),
            "{second}"
        );
    }

    #[test]
    fn same_text_kept_after_removed_is_new_warning() {
        let seen = Seen::memory();
        logs_with(REMOVABLE, &seen);
        let out = logs_with(KEEP_ONLY, &seen);
        assert!(
            out.contains("WARN") && out.contains("new system-reminder kept"),
            "{out}"
        );
    }

    #[test]
    fn changed_text_is_new_warning() {
        let seen = Seen::memory();
        logs_with(REMOVABLE, &seen);
        let out = logs_with(&REMOVABLE.replace("injected", "different"), &seen);
        assert!(out.contains("WARN"), "{out}");
    }
}
