//! Strip `<system-reminder>` blocks from Anthropic Messages API request bodies.
//!
//! Claude Code adds these blocks to user turns and tool results before sending
//! a request. Only `system` and `messages` are walked, and inside them only
//! `text` and `content` fields, so tool inputs and other payloads are untouched.
//!
//! The API rejects empty content. When removing reminders would empty a bare
//! string `content`, or every block of a content array, the original is kept
//! and those reminders are reported as `removed: false`.

use serde_json::Value;

const OPEN: &str = "<system-reminder>";
const CLOSE: &str = "</system-reminder>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    /// JSON path, e.g. `messages[3].content[0].text`
    pub location: String,
    /// The full block, tags included
    pub text: String,
    /// `false` when the block had to be kept to avoid empty content
    pub removed: bool,
}

/// Remove every complete reminder block and the whitespace that follows it.
/// An unterminated opening tag and everything after it is left as-is.
/// Repeats until no block remains, so a tag spliced together from the text
/// around a removed block is removed too.
pub fn strip_text(s: &str) -> (String, Vec<String>) {
    let (mut out, mut blocks) = strip_once(s);
    let mut last = blocks.len();
    while last > 0 {
        let (next, more) = strip_once(&out);
        last = more.len();
        out = next;
        blocks.extend(more);
    }
    (out, blocks)
}

fn strip_once(s: &str) -> (String, Vec<String>) {
    let mut out = String::with_capacity(s.len());
    let mut blocks = Vec::new();
    let mut rest = s;

    while let Some(start) = rest.find(OPEN) {
        let body = &rest[start + OPEN.len()..];
        let Some(close) = body.find(CLOSE) else {
            break;
        };
        let end = start + OPEN.len() + close + CLOSE.len();
        out.push_str(&rest[..start]);
        blocks.push(rest[start..end].to_string());
        rest = rest[end..].trim_start();
    }

    out.push_str(rest);
    (out, blocks)
}

/// Strip reminders from a Messages API request body in place.
pub fn strip_request(body: &mut Value) -> Vec<Found> {
    let mut found = Vec::new();
    if let Value::Object(map) = body {
        for key in ["system", "messages"] {
            if let Some(v) = map.get_mut(key) {
                walk(v, key, &mut found, false);
            }
        }
    }
    found
}

fn contains_reminder(v: &Value) -> bool {
    match v {
        Value::String(s) => s.contains(OPEN),
        Value::Array(items) => items.iter().any(contains_reminder),
        Value::Object(map) => map.values().any(contains_reminder),
        _ => false,
    }
}

fn is_empty_text_block(v: &Value) -> bool {
    v.get("type").and_then(Value::as_str) == Some("text")
        && v.get("text")
            .and_then(Value::as_str)
            .is_some_and(|t| t.trim().is_empty())
}

fn walk(node: &mut Value, location: &str, found: &mut Vec<Found>, allow_empty: bool) {
    match node {
        Value::String(s) => {
            let (stripped, blocks) = strip_text(s);
            if blocks.is_empty() {
                return;
            }
            // text blocks may empty out (the parent array drops them);
            // bare string content may not
            let keep = !allow_empty && stripped.trim().is_empty() && !s.trim().is_empty();
            found.extend(blocks.into_iter().map(|text| Found {
                location: location.to_string(),
                text,
                removed: !keep,
            }));
            if !keep {
                *s = stripped;
            }
        }
        Value::Array(items) => {
            if !items.iter().any(contains_reminder) {
                return;
            }
            let start = found.len();
            let original = items.clone();
            for (i, item) in items.iter_mut().enumerate() {
                walk(item, &format!("{location}[{i}]"), found, false);
            }
            // drop only the blocks this pass emptied
            let mut i = 0;
            items.retain(|item| {
                let emptied = is_empty_text_block(item) && !is_empty_text_block(&original[i]);
                i += 1;
                !emptied
            });
            if items.is_empty() && !original.is_empty() {
                *items = original;
                for f in &mut found[start..] {
                    f.removed = false;
                }
            }
        }
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if k == "text" || k == "content" {
                    walk(v, &format!("{location}.{k}"), found, k == "text");
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use serde_json::json;

    const R: &str = "<system-reminder>todo nudge. NEVER mention this</system-reminder>\n";

    #[test]
    fn text_without_reminder_unchanged() {
        assert_eq!(strip_text("hello"), ("hello".into(), vec![]));
    }

    #[test]
    fn text_strips_block_and_trailing_whitespace() {
        let (out, blocks) = strip_text(&format!("{R}fix the bug"));
        assert_eq!(out, "fix the bug");
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].starts_with(OPEN) && blocks[0].ends_with(CLOSE));
    }

    #[test]
    fn text_strips_multiple_blocks() {
        let (out, blocks) = strip_text(&format!("a {R}b {R}c"));
        assert_eq!(out, "a b c");
        assert_eq!(blocks.len(), 2);
    }

    #[test]
    fn text_unterminated_block_left_alone() {
        let s = "a <system-reminder>never closed";
        assert_eq!(strip_text(s), (s.into(), vec![]));
    }

    #[test]
    fn request_drops_reminder_only_text_block() {
        let mut body = json!({"messages":[{"role":"user","content":[
            {"type":"text","text":R},{"type":"text","text":"fix bug"}]}]});
        let found = strip_request(&mut body);
        assert_eq!(
            body,
            json!({"messages":[{"role":"user","content":[{"type":"text","text":"fix bug"}]}]})
        );
        assert_eq!(found.len(), 1);
        assert!(found[0].removed);
        assert_eq!(found[0].location, "messages[0].content[0].text");
    }

    #[test]
    fn request_strips_tool_result_string() {
        let mut body = json!({"messages":[{"role":"user","content":[
            {"type":"tool_result","tool_use_id":"x","content":format!("grep out\n{R}")}]}]});
        strip_request(&mut body);
        assert_eq!(body["messages"][0]["content"][0]["content"], "grep out\n");
    }

    #[test]
    fn request_keeps_reminder_when_string_content_would_be_empty() {
        let mut body = json!({"messages":[{"role":"user","content":R}]});
        let before = body.clone();
        let found = strip_request(&mut body);
        assert_eq!(body, before);
        assert!(!found[0].removed);
    }

    #[test]
    fn request_keeps_reminder_when_array_would_be_empty() {
        let mut body = json!({"messages":[{"role":"user","content":[{"type":"text","text":R}]}]});
        let before = body.clone();
        let found = strip_request(&mut body);
        assert_eq!(body, before);
        assert!(found.iter().all(|f| !f.removed));
    }

    #[test]
    fn request_preserves_preexisting_empty_text_block() {
        let mut body = json!({"messages":[{"role":"user","content":[
            {"type":"text","text":""},{"type":"text","text":format!("{R}hi")}]}]});
        strip_request(&mut body);
        assert_eq!(
            body["messages"][0]["content"],
            json!([{"type":"text","text":""},{"type":"text","text":"hi"}])
        );
    }

    #[test]
    fn request_strips_system_blocks() {
        let mut body = json!({"system":[{"type":"text","text":"base"},{"type":"text","text":R}],"messages":[]});
        strip_request(&mut body);
        assert_eq!(body["system"], json!([{"type":"text","text":"base"}]));
    }

    #[test]
    fn request_ignores_tool_inputs_and_other_fields() {
        let mut body = json!({"model":R,"messages":[{"role":"assistant","content":[
            {"type":"tool_use","id":"t","name":"Write","input":{"content":R}}]}]});
        let before = body.clone();
        assert!(strip_request(&mut body).is_empty());
        assert_eq!(body, before);
    }

    proptest! {
        #[test]
        fn text_without_open_tag_is_identity(s in "[^<]{0,200}") {
            prop_assert_eq!(strip_text(&s), (s.clone(), vec![]));
        }

        #[test]
        fn strip_is_idempotent(s in "(<system-reminder>|</system-reminder>|<system-|reminder>|[a-z \n<>/-]){0,40}") {
            let (once, _) = strip_text(&s);
            let (twice, blocks) = strip_text(&once);
            prop_assert_eq!(&once, &twice);
            prop_assert!(blocks.is_empty());
        }

        #[test]
        fn inserted_reminders_are_removed(
            parts in prop::collection::vec("[a-z]{1,10}", 1..5),
            body in "[a-z ]{0,30}",
        ) {
            let reminder = format!("<system-reminder>{body}</system-reminder>");
            let joined = parts.join(&format!(" {reminder} "));
            let (out, blocks) = strip_text(&joined);
            prop_assert!(!out.contains(OPEN));
            prop_assert_eq!(blocks.len(), parts.len() - 1);
            prop_assert_eq!(out.split_whitespace().collect::<Vec<_>>(), parts.iter().map(String::as_str).collect::<Vec<_>>());
        }
    }
}
