//! Remembers which system-reminders have already been reported, so only new
//! ones are raised as warnings.
//!
//! Keys are SHA-256 of `outcome \0 text`, so the same text being removed and
//! later having to be kept (reaching the model) are distinct events.
//! Persisted as one hex digest per line; a missing file starts empty.

use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::Mutex;
use tracing::warn;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Removed,
    Kept,
}

pub struct Seen {
    set: Mutex<HashSet<String>>,
    file: Option<PathBuf>,
}

/// `$XDG_STATE_HOME/claude-code-proxy/seen-reminders`, else under `~/.local/state`.
pub fn default_path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_STATE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))?;
    Some(base.join("claude-code-proxy/seen-reminders"))
}

fn key(outcome: Outcome, text: &str) -> String {
    let mut h = Sha256::new();
    h.update(match outcome {
        Outcome::Removed => b"removed\0".as_slice(),
        Outcome::Kept => b"kept\0".as_slice(),
    });
    h.update(text.as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

impl Seen {
    pub fn memory() -> Self {
        Self {
            set: Mutex::default(),
            file: None,
        }
    }

    pub fn load(path: PathBuf) -> Self {
        let mut set = HashSet::new();
        match std::fs::File::open(&path) {
            Ok(f) => {
                for line in BufReader::new(f).lines().map_while(Result::ok) {
                    let line = line.trim();
                    if !line.is_empty() {
                        set.insert(line.to_string());
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => warn!(path = %path.display(), error = %e, "cannot read seen-reminders file"),
        }
        Self {
            set: Mutex::new(set),
            file: Some(path),
        }
    }

    /// Record the event; `true` if it was not seen before.
    pub fn insert(&self, outcome: Outcome, text: &str) -> bool {
        let k = key(outcome, text);
        let new = self
            .set
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(k.clone());
        if let (true, Some(path)) = (new, &self.file)
            && let Err(e) = append(path, &k)
        {
            warn!(path = %path.display(), error = %e, "cannot write seen-reminders file");
        }
        new
    }
}

fn append(path: &PathBuf, line: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(f, "{line}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_insert_is_new_repeat_is_not() {
        let s = Seen::memory();
        assert!(s.insert(Outcome::Removed, "a"));
        assert!(!s.insert(Outcome::Removed, "a"));
        assert!(s.insert(Outcome::Removed, "b"));
    }

    #[test]
    fn removed_and_kept_are_distinct() {
        let s = Seen::memory();
        assert!(s.insert(Outcome::Removed, "a"));
        assert!(s.insert(Outcome::Kept, "a"));
        assert!(!s.insert(Outcome::Kept, "a"));
    }

    #[test]
    fn persists_across_loads() {
        let dir = std::env::temp_dir().join(format!("seen-{}", uuid::Uuid::new_v4()));
        let path = dir.join("nested/seen");
        assert!(Seen::load(path.clone()).insert(Outcome::Removed, "a"));
        let again = Seen::load(path.clone());
        assert!(!again.insert(Outcome::Removed, "a"));
        assert!(again.insert(Outcome::Removed, "b"));
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn key_is_deterministic() {
        assert_eq!(key(Outcome::Removed, "x"), key(Outcome::Removed, "x"));
        assert_eq!(key(Outcome::Removed, "x").len(), 64);
    }
}
