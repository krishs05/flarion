//! Generated text with stop-sequence handling.

/// Collects a reply and decides what may be sent. A stop sequence can start or
/// end in the middle of a token, so text that might still become one is held
/// back until the next token settles it.
#[derive(Default)]
pub(super) struct ReplyText {
    text: String,
    /// Bytes of `text` already returned by `push` or `flush`.
    sent: usize,
}

impl ReplyText {
    /// Add a token's text. Returns what can be sent now and whether a stop
    /// sequence was completed; the stop sequence itself is cut off.
    pub(super) fn push(&mut self, piece: &str, stops: &[String]) -> (&str, bool) {
        let searched = self.text.len();
        self.text.push_str(piece);

        let hit = stops
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| {
                // Only matches that end in the new piece are new.
                let mut from = (searched + 1).saturating_sub(s.len()).max(self.sent);
                while !self.text.is_char_boundary(from) {
                    from -= 1;
                }
                self.text[from..].find(s.as_str()).map(|i| from + i)
            })
            .min();
        let from = self.sent;
        if let Some(at) = hit {
            self.text.truncate(at);
            self.sent = at;
            return (&self.text[from..], true);
        }

        let unsent = &self.text[from..];
        let held = stops
            .iter()
            .map(|s| partial_match_len(unsent, s))
            .max()
            .unwrap_or(0);
        self.sent = self.text.len() - held;
        (&self.text[from..self.sent], false)
    }

    /// Text still held back when the reply ends without a stop sequence.
    pub(super) fn flush(&mut self) -> &str {
        let from = std::mem::replace(&mut self.sent, self.text.len());
        &self.text[from..]
    }

    pub(super) fn into_string(self) -> String {
        self.text
    }
}

/// Length of the longest end of `text` that is a proper start of `stop`.
fn partial_match_len(text: &str, stop: &str) -> usize {
    stop.char_indices()
        .map(|(i, _)| i)
        .rev()
        .find(|&i| i <= text.len() && text.as_bytes().ends_with(&stop.as_bytes()[..i]))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Push all pieces; return the sent chunks, the final text and the stop flag.
    fn run(pieces: &[&str], stops: &[&str]) -> (Vec<String>, String, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut t = ReplyText::default();
        let mut sent = vec![];
        for p in pieces {
            let (out, stop) = t.push(p, &stops);
            sent.push(out.to_string());
            if stop {
                return (sent, t.into_string(), true);
            }
        }
        sent.push(t.flush().to_string());
        (sent, t.into_string(), false)
    }

    #[test]
    fn passes_text_through_without_stops() {
        let (sent, text, stop) = run(&["a", "bc", "é"], &[]);
        assert_eq!(sent, ["a", "bc", "é", ""]);
        assert_eq!((text.as_str(), stop), ("abcé", false));
    }

    #[test]
    fn cuts_at_a_stop_inside_a_token() {
        let (sent, text, stop) = run(&["one", " two.\n\nthree"], &["\n\n"]);
        assert_eq!(sent, ["one", " two."]);
        assert_eq!((text.as_str(), stop), ("one two.", true));
    }

    #[test]
    fn holds_back_a_partial_stop_until_it_is_settled() {
        let (sent, text, stop) = run(&["x E", "N", "D", "y"], &["END"]);
        assert_eq!(sent, ["x ", "", ""]);
        assert_eq!((text.as_str(), stop), ("x ", true));

        let (sent, text, stop) = run(&["x E", "Nough"], &["END"]);
        assert_eq!(sent, ["x ", "ENough", ""]);
        assert_eq!((text.as_str(), stop), ("x ENough", false));

        let (sent, text, _) = run(&["x E"], &["END"]);
        assert_eq!(sent, ["x ", "E"]);
        assert_eq!(text, "x E");
    }

    #[test]
    fn earliest_stop_wins_and_empty_stops_are_ignored() {
        let (_, text, stop) = run(&["a|b#c"], &["#", "|", ""]);
        assert_eq!((text.as_str(), stop), ("a", true));
        assert!(!run(&["abc"], &[""]).2);
    }

    #[test]
    fn handles_multibyte_boundaries() {
        let (sent, text, stop) = run(&["né", "è", "é!"], &["éé"]);
        assert_eq!(sent, ["n", "éè", "é!", ""]);
        assert_eq!((text.as_str(), stop), ("néèé!", false));
    }
}
