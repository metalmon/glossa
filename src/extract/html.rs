use crate::extract::text::{decode_all, Windower};
use crate::model::Chunk;
use std::path::Path;

/// `&#DDDD;` / `&#xHHHH;` — a numeric character reference — resolved to the character it names.
///
/// `None` for anything that is not a well-formed reference, and for a code point we will not put
/// into indexed text: a surrogate or an out-of-range value (`char::from_u32` rejects both) and the
/// control characters other than tab, newline and carriage return. Those are left verbatim, the
/// same way an unknown NAMED entity is — the point is never to invent text that was not there.
///
/// This is deliberately not the full HTML5 algorithm: it does not remap the `&#128;`–`&#159;`
/// range to Windows-1252, because no such reference occurs in the corpora we have, and guessing a
/// legacy codepage is not something to add for a case that has not appeared.
fn numeric_char_ref(entity: &str) -> Option<char> {
    let body = entity.strip_prefix("&#")?.strip_suffix(';')?;
    let (digits, radix) = match body.as_bytes().first()? {
        b'x' | b'X' => (&body[1..], 16),
        _ => (body, 10),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    // `is_ascii_hexdigit` is the right guard for both radices: `from_str_radix` rejects a-f in
    // base 10 itself, and checking it here would just duplicate that.
    let ch = char::from_u32(u32::from_str_radix(digits, radix).ok()?)?;
    (!ch.is_control() || matches!(ch, '\t' | '\n' | '\r')).then_some(ch)
}

/// Decode the common HTML entities in a single left-to-right pass (never re-scanning decoded text,
/// so compound entities like `&amp;lt;` decode to the literal `&lt;`, not `<`).
///
/// Numeric references go through [`numeric_char_ref`]. That is not cosmetic: the one real corpus we
/// have writes every Cyrillic letter of some pages as `&#x04NN;`, headings included, so without
/// this the text reaches the index — and `read`'s output, which decodes nothing downstream — as
/// escapes, and a search in that language cannot match it. A document in that state is found by its
/// Latin text and numbers and looks like it works.
fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        // Look for a ';' within the next few chars (entities are short).
        let semi = after
            .char_indices()
            .take(12)
            .find(|(_, c)| *c == ';')
            .map(|(i, _)| i);
        match semi {
            Some(semi) => {
                let entity = &after[..=semi];
                match entity {
                    "&amp;" => out.push('&'),
                    "&lt;" => out.push('<'),
                    "&gt;" => out.push('>'),
                    "&quot;" => out.push('"'),
                    "&nbsp;" => out.push(' '),
                    // `&#39;` needs no arm of its own any more — the numeric path resolves it.
                    other => match numeric_char_ref(other) {
                        // A numeric no-break space becomes a plain space, exactly as the named
                        // `&nbsp;` above does, so the two spellings cannot index differently.
                        Some('\u{a0}') => out.push(' '),
                        Some(ch) => out.push(ch),
                        None => out.push_str(other), // unknown entity: leave verbatim
                    },
                }
                rest = &after[semi + 1..];
            }
            None => {
                out.push('&');
                rest = &after[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Strip tags from HTML: drop <script>/<style> bodies, remove all tags, decode common entities,
/// collapse runs of blank lines.
pub fn strip_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let lower = input.to_lowercase();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            // Skip <script>...</script> and <style>...</style> bodies entirely.
            for (tag, end) in [("<script", "</script>"), ("<style", "</style>")] {
                if lower[i..].starts_with(tag) {
                    if let Some(rel) = lower[i..].find(end) {
                        i += rel + end.len();
                    } else {
                        i = bytes.len();
                    }
                    out.push(' ');
                    break;
                }
            }
            // Skip a normal tag <...>.
            if i < bytes.len() && bytes[i] == b'<' {
                if let Some(rel) = input[i..].find('>') {
                    i += rel + 1;
                    out.push(' ');
                    continue;
                } else {
                    break;
                }
            }
            continue;
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    let decoded = decode_entities(&out);
    // Collapse blank-line runs.
    let mut result = String::with_capacity(decoded.len());
    let mut blanks = 0;
    for line in decoded.lines() {
        if line.trim().is_empty() {
            blanks += 1;
            if blanks > 1 {
                continue;
            }
            result.push('\n');
        } else {
            blanks = 0;
            result.push_str(line.trim());
            result.push('\n');
        }
    }
    result
}

/// Read an HTML file, strip it, and window the text into chunks.
pub fn stream(path: &Path, file_type: &str, sink: &mut dyn FnMut(Chunk)) -> anyhow::Result<()> {
    let bytes = std::fs::read(path)?;
    let Some(text) = decode_all(&bytes) else {
        return Ok(());
    };
    let stripped = strip_html(&text);
    let mut win = Windower::new(path, file_type);
    for line in stripped.lines() {
        win.push_line(line, sink);
    }
    win.finish(sink);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_tags_scripts_styles_and_entities() {
        let html = "<html><head><style>p{color:red}</style></head>\
                    <body><script>alert(1)</script><h1>Title</h1><p>Hello &amp; bye</p></body></html>";
        let s = strip_html(html);
        assert!(s.contains("Title"));
        assert!(s.contains("Hello & bye"));
        assert!(!s.contains("color:red"));
        assert!(!s.contains("alert"));
        assert!(!s.contains('<'));
    }

    #[test]
    fn stream_produces_chunk() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("d.html");
        std::fs::write(&p, b"<h1>Hi</h1><p>body text here</p>").unwrap();
        let mut out = Vec::new();
        stream(&p, "html", &mut |c| out.push(c)).unwrap();
        assert_eq!(out.len(), 1);
        assert!(out[0].text.contains("body text here"));
    }

    #[test]
    fn compound_entity_is_not_double_decoded() {
        assert_eq!(strip_html("a &amp;lt; b").trim(), "a &lt; b");
        assert_eq!(strip_html("x &amp; y").trim(), "x & y");
    }

    /// The defect this guards: a real corpus writes whole headings with every non-Latin letter as
    /// `&#x04NN;`, and nothing downstream decodes — not the index, not `read`'s output. So the
    /// escapes used to BE the indexed text, and a search in that language could not match a word
    /// that is plainly in the document. Both spellings of a reference have to resolve, and the
    /// plain-Latin half of such a heading is what made it look like it worked.
    #[test]
    fn numeric_character_references_decode_in_both_spellings() {
        // "<h1>11 \u{41C}\u{43E}\u{434}\u{443}\u{43B}\u{438}</h1>" written the way the corpus does.
        let html = "<h1>11 &#x041C;&#x043E;&#x0434;&#x0443;&#x043B;&#x0438;</h1>";
        assert_eq!(
            strip_html(html).trim(),
            "11 \u{41C}\u{43E}\u{434}\u{443}\u{43B}\u{438}"
        );
        // Decimal is the same character.
        assert_eq!(strip_html("&#1052;").trim(), "\u{41C}");
        // An upper-case hex marker with lower-case digits, and a punctuation reference beside it.
        assert_eq!(strip_html("&#X41c; &#8212;").trim(), "\u{41C} \u{2014}");
    }

    /// `&#39;` lost its own match arm when the numeric path arrived; it must still decode.
    #[test]
    fn the_apostrophe_reference_still_decodes() {
        assert_eq!(strip_html("it&#39;s").trim(), "it's");
    }

    /// A numeric no-break space must land on the same character as the named one, or the two
    /// spellings of one space would index differently.
    #[test]
    fn numeric_and_named_nbsp_agree() {
        assert_eq!(strip_html("a&#160;b").trim(), strip_html("a&nbsp;b").trim());
        assert_eq!(strip_html("a&#160;b").trim(), "a b");
    }

    /// Anything that is not a well-formed reference stays verbatim — the rule the named arm
    /// already followed. Inventing a character where the source had none is the worse failure.
    #[test]
    fn a_malformed_or_unsafe_reference_is_left_verbatim() {
        for s in [
            "&#;",         // no digits
            "&#x;",        // no hex digits
            "&#xZZ;",      // not hex
            "&#99999999;", // out of range for a char
            "&#xD800;",    // a lone surrogate
            "&#0;",        // NUL
            "&#7;",        // a C0 control that is not tab/newline/CR
            "&#x9F;",      // a C1 control
            "&unknown;",   // an unknown NAMED entity, as before
        ] {
            assert_eq!(strip_html(s).trim(), s, "{s} must survive unchanged");
        }
    }
}
