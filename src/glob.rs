//! Path-mask navigation over the knowledge base: ripgrep `-g` glob semantics via `globset`
//! (shared by the `glob` tool, grep's `-g` filter, and `search` scope). File-First: reads
//! stored index paths only.

use crate::index::store::DocIndex;
use globset::{GlobBuilder, GlobMatcher};
use std::borrow::Cow;
use std::path::Path;

/// Discovery aliases: agents often send `**/*` to list everything.
pub fn normalize_pattern(pattern: &str) -> &str {
    match pattern.trim() {
        "" | "**" | "**/*" | "**/**" => "**",
        other => other,
    }
}

/// Compile a ripgrep `-g` glob (not `--iglob`: case-sensitive).
///
/// The pattern's path separators are normalized to `/` — symmetric with
/// [`normalize_path_for_glob`] on the haystack — so a Windows-style `\` path
/// (the exact form the `read`/`glob`/`search` tools DISPLAY) scopes correctly
/// regardless of slash direction. Consequence: `\` is always a path separator
/// here, never a metacharacter-escape; this corpus's paths never need escaping,
/// and slash-direction idempotence matters more. `backslash_escape` is therefore
/// off (no `\` survives normalization anyway).
pub fn compile_glob(pattern: &str) -> anyhow::Result<GlobMatcher> {
    compile_glob_with_case(pattern, false)
}

/// As [`compile_glob`], but optionally case-insensitive — ripgrep spells this `--iglob`, and
/// `fd`'s smart case applies to its `-g` patterns too (`crate::fdq`).
pub fn compile_glob_with_case(
    pattern: &str,
    case_insensitive: bool,
) -> anyhow::Result<GlobMatcher> {
    let pattern = normalize_pattern(pattern).replace('\\', "/");
    GlobBuilder::new(&pattern)
        .literal_separator(false)
        .backslash_escape(false)
        .case_insensitive(case_insensitive)
        .build()
        .map(|g| g.compile_matcher())
        .map_err(|e| anyhow::anyhow!("{e}"))
}

/// Indexed paths on Windows use `\`; agent globs typically use `/`.
pub fn normalize_path_for_glob(path: &str) -> Cow<'_, str> {
    if path.contains('\\') {
        Cow::Owned(path.replace('\\', "/"))
    } else {
        Cow::Borrowed(path)
    }
}

/// Match a stored corpus-relative path against a compiled glob.
pub fn path_matches(matcher: &GlobMatcher, stored_path: &str) -> bool {
    matcher.is_match(normalize_path_for_glob(stored_path).as_ref())
}

/// Match a filesystem path (walk/index boundary).
pub fn path_matches_fs(matcher: &GlobMatcher, path: &Path) -> bool {
    matcher.is_match(path)
}

/// List the DISTINCT document paths whose path matches `pattern`, each with its highest chunk
/// number (for PDFs: last page number; every page 1..N is addressable after indexing). Sorted by path.
pub fn glob_docs(idx: &DocIndex, pattern: &str) -> anyhow::Result<Vec<(String, u64)>> {
    let matcher = compile_glob(pattern)?;
    // From the term dictionary, not the stored records: this answers about PATHS and counts, and
    // `iter_chunks` would decompress every chunk's text in the corpus to tell us the same thing.
    Ok(idx
        .doc_chunks()?
        .into_iter()
        .filter(|d| path_matches(&matcher, &d.key))
        .map(|d| (d.key, d.chunks))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::store::DocIndex;
    use crate::model::Chunk;
    use std::path::PathBuf;

    /// Retry tempdir creation + index write on Windows CI (transient "Access denied").
    fn tempdir_with_retry() -> tempfile::TempDir {
        let mut last_err = None;
        for _ in 0..3 {
            match tempfile::tempdir() {
                Ok(d) => return d,
                Err(e) => {
                    last_err = Some(e);
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            }
        }
        panic!("tempdir failed after 3 retries: {last_err:?}");
    }

    fn idx_with(chunks: &[(&str, &str, &str)]) -> (tempfile::TempDir, DocIndex) {
        let dir = tempdir_with_retry();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let cs: Vec<Chunk> = chunks
            .iter()
            // Location is incidental to every test here — they assert on paths and ords — and the
            // helper's callers pass both page labels ("p.1") and section names ("S1"). An opaque
            // string it cannot classify is kept verbatim as a label rather than asserted to be a
            // container path.
            .map(|(p, loc, t)| {
                Chunk::labelled(PathBuf::from(p), "pdf".into(), (*loc).into(), (*t).into())
            })
            .collect();
        idx.write_chunks(&cs).unwrap();
        (dir, idx)
    }

    fn idx_with_types(chunks: &[(&str, &str, &str, &str)]) -> (tempfile::TempDir, DocIndex) {
        let dir = tempdir_with_retry();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let cs: Vec<Chunk> = chunks
            .iter()
            .map(|(p, loc, ft, t)| {
                Chunk::labelled(PathBuf::from(p), (*ft).into(), (*loc).into(), (*t).into())
            })
            .collect();
        idx.write_chunks(&cs).unwrap();
        (dir, idx)
    }

    #[test]
    fn glob_docs_lists_distinct_matching_paths_with_counts() {
        let (_d, idx) = idx_with(&[
            ("kb\\Übersicht MODULE.pdf", "p.1", "a"),
            ("kb\\Übersicht MODULE.pdf", "p.2", "b"),
            ("kb\\Safety Manual.pdf", "p.1", "c"),
            ("kb\\Other.md", "S1", "d"),
        ]);
        let pdfs = glob_docs(&idx, "*.pdf").unwrap();
        // BTreeMap sorts by UTF-8 byte order: 'S' (0x53) < 'Ü' (0xC3), so Safety sorts first.
        assert_eq!(
            pdfs,
            vec![
                ("kb\\Safety Manual.pdf".to_string(), 1),
                ("kb\\Übersicht MODULE.pdf".to_string(), 2),
            ]
        );
        let manual = glob_docs(&idx, "*MODULE*").unwrap();
        assert_eq!(manual, vec![("kb\\Übersicht MODULE.pdf".to_string(), 2)]);
        assert!(glob_docs(&idx, "*nomatch*").unwrap().is_empty());
    }

    /// The lever has to be WIRED, not merely to exist: `glob_docs` asked the same question through
    /// `iter_chunks`, which fetches every chunk's stored record to read a path off it.
    #[test]
    fn glob_docs_reads_no_stored_record() {
        let (_d, idx) = idx_with(&[
            ("a.pdf", "p.1", "x"),
            ("a.pdf", "p.2", "y"),
            ("b.md", "S1", "z"),
        ]);
        let before = crate::index::store::stored_fetch_probe::count();
        let docs = glob_docs(&idx, "**/*").unwrap();
        assert_eq!(
            crate::index::store::stored_fetch_probe::count(),
            before,
            "a question about paths must not decompress chunk text"
        );
        assert_eq!(
            docs,
            vec![("a.pdf".to_string(), 2), ("b.md".to_string(), 1)],
            "and the answer is unchanged"
        );
    }

    #[test]
    fn glob_rg_recursive_on_windows_paths() {
        let (_d, idx) = idx_with(&[
            ("top.pdf", "p.1", "a"),
            ("dir\\nested.pdf", "p.1", "b"),
            ("dir\\sub\\deep.htm", "S1", "c"),
        ]);
        let all = glob_docs(&idx, "**/*").unwrap();
        assert_eq!(all.len(), 3);
        let pdfs = glob_docs(&idx, "**/*.pdf").unwrap();
        assert_eq!(pdfs.len(), 2);
        assert!(pdfs.iter().any(|(p, _)| p == "top.pdf"));
        assert!(pdfs.iter().any(|(p, _)| p == "dir\\nested.pdf"));
    }

    #[test]
    fn glob_rg_brace_expansion() {
        let (_d, idx) = idx_with_types(&[
            ("a.pdf", "p.1", "pdf", "x"),
            ("b.htm", "S1", "htm", "x"),
            ("c.md", "S1", "md", "x"),
        ]);
        let docs = glob_docs(&idx, "*.{pdf,htm}").unwrap();
        assert_eq!(docs.len(), 2);
        assert!(docs.iter().any(|(p, _)| p == "a.pdf"));
        assert!(docs.iter().any(|(p, _)| p == "b.htm"));
    }

    #[test]
    fn glob_discovery_alias_lists_all() {
        let (_d, idx) = idx_with(&[("one.pdf", "p.1", "a"), ("two\\three.pdf", "p.1", "b")]);
        assert_eq!(glob_docs(&idx, "").unwrap().len(), 2);
        assert_eq!(glob_docs(&idx, "**/*").unwrap().len(), 2);
    }

    #[test]
    fn normalize_pattern_aliases() {
        assert_eq!(normalize_pattern(""), "**");
        assert_eq!(normalize_pattern("  **/*  "), "**");
    }

    #[test]
    fn glob_is_idempotent_to_slash_direction() {
        // Stored paths carry Windows `\`; the tools DISPLAY them that way, so a model copies
        // a `\`-path straight into a glob/scope. Both slash directions must scope identically.
        // (`\R` in the subdir separator is exactly what the old backslash-escape ate.)
        let (_d, idx) = idx_with(&[
            ("Ref Data\\Report Generator.pdf", "p.1", "a"),
            ("Ref Data\\Other.pdf", "p.1", "b"),
        ]);
        let backslash = glob_docs(&idx, "**/Ref Data\\Report Generator.pdf").unwrap();
        let forward = glob_docs(&idx, "**/Ref Data/Report Generator.pdf").unwrap();
        assert_eq!(backslash.len(), 1, "backslash glob must match one doc");
        assert_eq!(
            backslash, forward,
            "both slash directions must yield identical results"
        );
        assert_eq!(backslash[0].0, "Ref Data\\Report Generator.pdf");
    }
}
