//! The query `fd`'s flags parse into, and the pattern semantics they select.
//!
//! `fd`'s defaults are the contract (spec §3): the positional is a REGEX against the BASENAME with
//! smart case. `-p` moves the haystack to the whole doc key, `-g` swaps the pattern language for a
//! glob, `-F` makes it a literal, and `-s`/`-i` override smart case.

use crate::fdq::parse::SizeBound;
use crate::root::Root;
use anyhow::Result;
use globset::GlobMatcher;
use regex::{Regex, RegexBuilder};

/// `-s` / `-i`, and `fd`'s default: a pattern with no upper-case character matches
/// case-insensitively.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaseMode {
    #[default]
    Smart,
    Sensitive,
    Insensitive,
}

/// The pattern-shaping flags, as `fd` spells them.
#[derive(Debug, Clone, Default)]
pub struct MatchOpts {
    /// `-p, --full-path`: match the whole doc key instead of the basename.
    pub full_path: bool,
    /// `-g, --glob`: the pattern is a glob over the whole key (`src/glob.rs` semantics).
    pub glob: bool,
    /// `-F, --fixed-strings`: the pattern is a literal.
    pub fixed_strings: bool,
    pub case: CaseMode,
}

/// A compiled positional pattern. Glob mode always matches the whole key — that is what this
/// project's globs mean, and `*` crosses `/` here (`literal_separator(false)`), so `*.pdf` still
/// answers what a caller means by it.
#[derive(Debug)]
pub enum NameMatcher {
    Regex { re: Regex, full_path: bool },
    Glob(GlobMatcher),
}

impl NameMatcher {
    pub fn new(pattern: &str, opts: MatchOpts) -> Result<Self> {
        let insensitive = match opts.case {
            CaseMode::Smart => !pattern.chars().any(char::is_uppercase),
            CaseMode::Sensitive => false,
            CaseMode::Insensitive => true,
        };
        if opts.glob {
            return Ok(Self::Glob(crate::glob::compile_glob_with_case(
                pattern,
                insensitive,
            )?));
        }
        let src = if opts.fixed_strings {
            regex::escape(pattern)
        } else {
            pattern.to_string()
        };
        let re = RegexBuilder::new(&src)
            .case_insensitive(insensitive)
            .build()
            .map_err(|e| anyhow::anyhow!("invalid regex pattern '{pattern}': {e}"))?;
        Ok(Self::Regex {
            re,
            full_path: opts.full_path,
        })
    }

    pub fn matches(&self, doc_key: &str) -> bool {
        match self {
            Self::Regex { re, full_path } => re.is_match(if *full_path {
                doc_key
            } else {
                basename(doc_key)
            }),
            Self::Glob(m) => crate::glob::path_matches(m, doc_key),
        }
    }
}

/// The key's last `/` segment — what `fd` calls the file name.
pub fn basename(key: &str) -> &str {
    key.rsplit_once('/').map_or(key, |(_, b)| b)
}

/// The basename's extension, without the dot, or `""` when it has none. Answers `-e`, which the
/// stored `file_type` cannot: that records what was really READ (`"rtf"` for RTF saved as `.doc`,
/// `"txt"` for an extensionless file), not what the name says.
pub fn ext_of(key: &str) -> &str {
    let name = basename(key);
    match name.rfind('.') {
        Some(i) if i > 0 => &name[i + 1..],
        _ => "",
    }
}

/// `-t f` / `-t d`. The two sources are different maps, not a filter over one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum EntryKind {
    File,
    Dir,
}

/// `--changed-within` / `--changed-before`, as an absolute epoch-seconds bound plus the side of it
/// the flag asked for. Resolved against the answer's as-of, never wall-clock `now` (spec §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhenBound {
    Within(u64),
    Before(u64),
}

/// `-d/--max-depth`, `--min-depth`, `--exact-depth`. `fd`'s `-d` is cumulative; `--exact-depth`
/// is the one that is not.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DepthBound {
    pub min: Option<usize>,
    pub max: Option<usize>,
    pub exact: Option<usize>,
}

/// Everything one `fd` invocation asks for. Fields are public: the CLI verb lives in another
/// target and builds one directly, and every field is an independent filter, so there is no
/// invalid combination a constructor would protect.
#[derive(Debug, Default)]
pub struct Query {
    pub pattern: Option<NameMatcher>,
    pub path_scope: Option<String>,
    pub exts: Vec<String>,
    pub excludes: Vec<GlobMatcher>,
    pub kind: Option<EntryKind>,
    pub depth: DepthBound,
    pub when: Option<WhenBound>,
    pub size: Option<SizeBound>,
    pub max_results: Option<usize>,
    pub include_notes: bool,
    pub details: bool,
}

/// The key's depth in `fd`'s sense: how many path segments remain once the root label is stripped,
/// so one tree answers `-d 2` identically mounted bare or as `--root L=…`. The corpus root itself
/// is depth 0 — `""` for a bare root, the label alone for a labelled one.
pub fn key_depth(key: &str, roots: &[Root]) -> usize {
    if key.is_empty() || roots.iter().any(|r| !r.label.is_empty() && r.label == key) {
        return 0;
    }
    let (_, rel) = crate::index::store::split_doc_key(key, roots);
    if rel.is_empty() {
        0
    } else {
        rel.split('/').count()
    }
}

/// `-d/--max-depth` is cumulative — every level up to N — `--min-depth` is its floor, and
/// `--exact-depth` is one level only. That last distinction is `fd`'s own, and it is what lets a
/// caller walk down level by level without re-printing everything above.
pub fn depth_allows(bound: &DepthBound, depth: usize) -> bool {
    if let Some(e) = bound.exact {
        return depth == e;
    }
    bound.min.is_none_or(|m| depth >= m) && bound.max.is_none_or(|m| depth <= m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_positional_is_a_regex_over_the_basename_with_smart_case() {
        let m = NameMatcher::new("codesys", MatchOpts::default()).unwrap();
        assert!(m.matches("Runtime/Codesys/CODESYS Control V3 Manual.pdf"));
        // A directory carrying the word is NOT a basename match.
        assert!(!m.matches("Runtime/Codesys/readme.txt"));
    }

    #[test]
    fn an_upper_case_character_turns_smart_case_off() {
        let m = NameMatcher::new("CODESYS", MatchOpts::default()).unwrap();
        assert!(m.matches("a/CODESYS Control.pdf"));
        assert!(!m.matches("a/codesys control.pdf"));
    }

    #[test]
    fn case_flags_override_smart_case_both_ways() {
        let s = NameMatcher::new(
            "codesys",
            MatchOpts {
                case: CaseMode::Sensitive,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!s.matches("a/CODESYS Control.pdf"), "-s must miss");
        assert!(s.matches("a/codesys control.pdf"));

        let i = NameMatcher::new(
            "CODESYS",
            MatchOpts {
                case: CaseMode::Insensitive,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(i.matches("a/codesys control.pdf"), "-i must hit");
    }

    #[test]
    fn full_path_mode_matches_the_whole_key() {
        let m = NameMatcher::new(
            "codesys",
            MatchOpts {
                full_path: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(m.matches("Runtime/Codesys/readme.txt"));
    }

    #[test]
    fn glob_and_fixed_string_modes_replace_the_regex() {
        let g = NameMatcher::new(
            "*.pdf",
            MatchOpts {
                glob: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(g.matches("Runtime/Codesys/manual.pdf"));
        assert!(!g.matches("Runtime/Codesys/readme.txt"));
        // A lower-case glob is smart-case too, as in fd.
        assert!(g.matches("Runtime/Codesys/MANUAL.PDF"));

        // `(` is a regex error and a perfectly ordinary character in a filename.
        let f = NameMatcher::new(
            "(",
            MatchOpts {
                fixed_strings: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(f.matches("a/report(1).pdf"));
        assert!(!f.matches("a/report.pdf"));
    }

    #[test]
    fn an_invalid_regex_is_a_rejected_query_not_a_panic_and_not_empty() {
        let Err(e) = NameMatcher::new("(", MatchOpts::default()) else {
            panic!("an unbalanced group must be rejected");
        };
        assert!(e.to_string().contains("regex"), "{e}");
    }

    #[test]
    fn extension_comes_from_the_basename_not_from_file_type() {
        // `file_type` is "rtf" for RTF saved as .doc and "txt" for an extensionless file, so it
        // cannot answer -e. Multiple dots take the last segment; no dot means no extension.
        assert!(ext_of("a/report.final.PDF").eq_ignore_ascii_case("pdf"));
        assert_eq!(ext_of("a/README"), "");
        assert_eq!(ext_of("a.b/README"), "", "a dot in a DIRECTORY is not one");
        assert_eq!(ext_of("a/.hidden"), "", "a leading dot is not an extension");
    }

    fn root(label: &str) -> crate::root::Root {
        crate::root::Root {
            label: label.to_string(),
            path: std::path::PathBuf::from("/x"),
        }
    }

    #[test]
    fn depth_is_label_independent() {
        // The same tree mounted bare and as `--root L=...` must answer `-d 2` identically.
        let bare = vec![root("")];
        let labelled = vec![root("L")];
        assert_eq!(key_depth("sub/a.md", &bare), 2);
        assert_eq!(key_depth("L/sub/a.md", &labelled), 2);
        assert_eq!(key_depth("sub", &bare), 1);
        assert_eq!(key_depth("L/sub", &labelled), 1);
        // A labelled root's own directory IS the root.
        assert_eq!(key_depth("L", &labelled), 0);
        assert_eq!(key_depth("", &bare), 0);
    }

    #[test]
    fn exact_depth_is_not_cumulative_while_max_depth_is() {
        let max2 = DepthBound {
            max: Some(2),
            ..Default::default()
        };
        assert!(depth_allows(&max2, 1), "-d is cumulative");
        assert!(depth_allows(&max2, 2));
        assert!(!depth_allows(&max2, 3));

        let exact2 = DepthBound {
            exact: Some(2),
            ..Default::default()
        };
        assert!(!depth_allows(&exact2, 1), "--exact-depth is not");
        assert!(depth_allows(&exact2, 2));
        assert!(!depth_allows(&exact2, 3));

        let min2 = DepthBound {
            min: Some(2),
            ..Default::default()
        };
        assert!(!depth_allows(&min2, 1));
        assert!(depth_allows(&min2, 3));
    }
}
