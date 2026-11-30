//! The query `fd`'s flags parse into, and the pattern semantics they select.
//!
//! `fd`'s defaults are the contract (spec §3): the positional is a REGEX against the BASENAME with
//! smart case. `-p` moves the haystack to the whole doc key, `-g` swaps the pattern language for a
//! glob, `-F` makes it a literal, and `-s`/`-i` override smart case.

use crate::fdq::parse::SizeBound;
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
}
