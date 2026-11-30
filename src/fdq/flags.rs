//! `fd`'s flag set as plain data, and the one translation into a [`Query`].
//!
//! Both surfaces fill this: the CLI verb from clap, the MCP tool from its JSON arguments. Sharing
//! the translation is what keeps the two halves answering identically — the same contract
//! alignment `read` and `search` already have.

use crate::fdq::parse::{parse_size, parse_when};
use crate::fdq::query::{
    CaseMode, DepthBound, EntryKind, MatchOpts, NameMatcher, Query, WhenBound,
};
use anyhow::{bail, Result};

/// One `fd` invocation, before anything is compiled or resolved.
#[derive(Debug, Default, Clone)]
pub struct Flags {
    pub pattern: Option<String>,
    /// `fd`'s second positional: a key prefix to scope to. NOT a knowledge-base directory.
    pub scope: Option<String>,
    pub glob: bool,
    pub full_path: bool,
    pub case_sensitive: bool,
    pub ignore_case: bool,
    pub fixed_strings: bool,
    /// Repeatable, as in `fd`. A leading `.` is accepted and ignored.
    pub extensions: Vec<String>,
    /// Repeatable, as in `fd`; only `f` and `d` exist here.
    pub kinds: Vec<String>,
    pub max_depth: Option<usize>,
    pub min_depth: Option<usize>,
    pub exact_depth: Option<usize>,
    pub excludes: Vec<String>,
    pub changed_within: Option<String>,
    pub changed_before: Option<String>,
    pub size: Option<String>,
    pub max_results: Option<usize>,
    pub first: bool,
    pub details: bool,
    pub include_notes: bool,
}

impl Flags {
    /// Compile and resolve into a [`Query`]. `as_of_secs` is the answer's as-of, which every
    /// relative date bound is measured back from — never wall-clock `now`.
    pub fn to_query(&self, as_of_secs: u64) -> Result<Query> {
        if self.case_sensitive && self.ignore_case {
            bail!("-s and -i contradict each other: give one");
        }
        if self.changed_within.is_some() && self.changed_before.is_some() {
            bail!(
                "--changed-within and --changed-before cannot be combined: ask for one side of \
                 one instant"
            );
        }

        let case = if self.case_sensitive {
            CaseMode::Sensitive
        } else if self.ignore_case {
            CaseMode::Insensitive
        } else {
            CaseMode::Smart
        };
        let pattern = match &self.pattern {
            Some(p) => Some(NameMatcher::new(
                p,
                MatchOpts {
                    full_path: self.full_path,
                    glob: self.glob,
                    fixed_strings: self.fixed_strings,
                    case,
                },
            )?),
            None => None,
        };

        let when = match (&self.changed_within, &self.changed_before) {
            (Some(s), _) => Some(WhenBound::Within(parse_when(s, as_of_secs)?)),
            (_, Some(s)) => Some(WhenBound::Before(parse_when(s, as_of_secs)?)),
            _ => None,
        };

        Ok(Query {
            pattern,
            path_scope: self.scope.clone().filter(|s| !s.is_empty()),
            exts: self
                .extensions
                .iter()
                .map(|e| e.trim_start_matches('.').to_string())
                .collect(),
            excludes: self
                .excludes
                .iter()
                .map(|g| crate::glob::compile_glob(g))
                .collect::<Result<Vec<_>>>()?,
            kind: parse_kinds(&self.kinds)?,
            depth: DepthBound {
                min: self.min_depth,
                max: self.max_depth,
                exact: self.exact_depth,
            },
            when,
            size: match &self.size {
                Some(s) => Some(parse_size(s)?),
                None => None,
            },
            max_results: if self.first {
                Some(1)
            } else {
                self.max_results
            },
            include_notes: self.include_notes,
            details: self.details,
        })
    }
}

/// `-t`, repeatable. Asking for both kinds is the default, so it narrows to nothing.
fn parse_kinds(kinds: &[String]) -> Result<Option<EntryKind>> {
    let mut want_file = false;
    let mut want_dir = false;
    for k in kinds {
        match k.trim().to_ascii_lowercase().as_str() {
            "f" | "file" => want_file = true,
            "d" | "dir" | "directory" => want_dir = true,
            other => bail!(
                "unknown --type '{other}': this view has files (f) and folders (d) only. There \
                 is no symlink, executable or empty type, because it answers from the index and \
                 the maps beside it and never touches the filesystem"
            ),
        }
    }
    Ok(match (want_file, want_dir) {
        (true, false) => Some(EntryKind::File),
        (false, true) => Some(EntryKind::Dir),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fdq::parse::SizeBound;

    const AS_OF: u64 = 1_700_000_000;

    fn flags() -> Flags {
        Flags::default()
    }

    #[test]
    fn contradictory_case_flags_are_rejected() {
        let f = Flags {
            case_sensitive: true,
            ignore_case: true,
            ..flags()
        };
        let Err(e) = f.to_query(AS_OF) else {
            panic!("-s with -i must be rejected")
        };
        assert!(e.to_string().contains("contradict"), "{e}");
    }

    #[test]
    fn an_unknown_type_names_the_two_we_have_and_why() {
        let f = Flags {
            kinds: vec!["l".to_string()],
            ..flags()
        };
        let Err(e) = f.to_query(AS_OF) else {
            panic!("fd's -t l must be rejected: we hold no symlinks")
        };
        let msg = e.to_string();
        assert!(
            msg.contains("files (f)") && msg.contains("folders (d)"),
            "{msg}"
        );
        assert!(msg.contains("never touches the filesystem"), "{msg}");
    }

    #[test]
    fn asking_for_both_types_is_the_default_not_an_empty_answer() {
        let f = Flags {
            kinds: vec!["f".to_string(), "d".to_string()],
            ..flags()
        };
        assert_eq!(f.to_query(AS_OF).unwrap().kind, None);
    }

    #[test]
    fn both_date_bounds_at_once_is_refused_rather_than_half_applied() {
        let f = Flags {
            changed_within: Some("1d".to_string()),
            changed_before: Some("2d".to_string()),
            ..flags()
        };
        let Err(e) = f.to_query(AS_OF) else {
            panic!("a window is not supported, and must not silently become one side")
        };
        assert!(e.to_string().contains("cannot be combined"), "{e}");
    }

    #[test]
    fn a_relative_date_is_measured_from_the_as_of_not_from_now() {
        let f = Flags {
            changed_within: Some("1d".to_string()),
            ..flags()
        };
        let q = f.to_query(AS_OF).unwrap();
        assert_eq!(q.when, Some(WhenBound::Within(AS_OF - 86_400)));
    }

    #[test]
    fn a_leading_dot_on_an_extension_is_accepted() {
        let f = Flags {
            extensions: vec![".pdf".to_string(), "md".to_string()],
            ..flags()
        };
        assert_eq!(f.to_query(AS_OF).unwrap().exts, vec!["pdf", "md"]);
    }

    #[test]
    fn first_is_max_results_one() {
        let f = Flags {
            first: true,
            max_results: Some(50),
            ..flags()
        };
        assert_eq!(f.to_query(AS_OF).unwrap().max_results, Some(1));
    }

    #[test]
    fn an_unparseable_size_or_glob_is_a_rejected_query() {
        let f = Flags {
            size: Some("10d".to_string()),
            ..flags()
        };
        assert!(f.to_query(AS_OF).is_err(), "a time unit is not a size");
        let f = Flags {
            size: Some("+1k".to_string()),
            ..flags()
        };
        assert_eq!(
            f.to_query(AS_OF).unwrap().size,
            Some(SizeBound::AtLeast(1_000))
        );
        let f = Flags {
            excludes: vec!["[".to_string()],
            ..flags()
        };
        assert!(f.to_query(AS_OF).is_err(), "an invalid glob must be named");
    }

    #[test]
    fn an_empty_scope_is_no_scope() {
        let f = Flags {
            scope: Some(String::new()),
            ..flags()
        };
        assert_eq!(f.to_query(AS_OF).unwrap().path_scope, None);
    }
}
