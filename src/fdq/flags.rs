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
use schemars::JsonSchema;
use serde::Deserialize;

/// One `fd` invocation, before anything is compiled or resolved.
///
/// This IS the MCP argument type as well: the schema the agent sees is derived from it, and the
/// eval surfaces deserialize straight into it. One struct, so a flag cannot exist on one surface
/// and not the other. Every scalar goes through a loose deserializer, because models send `"2"`
/// for a number and `"true"` for a bool often enough that a strict schema turns a good query into
/// a protocol error.
#[derive(Debug, Default, Clone, Deserialize, JsonSchema)]
pub struct Flags {
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_string_loose"
    )]
    #[schemars(
        description = "regex matched against the NAME, smart-case (a pattern with no upper-case letter matches case-insensitively). Omit to list everything in scope."
    )]
    pub pattern: Option<String>,
    /// `fd`'s second positional: a key prefix to scope to. NOT a knowledge-base directory.
    #[serde(
        default,
        rename = "path",
        deserialize_with = "crate::json_util::deserialize_opt_string_loose"
    )]
    #[schemars(
        description = "scope to this key prefix inside the corpus, e.g. `manuals/` — fd's second positional, NOT a filesystem path"
    )]
    pub scope: Option<String>,
    #[serde(default, deserialize_with = "crate::json_util::deserialize_bool_loose")]
    #[schemars(description = "the pattern is a glob over the whole doc key, not a regex")]
    pub glob: bool,
    #[serde(default, deserialize_with = "crate::json_util::deserialize_bool_loose")]
    #[schemars(description = "match the whole doc key, not just the name")]
    pub full_path: bool,
    #[serde(default, deserialize_with = "crate::json_util::deserialize_bool_loose")]
    #[schemars(description = "force case-sensitive matching")]
    pub case_sensitive: bool,
    #[serde(default, deserialize_with = "crate::json_util::deserialize_bool_loose")]
    #[schemars(description = "force case-insensitive matching")]
    pub ignore_case: bool,
    #[serde(default, deserialize_with = "crate::json_util::deserialize_bool_loose")]
    #[schemars(description = "the pattern is a literal string, not a regex")]
    pub fixed_strings: bool,
    /// Repeatable, as in `fd`. A leading `.` is accepted and ignored.
    #[serde(
        default,
        rename = "extension",
        deserialize_with = "crate::json_util::deserialize_vec_string_loose"
    )]
    #[schemars(
        description = "keep only these extensions, read from the NAME (RTF saved as `.doc` answers `doc`, not `rtf`). Repeatable."
    )]
    pub extensions: Vec<String>,
    /// Repeatable, as in `fd`; only `f` and `d` exist here.
    #[serde(
        default,
        rename = "type",
        deserialize_with = "crate::json_util::deserialize_vec_string_loose"
    )]
    #[schemars(description = "`f` for files, `d` for folders. Repeatable; both is the default.")]
    pub kinds: Vec<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_usize_loose"
    )]
    #[schemars(description = "at most N key segments deep (cumulative, as in fd)")]
    pub max_depth: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_usize_loose"
    )]
    #[schemars(description = "at least N key segments deep")]
    pub min_depth: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_usize_loose"
    )]
    #[schemars(
        description = "exactly N key segments deep — the one depth bound that is not cumulative, for walking a tree a level at a time"
    )]
    pub exact_depth: Option<usize>,
    #[serde(
        default,
        rename = "exclude",
        deserialize_with = "crate::json_util::deserialize_vec_string_loose"
    )]
    #[schemars(description = "drop matches of these globs. Repeatable.")]
    pub excludes: Vec<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_string_loose"
    )]
    #[schemars(
        description = "changed within this duration or since this date: `1d`, `36h`, `35min`, `2weeks`, `@1699999999`, `2026-10-27`, `2026-10-27 10:00:00`. Measured back from the answer's as-of, not from wall-clock now."
    )]
    pub changed_within: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_string_loose"
    )]
    #[schemars(description = "changed before that instant (same forms as changed_within)")]
    pub changed_before: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_string_loose"
    )]
    #[schemars(
        description = "size bound, files only: `+10k` at least, `-1M` at most, `512` exactly, `+1ki` binary. Folders have no size in any source, and the answer says when it dropped them."
    )]
    pub size: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_usize_loose"
    )]
    #[schemars(description = "stop after N matches; the answer says how many it cut")]
    pub max_results: Option<usize>,
    /// `fd`'s `-1`. Terminal-only: over MCP, `max_results: 1` says the same thing, so it is not
    /// part of the wire schema.
    #[serde(skip)]
    #[schemars(skip)]
    pub first: bool,
    #[serde(
        default,
        rename = "list_details",
        deserialize_with = "crate::json_util::deserialize_bool_loose"
    )]
    #[schemars(
        description = "long format: the detail we have — kind, date, size, chunk or document count, markers. NOT `ls -l`: there are no owner or permission bits here."
    )]
    pub details: bool,
    #[serde(default, deserialize_with = "crate::json_util::deserialize_bool_loose")]
    #[schemars(description = "include notebook notes, which the default view leaves out")]
    pub include_notes: bool,
}

impl Flags {
    /// Compile and resolve into a [`Query`]. `reference_secs` is the instant every relative date
    /// bound is measured back from — the caller passes the wall clock. NOT the answer's as-of:
    /// that is when the corpus state was last written, which on an untouched corpus can be months
    /// ago, and `--changed-within 1d` has to mean the last day either way. `render` reports the
    /// as-of beside the answer and warns when it predates the window asked about.
    pub fn to_query(&self, reference_secs: u64) -> Result<Query> {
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
            (Some(s), _) => Some(WhenBound::Within(parse_when(s, reference_secs)?)),
            (_, Some(s)) => Some(WhenBound::Before(parse_when(s, reference_secs)?)),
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
    fn a_relative_date_is_measured_back_from_the_reference_instant() {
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

    #[test]
    fn stringified_primitives_deserialize_the_way_models_send_them() {
        // Models send "2" for a number and "true" for a bool often enough that a strict schema
        // turns a good query into a protocol error.
        let v = serde_json::json!({
            "pattern": "codesys",
            "path": "manuals/",
            "max_depth": "2",
            "list_details": "true",
            "extension": "pdf,md",
            "type": "d",
            "max_results": "10"
        });
        let f: Flags = serde_json::from_value(v).unwrap();
        assert_eq!(f.pattern.as_deref(), Some("codesys"));
        assert_eq!(f.scope.as_deref(), Some("manuals/"), "`path` is the scope");
        assert_eq!(f.max_depth, Some(2));
        assert!(f.details, "`list_details` is the wire name for -l");
        assert_eq!(f.extensions, vec!["pdf", "md"], "a comma list is a list");
        assert_eq!(f.kinds, vec!["d"]);
        assert_eq!(f.max_results, Some(10));
        assert!(!f.first, "-1 is terminal-only and not on the wire");
    }

    #[test]
    fn an_empty_argument_object_lists_the_whole_corpus() {
        let f: Flags = serde_json::from_value(serde_json::json!({})).unwrap();
        let q = f.to_query(AS_OF).unwrap();
        assert!(q.pattern.is_none());
        assert_eq!(q.kind, None);
        assert_eq!(q.depth, crate::fdq::query::DepthBound::default());
        assert!(!q.include_notes, "notes stay out of the default view");
    }
}
