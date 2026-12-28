use anyhow::Context;
use std::path::{Path, PathBuf};

/// Where the resolved root came from — surfaced so the CLI/MCP can warn when the choice is
/// implicit (walked up to an ancestor) instead of what the caller likely meant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootOrigin {
    /// An explicit `--path` was given; used verbatim.
    Explicit,
    /// The current directory itself held a `.glossa/`.
    Cwd,
    /// No `.glossa/` in the CWD — discovery walked UP to an ancestor's `.glossa/`.
    DiscoveredUp,
    /// No `.glossa/` anywhere up the chain; falling back to the CWD (a fresh index is created here).
    Fallback,
}

/// One named corpus root: a stable label paired with a filesystem path. For the single positional
/// root, the label is ALWAYS empty — whether the corpus was reached by discovery (no `.glossa` in
/// cwd, walked up or fell back) or given explicitly as a positional `PATH`. A label only appears
/// for a corpus attached via `--root [LABEL=]PATH`. See [`parse_root_arg`] for that token format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Root {
    /// "" for discovery and positional `PATH`; set only for a `--root` entry — a stable label
    /// persisted in keys.
    pub label: String,
    pub path: PathBuf,
}

/// Corpus roots that cannot be read, as `(label, path, reason)` — one entry per failed root.
///
/// Exists because the walker cannot answer this: a root it cannot open yields zero files and no
/// error (deliberately, so one unmounted share does not cost a multi-root index its other three
/// roots), and a FIRST index of such a root then looks exactly like an empty corpus — `added: 0`,
/// exit 0. On a re-index the empty-mount guard already holds the stale snapshot; this closes the
/// first-index case, and it is checked per root so the caller can report every failure rather than
/// stopping at the first.
///
/// `read_dir` rather than `is_dir`: it is the operation the walk will actually perform, so a
/// directory that exists but denies this user — a share mounted by another account, the common
/// shape under a service — is caught here instead of looking empty.
pub fn unreadable_roots(roots: &[Root]) -> Vec<(String, PathBuf, std::io::Error)> {
    roots
        .iter()
        .filter_map(|r| match std::fs::read_dir(&r.path) {
            Ok(_) => None,
            Err(e) => Some((r.label.clone(), r.path.clone(), e)),
        })
        .collect()
}

/// The outcome of root resolution: the chosen root, how it was chosen, and — for the nested-corpus
/// trap — the nearest `.glossa/` STRICTLY ABOVE the chosen root, if any. A second `.glossa` in the
/// ancestor chain means a server rooted higher would index this tree too (split-brain): worth a
/// warning, since it is almost never intended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRoot {
    pub root: PathBuf,
    pub origin: RootOrigin,
    pub nested_ancestor: Option<PathBuf>,
    /// The full set of corpus roots. Defaults to a single root at `root`, labeled per [`Root`]'s
    /// discovery-vs-explicit rule — back-compat for callers that only know about the single-root path.
    pub roots: Vec<Root>,
    /// Base directory for on-disk state (`.glossa/`, index, etc). Defaults to `root`.
    pub state_base: PathBuf,
}

impl ResolvedRoot {
    /// Human-readable warnings to print (to stderr) for this resolution. Empty when the root is
    /// unambiguous. Pure so it can be unit-tested without touching stderr.
    pub fn advisories(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.origin == RootOrigin::DiscoveredUp {
            out.push(format!(
                "no .glossa in the current directory — using the one discovered above at {}. \
                 If you meant to index HERE, pass `--path .` (a deleted .glossa is silently \
                 recreated in an ancestor otherwise).",
                self.root.display()
            ));
        }
        if let Some(anc) = &self.nested_ancestor {
            out.push(format!(
                "another .glossa exists above the chosen root at {} — nested corpora. A server \
                 rooted there indexes this tree too, so the CLI and MCP can drift apart.",
                anc.display()
            ));
        }
        out
    }
}

/// Walk up from `start` to the first ancestor that contains a `.glossa/` directory.
pub fn discover_root_from(start: &Path) -> Option<PathBuf> {
    let mut dir = start;
    loop {
        if dir.join(".glossa").is_dir() {
            return Some(dir.to_path_buf());
        }
        dir = dir.parent()?;
    }
}

/// The nearest `.glossa/` STRICTLY above `dir` (its parent chain), if any. Used to detect a nested
/// corpus — a `.glossa` above the one we chose.
fn ancestor_glossa_above(dir: &Path) -> Option<PathBuf> {
    let mut d = dir.parent()?;
    loop {
        if d.join(".glossa").is_dir() {
            return Some(d.to_path_buf());
        }
        d = d.parent()?;
    }
}

/// `dir` as an absolute path against `cwd`, with `.` components dropped — pure, so root resolution
/// stays testable without touching `current_dir`.
///
/// The nested-corpus check walks PARENTS, and a relative root makes that walk lie. `kb index .`
/// gave `Path::new(".").parent() == Some("")`, and `"".join(".glossa")` resolves against the
/// current directory — which is the corpus itself — so the corpus was reported as its own nested
/// ancestor, printed as `exists above the chosen root at ` with nothing after `at`. Joining `cwd`
/// is not enough on its own: `cwd.join(".")` keeps the `.`, whose parent is the corpus root, which
/// is the same false positive with a path in it. Both go away once the `.` is gone.
fn absolutised(dir: &Path, cwd: &Path) -> PathBuf {
    let joined = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        cwd.join(dir)
    };
    // Collecting components rebuilds the path without `CurDir`. `..` is left alone: resolving it
    // would need the filesystem, and it was never handled here before either.
    joined
        .components()
        .filter(|c| !matches!(c, std::path::Component::CurDir))
        .collect()
}

/// Pure core of root resolution (injectable `cwd`, so it is unit-testable without `current_dir`):
/// - explicit `Some(p)` → use it verbatim (`Explicit`), still flagging a nested ancestor;
/// - `None` → discover from `cwd` (walk up to a `.glossa/`), classifying `Cwd` vs `DiscoveredUp`,
///   or `Fallback` to `cwd` when there is no `.glossa/` anywhere.
pub fn resolve_root_from(explicit: Option<PathBuf>, cwd: &Path) -> ResolvedRoot {
    if let Some(p) = explicit {
        let nested_ancestor = ancestor_glossa_above(&absolutised(&p, cwd));
        let roots = vec![Root {
            label: String::new(),
            path: p.clone(),
        }];
        let state_base = p.clone();
        return ResolvedRoot {
            root: p,
            origin: RootOrigin::Explicit,
            nested_ancestor,
            roots,
            state_base,
        };
    }
    match discover_root_from(cwd) {
        Some(root) => {
            let origin = if root == cwd {
                RootOrigin::Cwd
            } else {
                RootOrigin::DiscoveredUp
            };
            let nested_ancestor = ancestor_glossa_above(&absolutised(&root, cwd));
            let roots = vec![Root {
                label: String::new(),
                path: root.clone(),
            }];
            let state_base = root.clone();
            ResolvedRoot {
                root,
                origin,
                nested_ancestor,
                roots,
                state_base,
            }
        }
        None => ResolvedRoot {
            root: cwd.to_path_buf(),
            origin: RootOrigin::Fallback,
            nested_ancestor: None,
            roots: vec![Root {
                label: String::new(),
                path: cwd.to_path_buf(),
            }],
            state_base: cwd.to_path_buf(),
        },
    }
}

/// A root label must not contain `:`. The per-directory map (`.glossa/dirsig`) keys a labelled
/// root's directories `c:{label}:{rel}`, so a colon inside the label makes that key ambiguous —
/// `c:a:b:c` could be label `a` or label `a:b`. Rejected where the label is born, which is the
/// only place that can still say so to the caller.
fn ensure_label_is_unambiguous(label: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        !label.contains(':'),
        "root label '{label}' contains ':', which is the separator the per-directory map uses: \
         choose a label without it"
    );
    anyhow::ensure!(
        label_is_path_safe(label),
        "root label '{label}' is not a single path segment: choose a label without '/', '\\' or \
         '..' — a key is `label/relpath`, and everything that reads one splits it at the FIRST \
         separator"
    );
    Ok(())
}

/// Whether a label is ONE ordinary path segment.
///
/// Two separate reasons, and the second is why a nested label is rejected rather than merely
/// discouraged:
///
/// 1. A label is joined onto real directories — the corpus root when a document is resolved, and
///    `.glossa/notes` when its notes mirror is, which a label RENAME moves wholesale. A label of
///    `..` addresses the directory above the one it is joined to; an absolute one ignores the base
///    entirely. So the same string decides what gets written, not only what gets read.
/// 2. **Nothing in this codebase can read a nested label back.** `split_doc_key` splits a key at the
///    FIRST `/` and compares that one segment against the configured labels, so a key written under
///    `team/docs` resolves to no root at all: the empty-mount guard stops seeing the root as
///    populated, and the orphan sweep reads its documents as belonging to a label nobody configured.
///    A label with a separator was never supported — it was merely not refused, which is worse.
///
/// Backslashes are rejected rather than interpreted: on Windows they separate components and on
/// Linux they are an ordinary character, so a label carrying one means two different trees depending
/// on where the corpus is served from.
pub fn label_is_path_safe(label: &str) -> bool {
    use std::path::Component;
    !label.contains('\\')
        && !label.contains('/')
        && Path::new(label)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

/// The labels in `roots` that no part of this crate can read back, as `(label, reason)`.
///
/// `parse_root_arg` refuses these where a root is born, and that covered the CLI and nothing else: a
/// host that builds `Root { label, path }` as a literal never passes through it, so the rule arrived
/// for an embedded host not as a refusal but as a corpus indexed under keys that resolve to no root
/// — the exact failure the rule exists to prevent. Reported by one such host.
///
/// Public so a host can refuse its own input with its own error before handing anything over, which
/// is better than any recovery glossa can perform on its behalf. The acceptance points
/// (`Freshener::new`, `Worker::spawn`, both `set_roots`) also check, because a `Vec<Root>` arriving
/// from configuration or a UI must not be able to corrupt a corpus silently.
pub fn unusable_labels(roots: &[Root]) -> Vec<(String, &'static str)> {
    let mut out = Vec::new();
    let mut seen: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for r in roots {
        if r.label.contains(':') {
            out.push((
                r.label.clone(),
                "contains ':', the separator the per-directory map uses",
            ));
        } else if !label_is_path_safe(&r.label) {
            out.push((
                r.label.clone(),
                "is not a single path segment ('/', '\\' or '..')",
            ));
        } else if !seen.insert(r.label.as_str()) {
            // Two roots under one label write the SAME keys, so one root's document silently
            // replaces the other's and whichever walked last wins. `configuration.md` has always
            // said each root needs a distinct label; nothing enforced it.
            out.push((r.label.clone(), "is used by more than one root"));
        } else if r.label.is_empty() && roots.len() > 1 {
            // The empty label means "keys with no prefix", which is unambiguous only while it is the
            // ONLY root: beside a labelled sibling, `split_doc_key` cannot tell a bare key from one
            // whose label no longer resolves, and it treats the two identically.
            out.push((
                r.label.clone(),
                "is empty, which only one root may be: bare keys are ambiguous beside labelled ones",
            ));
        }
    }
    out
}

/// Parse one `--root` / `GLOSSA_ROOTS` token. `label=path` → explicit label (trimmed); bare `path`
/// → label auto-derived from the file name (basename). Errors on empty input or an empty label
/// before `=`. Never empty-labels a `Root` here; the empty label is reserved for the back-compat
/// single positional root.
pub fn parse_root_arg(s: &str) -> anyhow::Result<Root> {
    let s = s.trim();
    anyhow::ensure!(!s.is_empty(), "empty --root token: expected [LABEL=]PATH");
    match s.split_once('=') {
        Some((label, path)) => {
            let label = label.trim().to_string();
            anyhow::ensure!(
                !label.is_empty(),
                "empty root label before '=': use LABEL=PATH"
            );
            ensure_label_is_unambiguous(&label)?;
            Ok(Root {
                label,
                path: PathBuf::from(path.trim()),
            })
        }
        None => {
            let p = PathBuf::from(s);
            let label = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            anyhow::ensure!(
                !label.is_empty(),
                "cannot derive a label from '{s}': give an explicit LABEL=PATH"
            );
            ensure_label_is_unambiguous(&label)?;
            Ok(Root { label, path: p })
        }
    }
}

/// The already-parsed multi-root inputs a caller assembles from flags/env/config, handed to the
/// shared resolver. `positional` is today's single `PATH` (empty-label root); `roots` are the
/// `--root`/`GLOSSA_ROOTS` entries (Task 1 parsed); `state_dir` is `--state-dir`/`GLOSSA_STATE_DIR`.
#[derive(Debug, Clone, Default)]
pub struct RootInputs {
    pub positional: Option<PathBuf>,
    pub roots: Vec<Root>,
    pub state_dir: Option<PathBuf>,
}

/// Pure core (injectable `cwd`). Errors — never a silent CWD fallback — when separated/multi-root
/// mode is requested (state_dir set, or ≥1 `--root`) but no corpus path is given, or when two
/// roots collide on label.
pub fn resolve_roots_from(inputs: RootInputs, cwd: &Path) -> anyhow::Result<ResolvedRoot> {
    let separated = inputs.state_dir.is_some() || !inputs.roots.is_empty();

    // Assemble the corpus roots. Precedence: explicit --root list wins; else the single positional
    // becomes the empty-label root; else (co-located, no separation) fall through to discovery.
    let roots: Vec<Root> = if !inputs.roots.is_empty() {
        inputs.roots.clone()
    } else if let Some(p) = &inputs.positional {
        vec![Root {
            label: String::new(),
            path: p.clone(),
        }]
    } else {
        Vec::new()
    };

    if separated {
        // Multi-root / state-dir is ALWAYS explicit — never a silent walk-up/CWD fallback.
        if roots.is_empty() {
            anyhow::bail!(
                "a corpus path is required in state-dir/multi-root mode: pass a positional PATH or --root [LABEL=]PATH \
                 (no current-directory fallback here, unlike the single co-located default)"
            );
        }
        let mut seen = std::collections::BTreeSet::new();
        for r in &roots {
            if !seen.insert(r.label.clone()) {
                anyhow::bail!(
                    "duplicate root label '{}' — give each --root an explicit LABEL=PATH so keys stay unique",
                    r.label
                );
            }
        }
        let primary = roots[0].path.clone();
        let state_base = inputs.state_dir.clone().unwrap_or_else(|| primary.clone());
        return Ok(ResolvedRoot {
            root: primary,
            origin: RootOrigin::Explicit,
            nested_ancestor: ancestor_glossa_above(&absolutised(&roots[0].path, cwd)),
            roots,
            state_base,
        });
    }

    // Co-located default path: identical to today (discovery/walk-up), with the single-root defaults.
    Ok(resolve_root_from(inputs.positional, cwd))
}

/// Refuse to treat a state directory as the corpus.
///
/// The destructive shape: in the split layout (`--root <share> --state-dir <local>`) a later
/// `kb <cmd> <state-dir>` that drops `--root` makes the state dir the only corpus root. `.glossa`
/// itself is skipped by the walk, and the zero-files hold in `index::store::scan_delta_at` covers
/// the empty case — but ONE indexable file under the state dir is enough to look like a populated
/// corpus, and the real documents are then pruned from the index with no warning.
///
/// The discriminator is deliberately narrow, because `state_base` DEFAULTS to the corpus root (see
/// [`resolve_roots_from`]): "the root contains `.glossa`" describes every ordinary corpus and must
/// never be the test. Two facts have to hold together:
///
/// 1. a state dir was explicitly CONFIGURED (`--state-dir` / `GLOSSA_STATE_DIR` / `[corpus]
///    state_dir`) and a corpus root resolves to that very directory. In the default layout
///    `state_dir` is `None` — the state base is derived, not configured — so this half cannot fire
///    there at all, whatever the root happens to contain.
/// 2. the index already held there describes documents that are NOT reachable under this root. That
///    keeps the legitimate co-located spelling (`--root <dir> --state-dir <dir>`, which is just the
///    default layout written out) working: its own documents do resolve under the root. A state
///    base with no index yet has nothing to destroy, so it passes too.
///
/// Known ceiling: a co-located corpus addressed with `--state-dir <itself>` whose every indexed
/// document has since been deleted from disk reads the same as the split-layout mistake, and is
/// refused. Dropping the redundant `--state-dir` is the escape hatch (state lives in the corpus
/// root by default), and the error message says so.
///
/// Deliberately NOT called from [`resolve_roots_verbose`], even though that is the one resolver
/// every binary shares. Two reasons: only the passes that WALK AND PRUNE can destroy anything (a
/// `kb search` aimed at the state dir reads a stale index and misleads, but loses nothing), and
/// `kbx` resolves through the same function while being *documented* to take the state dir as its
/// positional path — it never rebuilds the index, so guarding it would refuse the prescribed
/// workflow to prevent a hazard it does not have. The call sites are the `kb` indexing entry points
/// in `main.rs`: `Cmd::Index`, and `Cmd::Mcp` because the server's `index` tool prunes through the
/// roots it resolved at startup.
pub fn ensure_corpus_is_not_the_state_dir(
    roots: &[Root],
    state_dir: Option<&Path>,
) -> anyhow::Result<()> {
    let Some(state_dir) = state_dir else {
        return Ok(()); // default layout: no configured state dir, nothing to confuse it with
    };
    let state_abs = crate::index::store::abs_root(state_dir);
    for r in roots {
        if crate::index::store::abs_root(&r.path) != state_abs {
            continue;
        }
        let manifest = crate::index::manifest::Manifest::load(&state_abs);
        if manifest.files.is_empty() {
            continue; // no index here yet — nothing this pass could prune
        }
        if manifest
            .files
            .keys()
            .any(|k| crate::index::store::doc_file_in(roots, k).exists())
        {
            continue; // the index's own documents live here: a co-located corpus
        }
        let which = if r.label.is_empty() {
            "the corpus path".to_string()
        } else {
            format!("root '{}'", r.label)
        };
        anyhow::bail!(
            "refusing to index the state directory as a corpus: {which} resolves to {}, which is \
             also the configured --state-dir, and the index there describes {} document(s) that do \
             not exist under it. Indexing would walk the state dir as the corpus and prune the real \
             documents. Name the corpus itself: --root <corpus> --state-dir {}. (If this directory \
             really IS the corpus, drop --state-dir — state lives in the corpus root by default.)",
            state_abs.display(),
            manifest.files.len(),
            state_abs.display(),
        );
    }
    Ok(())
}

/// Reads real `current_dir`. Thin wrapper over [`resolve_roots_from`]. Resolution stays free of
/// policy: `kbx` shares this function and is meant to be aimed at a state directory, so the
/// state-dir-as-corpus refusal is wired at the `kb` indexing entry points instead — see
/// [`ensure_corpus_is_not_the_state_dir`].
pub fn resolve_roots_verbose(inputs: RootInputs) -> anyhow::Result<ResolvedRoot> {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    resolve_roots_from(inputs, &cwd)
}

/// Resolve the knowledge-base root for a command, reading the real `current_dir`. See
/// [`resolve_root_from`] for the resolution rules and [`ResolvedRoot::advisories`] for warnings.
pub fn resolve_root_verbose(explicit: Option<PathBuf>) -> ResolvedRoot {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    resolve_root_from(explicit, &cwd)
}

/// `mkdir -p `<state_base>/.glossa`, then probe-write a throwaway file — a clear, early error when
/// the state dir isn't writable (read-only mount, permissions, a network share gone stale) instead
/// of a confusing failure deep inside the index/graph writer. Idempotent; safe to call on every
/// startup/resolution.
pub fn ensure_state_writable(state_base: &Path) -> anyhow::Result<()> {
    let g = state_base.join(".glossa");
    std::fs::create_dir_all(&g).with_context(|| format!("create state dir {}", g.display()))?;
    let probe = g.join(".write_probe");
    std::fs::write(&probe, b"ok").with_context(|| {
        format!(
            "state-dir {} is not writable — index/graph/locks cannot be persisted there",
            g.display()
        )
    })?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

/// Resolve the knowledge-base root for a command:
/// - `Some(path)` → use it as-is (explicit);
/// - `None` → discover from the current dir (walk up to a `.glossa/`), else the current dir.
///
/// Thin wrapper over [`resolve_root_verbose`] that drops the origin/nesting metadata — for callers
/// that only need the path. Prefer [`resolve_root_verbose`] where warnings should be surfaced.
pub fn resolve_root(explicit: Option<PathBuf>) -> PathBuf {
    resolve_root_verbose(explicit).root
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_glossa(dir: &Path) {
        std::fs::create_dir_all(dir.join(".glossa")).unwrap();
    }

    #[test]
    fn discovers_root_from_a_subfolder() {
        let base = tempfile::tempdir().unwrap();
        mk_glossa(base.path());
        let sub = base.path().join("a").join("b");
        std::fs::create_dir_all(&sub).unwrap();
        // canonicalize to avoid Windows \\?\ / symlink mismatches in the assert
        let got = discover_root_from(&sub).unwrap();
        assert_eq!(
            std::fs::canonicalize(&got).unwrap(),
            std::fs::canonicalize(base.path()).unwrap()
        );
    }

    #[test]
    fn returns_none_when_no_glossa_anywhere() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("x");
        std::fs::create_dir_all(&sub).unwrap();
        assert!(discover_root_from(&sub).is_none());
    }

    #[test]
    fn resolve_root_keeps_explicit_path() {
        let p = PathBuf::from("some/explicit/path");
        assert_eq!(resolve_root(Some(p.clone())), p);
    }

    /// The reported symptom: `kb index .` printed
    /// `another .glossa exists above the chosen root at  — nested corpora` with NOTHING after
    /// `at`, on a corpus with no ancestor corpus at all. `Path::new(".").parent()` is `Some("")`,
    /// and `"".join(".glossa")` resolves against the current directory — the corpus itself — so
    /// the corpus was flagged as its own nested ancestor, and the empty path printed as nothing.
    ///
    /// A false warning about split-brain corpora is worse than no warning: it tells the operator
    /// to go looking for a second corpus that does not exist.
    #[test]
    fn a_relative_root_is_not_its_own_nested_ancestor() {
        let base = tempfile::tempdir().unwrap();
        mk_glossa(base.path());
        for rel in [".", "./"] {
            let r = resolve_root_from(Some(PathBuf::from(rel)), base.path());
            assert_eq!(
                r.nested_ancestor, None,
                "`{rel}` must not report the corpus as its own ancestor"
            );
            assert!(
                r.advisories().is_empty(),
                "`{rel}` warned about nothing: {:?}",
                r.advisories()
            );
        }
    }

    /// And the detection must still WORK for a relative root — silencing it would have been the
    /// easy wrong fix. A corpus inside a corpus, named relatively, still warns and names the real
    /// ancestor.
    #[test]
    fn a_relative_root_still_finds_a_real_nested_ancestor() {
        let outer = tempfile::tempdir().unwrap();
        mk_glossa(outer.path());
        let inner = outer.path().join("inner");
        std::fs::create_dir_all(&inner).unwrap();
        mk_glossa(&inner);
        // cwd is the outer corpus; the root is given as a relative child of it.
        let r = resolve_root_from(Some(PathBuf::from("inner")), outer.path());
        assert_eq!(r.nested_ancestor.as_deref(), Some(outer.path()));
        assert!(
            r.advisories().iter().any(|a| a.contains("nested corpora")),
            "the real nesting must still be reported: {:?}",
            r.advisories()
        );
    }

    #[test]
    fn cwd_with_glossa_is_cwd_origin_no_nesting() {
        let base = tempfile::tempdir().unwrap();
        mk_glossa(base.path());
        let r = resolve_root_from(None, base.path());
        assert_eq!(r.root, base.path());
        assert_eq!(r.origin, RootOrigin::Cwd);
        assert_eq!(r.nested_ancestor, None);
        assert!(r.advisories().is_empty());
    }

    #[test]
    fn discovered_up_is_flagged_and_warns() {
        // corpus/.glossa exists; run from corpus/sub (no .glossa there) → walks up.
        let corpus = tempfile::tempdir().unwrap();
        mk_glossa(corpus.path());
        let sub = corpus.path().join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let r = resolve_root_from(None, &sub);
        assert_eq!(r.root, corpus.path());
        assert_eq!(r.origin, RootOrigin::DiscoveredUp);
        assert_eq!(r.nested_ancestor, None);
        assert!(
            r.advisories()
                .iter()
                .any(|a| a.contains("discovered above")),
            "DiscoveredUp must warn: {:?}",
            r.advisories()
        );
    }

    #[test]
    fn deleted_corpus_glossa_walks_up_to_parent_and_warns() {
        // The reported trap: parent/.glossa exists, corpus/.glossa was DELETED. Running `kb index`
        // from the corpus (no --path) must NOT silently reindex into the parent without a warning.
        let parent = tempfile::tempdir().unwrap();
        mk_glossa(parent.path());
        let corpus = parent.path().join("corpus");
        std::fs::create_dir_all(&corpus).unwrap(); // corpus has NO .glossa (deleted)
        let r = resolve_root_from(None, &corpus);
        assert_eq!(r.root, parent.path(), "walks up to the parent's .glossa");
        assert_eq!(r.origin, RootOrigin::DiscoveredUp);
        assert!(!r.advisories().is_empty(), "the trap must be warned about");
    }

    #[test]
    fn explicit_root_flags_a_nested_ancestor() {
        // parent/.glossa AND parent/corpus/.glossa both exist; MCP started with --path corpus.
        let parent = tempfile::tempdir().unwrap();
        mk_glossa(parent.path());
        let corpus = parent.path().join("corpus");
        std::fs::create_dir_all(&corpus).unwrap();
        mk_glossa(&corpus);
        let r = resolve_root_from(Some(corpus.clone()), parent.path());
        assert_eq!(r.root, corpus);
        assert_eq!(r.origin, RootOrigin::Explicit);
        assert_eq!(
            r.nested_ancestor.as_deref(),
            Some(parent.path()),
            "the .glossa one level up must be reported as a nested ancestor"
        );
        assert!(
            r.advisories().iter().any(|a| a.contains("nested corpora")),
            "nested ancestor must warn: {:?}",
            r.advisories()
        );
    }

    #[test]
    fn fallback_when_no_glossa_uses_cwd() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("fresh");
        std::fs::create_dir_all(&sub).unwrap();
        let r = resolve_root_from(None, &sub);
        assert_eq!(r.root, sub);
        assert_eq!(r.origin, RootOrigin::Fallback);
        assert_eq!(r.nested_ancestor, None);
        assert!(r.advisories().is_empty());
    }

    #[test]
    fn resolved_root_defaults_are_single_empty_label_and_colocated_state() {
        let base = tempfile::tempdir().unwrap();
        mk_glossa(base.path());
        let r = resolve_root_from(None, base.path());
        assert_eq!(
            r.roots,
            vec![Root {
                label: String::new(),
                path: base.path().to_path_buf()
            }]
        );
        assert_eq!(r.state_base, base.path());
    }

    #[test]
    fn explicit_positional_stays_empty_label() {
        let base = tempfile::tempdir().unwrap();
        let corpus = base.path().join("plc");
        std::fs::create_dir_all(&corpus).unwrap();
        let r = resolve_root_from(Some(corpus.clone()), base.path());
        assert_eq!(r.origin, RootOrigin::Explicit);
        assert_eq!(
            r.roots,
            vec![Root {
                label: String::new(),
                path: corpus.clone()
            }]
        );
        assert_eq!(r.state_base, corpus);
    }

    #[test]
    fn discovery_keeps_empty_label() {
        let base = tempfile::tempdir().unwrap();
        mk_glossa(base.path());
        let r = resolve_root_from(None, base.path());
        assert_eq!(r.origin, RootOrigin::Cwd);
        assert_eq!(
            r.roots,
            vec![Root {
                label: String::new(),
                path: base.path().to_path_buf()
            }]
        );
    }

    #[test]
    fn positional_with_state_dir_stays_empty_label() {
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let corpus_named = corpus.path().join("ivk");
        std::fs::create_dir_all(&corpus_named).unwrap();
        let inputs = RootInputs {
            positional: Some(corpus_named.clone()),
            state_dir: Some(state.path().to_path_buf()),
            ..Default::default()
        };
        let r = resolve_roots_from(inputs, corpus.path()).unwrap();
        assert_eq!(
            r.roots,
            vec![Root {
                label: String::new(),
                path: corpus_named
            }]
        );
        assert_eq!(r.state_base, state.path());
    }

    #[test]
    fn parse_root_arg_labeled_and_bare() {
        let labeled = parse_root_arg("docs=/mnt/a").unwrap();
        assert_eq!(
            labeled,
            Root {
                label: "docs".into(),
                path: PathBuf::from("/mnt/a")
            }
        );
        let bare = parse_root_arg("/mnt/store/specs").unwrap();
        assert_eq!(bare.label, "specs"); // basename auto-label
        assert_eq!(bare.path, PathBuf::from("/mnt/store/specs"));
        assert_eq!(parse_root_arg("  api = /mnt/b ").unwrap().label, "api"); // trims label
    }

    #[test]
    fn parse_root_arg_rejects_empty_input_and_empty_label() {
        assert!(parse_root_arg("   ")
            .unwrap_err()
            .to_string()
            .contains("empty"));
        assert!(parse_root_arg("=/mnt/a")
            .unwrap_err()
            .to_string()
            .contains("label"));
    }

    #[test]
    fn positional_root_via_root_inputs_stays_empty_label() {
        let base = tempfile::tempdir().unwrap();
        let corpus = base.path().join("plc");
        std::fs::create_dir_all(&corpus).unwrap();
        mk_glossa(&corpus);
        let inputs = RootInputs {
            positional: Some(corpus.clone()),
            ..Default::default()
        };
        let r = resolve_roots_from(inputs, base.path()).unwrap();
        assert_eq!(r.root, corpus);
        assert_eq!(
            r.roots,
            vec![Root {
                label: String::new(),
                path: corpus.clone()
            }]
        );
        assert_eq!(r.state_base, corpus);
        assert_eq!(r.origin, RootOrigin::Explicit);
    }

    #[test]
    fn state_dir_sets_state_base_and_keeps_roots() {
        // Named subdirectory (not the tempdir's own random name) so this doesn't read as
        // coincidentally passing for an empty-label assertion.
        let corpus_tmp = tempfile::tempdir().unwrap();
        let corpus = corpus_tmp.path().join("ivk");
        std::fs::create_dir_all(&corpus).unwrap();
        let state = tempfile::tempdir().unwrap();
        let inputs = RootInputs {
            positional: Some(corpus.clone()),
            state_dir: Some(state.path().to_path_buf()),
            ..Default::default()
        };
        let r = resolve_roots_from(inputs, corpus_tmp.path()).unwrap();
        assert_eq!(r.state_base, state.path());
        assert_eq!(
            r.roots,
            vec![Root {
                label: String::new(),
                path: corpus
            }]
        );
    }

    #[test]
    fn multi_root_unifies_and_derives_state_base_from_first_when_no_state_dir() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let inputs = RootInputs {
            roots: vec![
                Root {
                    label: "docs".into(),
                    path: a.path().into(),
                },
                Root {
                    label: "specs".into(),
                    path: b.path().into(),
                },
            ],
            ..Default::default()
        };
        let r = resolve_roots_from(inputs, a.path()).unwrap();
        assert_eq!(r.roots.len(), 2);
        assert_eq!(
            r.state_base,
            a.path(),
            "no --state-dir → first root is the state base"
        );
        assert_eq!(r.root, a.path());
    }

    #[test]
    fn state_dir_without_corpus_is_a_wiring_error_not_cwd_fallback() {
        let state = tempfile::tempdir().unwrap();
        let cwd = tempfile::tempdir().unwrap();
        let inputs = RootInputs {
            state_dir: Some(state.path().to_path_buf()),
            ..Default::default()
        };
        let err = resolve_roots_from(inputs, cwd.path()).unwrap_err();
        assert!(err.to_string().contains("corpus path"), "got: {err}");
    }

    #[test]
    fn ensure_state_writable_creates_dir_and_probes() {
        let state = tempfile::tempdir().unwrap();
        ensure_state_writable(state.path()).unwrap();
        assert!(state.path().join(".glossa").is_dir());
        // Idempotent — calling again on an already-writable dir still succeeds.
        ensure_state_writable(state.path()).unwrap();
    }

    #[test]
    fn duplicate_root_labels_error() {
        let a = tempfile::tempdir().unwrap();
        let inputs = RootInputs {
            roots: vec![
                Root {
                    label: "x".into(),
                    path: a.path().into(),
                },
                Root {
                    label: "x".into(),
                    path: a.path().into(),
                },
            ],
            ..Default::default()
        };
        assert!(resolve_roots_from(inputs, a.path())
            .unwrap_err()
            .to_string()
            .contains("label"));
    }

    /// The multi-root case is the one that matters: a corpus with four roots where one is an
    /// unmounted share must report THAT root and keep the other three. Reporting per root is why
    /// this is a list rather than a bail on the first failure.
    #[test]
    fn unreadable_roots_names_each_failure_and_keeps_the_good_ones() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let roots = vec![
            Root {
                label: "docs".into(),
                path: a.path().to_path_buf(),
            },
            Root {
                label: "share".into(),
                path: a.path().join("not-mounted"),
            },
            Root {
                label: "specs".into(),
                path: b.path().to_path_buf(),
            },
            Root {
                label: "other".into(),
                path: b.path().join("also-missing"),
            },
        ];

        let bad = unreadable_roots(&roots);
        let labels: Vec<&str> = bad.iter().map(|(l, _, _)| l.as_str()).collect();
        assert_eq!(
            labels,
            vec!["share", "other"],
            "every unreadable root is named, in order, and the readable ones are absent"
        );
    }

    /// Seed `<dir>/.glossa/manifest.json` with `keys` as indexed documents, as a prior index pass
    /// would have left it. Nothing else about the index is needed: the guard reads the manifest.
    fn seed_manifest(dir: &Path, keys: &[&str]) {
        let mut m = crate::index::manifest::Manifest::default();
        for k in keys {
            m.files.insert(
                (*k).to_string(),
                crate::index::manifest::FileSig {
                    mtime_secs: 1,
                    size: 2,
                },
            );
        }
        m.save(dir).unwrap();
    }

    fn manifest_keys(dir: &Path) -> Vec<String> {
        crate::index::manifest::Manifest::load(dir)
            .files
            .keys()
            .cloned()
            .collect()
    }

    /// The data-destroying shape: split layout, then `kb <cmd> <state-dir>` with `--root` dropped.
    /// One stray indexable file in the state dir is enough to defeat the zero-files hold, so the
    /// real documents would be pruned. The resolution must fail outright, and the index it was
    /// about to destroy must still be there afterwards.
    #[test]
    fn a_corpus_root_that_is_the_configured_state_base_is_refused_and_the_documents_survive() {
        let share = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(share.path().join("a.md"), "real document").unwrap();
        std::fs::write(share.path().join("b.md"), "real document").unwrap();
        // The state dir holds the share's index — and one unrelated indexable file of its own.
        seed_manifest(state.path(), &["a.md", "b.md"]);
        std::fs::write(state.path().join("notes.md"), "stray but indexable").unwrap();

        let inputs = RootInputs {
            positional: Some(state.path().to_path_buf()),
            state_dir: Some(state.path().to_path_buf()),
            ..Default::default()
        };
        // Resolution itself stays policy-free (`kbx` shares it) — the refusal is wired at the `kb`
        // indexing entry points, and `kb_index_refuses_a_state_directory_as_the_corpus` in
        // tests/cli_it.rs is what pins THAT. Here: the predicate on the resolved roots.
        let resolved = resolve_roots_from(inputs.clone(), state.path()).unwrap();
        let err = ensure_corpus_is_not_the_state_dir(&resolved.roots, inputs.state_dir.as_deref())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("state directory") && err.contains("--root <corpus>"),
            "the refusal must name what it detected and what was probably meant: {err}"
        );
        assert_eq!(
            manifest_keys(state.path()),
            vec!["a.md".to_string(), "b.md".to_string()],
            "the real documents must still be in the index after the refusal"
        );
    }

    /// The regression guard for the trap in the obvious fix: `state_base` DEFAULTS to the corpus
    /// root, so an ordinary corpus root contains `.glossa`. Refusing on that would refuse every
    /// default-layout corpus. All three legitimate shapes here must resolve.
    #[test]
    fn a_default_layout_corpus_whose_root_contains_dot_glossa_is_never_refused() {
        let corpus = tempfile::tempdir().unwrap();
        mk_glossa(corpus.path());
        std::fs::write(corpus.path().join("a.md"), "document").unwrap();
        seed_manifest(corpus.path(), &["a.md"]);

        // 1. Default layout: no --state-dir at all. The configured state dir is None, so the guard
        //    cannot even look at what the root contains.
        let inputs = RootInputs {
            positional: Some(corpus.path().to_path_buf()),
            ..Default::default()
        };
        let r = resolve_roots_from(inputs.clone(), corpus.path()).unwrap();
        assert_eq!(r.root, corpus.path());
        assert_eq!(r.state_base, corpus.path());
        ensure_corpus_is_not_the_state_dir(&r.roots, inputs.state_dir.as_deref())
            .expect("a default-layout corpus resolves even though its root holds .glossa");

        // 2. The same layout spelled out redundantly: --state-dir pointing at the corpus itself.
        //    The index there describes documents that DO live under the root, so it is a corpus.
        let inputs = RootInputs {
            positional: Some(corpus.path().to_path_buf()),
            state_dir: Some(corpus.path().to_path_buf()),
            ..Default::default()
        };
        let r = resolve_roots_from(inputs.clone(), corpus.path()).unwrap();
        ensure_corpus_is_not_the_state_dir(&r.roots, inputs.state_dir.as_deref())
            .expect("a co-located corpus addressed as its own state dir");

        // 3. A labeled root at its own state base, with a labeled key in the manifest.
        let labeled = tempfile::tempdir().unwrap();
        std::fs::write(labeled.path().join("c.md"), "document").unwrap();
        seed_manifest(labeled.path(), &["docs/c.md"]);
        let inputs = RootInputs {
            roots: vec![Root {
                label: "docs".into(),
                path: labeled.path().to_path_buf(),
            }],
            state_dir: Some(labeled.path().to_path_buf()),
            ..Default::default()
        };
        let r = resolve_roots_from(inputs.clone(), labeled.path()).unwrap();
        ensure_corpus_is_not_the_state_dir(&r.roots, inputs.state_dir.as_deref())
            .expect("a labeled co-located corpus");
    }

    /// `kbx` is documented to take the state directory as its positional path and never rebuilds
    /// the index, so the refusal must not reach the resolver it shares with `kb`. Pins the
    /// placement, not just the predicate: resolution of the destructive shape still SUCCEEDS.
    #[test]
    fn the_shared_resolver_itself_stays_policy_free_so_kbx_can_target_a_state_dir() {
        let state = tempfile::tempdir().unwrap();
        seed_manifest(state.path(), &["a.md"]);
        let inputs = RootInputs {
            positional: Some(state.path().to_path_buf()),
            state_dir: Some(state.path().to_path_buf()),
            ..Default::default()
        };
        let r = resolve_roots_verbose(inputs).expect("the resolver applies no corpus policy");
        assert_eq!(r.root, state.path());
    }

    /// A first index into a fresh state dir has nothing to prune, so the guard must stay out of the
    /// way — otherwise setting up a split layout would be impossible.
    #[test]
    fn a_state_dir_with_no_index_yet_is_not_refused() {
        let state = tempfile::tempdir().unwrap();
        assert!(ensure_corpus_is_not_the_state_dir(
            &[Root {
                label: String::new(),
                path: state.path().to_path_buf(),
            }],
            Some(state.path())
        )
        .is_ok());
    }

    /// A root that merely lives UNDER the state base (state kept in the corpus's parent) is a sane
    /// layout, not the mistake: only an exact match is refused.
    #[test]
    fn a_root_nested_inside_the_state_base_is_not_refused() {
        let state = tempfile::tempdir().unwrap();
        let corpus = state.path().join("docs");
        std::fs::create_dir_all(&corpus).unwrap();
        std::fs::write(corpus.join("a.md"), "document").unwrap();
        seed_manifest(state.path(), &["a.md"]);
        assert!(ensure_corpus_is_not_the_state_dir(
            &[Root {
                label: String::new(),
                path: corpus,
            }],
            Some(state.path())
        )
        .is_ok());
    }

    #[test]
    fn unreadable_roots_is_empty_when_every_root_resolves() {
        let a = tempfile::tempdir().unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: a.path().to_path_buf(),
        }];
        assert!(unreadable_roots(&roots).is_empty());
    }

    #[test]
    fn a_label_containing_a_colon_is_rejected_at_root_parse_time() {
        // `dirsig` keys a labelled root's dirs `c:{label}:{rel}`, so a colon in the label makes
        // that split ambiguous. Rejected where the label is born, not worked around downstream.
        let Err(e) = parse_root_arg("we:ird=C:/x") else {
            panic!("a colon in the label must be rejected")
        };
        assert!(e.to_string().contains(':'), "{e}");
        // A colon in the PATH is ordinary on Windows and must still parse.
        assert!(parse_root_arg("ok=C:/x").is_ok());
    }

    /// `unusable_labels` judges the SET, not each label alone. Two roots under one label write the
    /// same keys, so one root's document replaces the other's and whichever walked last wins; and the
    /// empty label means "no prefix", which `split_doc_key` cannot tell from a label that no longer
    /// resolves once a labelled sibling exists. `configuration.md` promised both rules and nothing
    /// enforced either.
    #[test]
    fn unusable_labels_judges_the_whole_set() {
        let r = |label: &str, path: &str| Root {
            label: label.to_string(),
            path: PathBuf::from(path),
        };
        assert!(unusable_labels(&[r("docs", "/a"), r("specs", "/b")]).is_empty());
        assert!(
            unusable_labels(&[r("", "/a")]).is_empty(),
            "one bare root is fine"
        );

        let dup = unusable_labels(&[r("docs", "/a"), r("docs", "/b")]);
        assert_eq!(dup.len(), 1, "{dup:?}");
        assert!(dup[0].1.contains("more than one root"), "{dup:?}");

        let bare_beside_labelled = unusable_labels(&[r("", "/a"), r("docs", "/b")]);
        assert_eq!(bare_beside_labelled.len(), 1, "{bare_beside_labelled:?}");
        assert!(
            bare_beside_labelled[0].1.contains("only one root may be"),
            "{bare_beside_labelled:?}"
        );
    }

    /// A label is the first segment of every document key its root owns, and keys are JOINED onto
    /// real directories — the corpus root to read a document, `.glossa/notes` to reach its notes
    /// mirror, which a label rename moves wholesale. A label that can address the directory above
    /// the one it is joined to is therefore a write outside the corpus, so it never gets to exist.
    #[test]
    fn a_label_that_could_leave_its_own_directory_is_rejected_at_root_parse_time() {
        for bad in [
            "..=/mnt/a",
            "../up=/mnt/a",
            "a/../..=/mnt/a",
            "back\\slash=/mnt/a",
        ] {
            assert!(
                parse_root_arg(bad).is_err(),
                "{bad} must not produce a usable root"
            );
        }
        // Dots that are not a whole component are an ordinary name and must still parse.
        assert_eq!(parse_root_arg("v1..2=/mnt/a").unwrap().label, "v1..2");
        // A NESTED label is rejected too, and not for the traversal reason: `split_doc_key` splits a
        // key at the first `/` and compares one segment against the configured labels, so documents
        // written under `team/docs` resolve to no root — which the empty-mount guard reads as "this
        // root was never populated" and the orphan sweep reads as "this label is not configured".
        assert!(parse_root_arg("team/docs=/mnt/a").is_err());
    }
}
