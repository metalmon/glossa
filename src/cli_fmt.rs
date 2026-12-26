use crate::graph::store::{Edge, Node};
use indicatif::{ProgressBar, ProgressStyle};
use std::io::IsTerminal;
use std::path::Path;

/// The bar a log line must step around, if there is one.
///
/// A `tracing` subscriber writes to stderr and knows nothing about indicatif, so an `info!` fired
/// during a pass lands ON TOP of a live bar and tears it — observed as
/// `⠙ scanning 00:00:00    INFO glossa::index::store: scanning directories for changes roots=1`.
/// Suppressing the library's own `eprintln!` progress (which the indexing pass does when a progress
/// sink is attached) does nothing about this: the log is a different writer with a different
/// consumer, and the line in question exists BECAUSE an embedded host could not tell a long healthy
/// pass from a stuck one. So the log keeps its line and the bar steps aside for it.
static ACTIVE_BAR: std::sync::RwLock<Option<ProgressBar>> = std::sync::RwLock::new(None);

/// Publish (or clear) the bar that [`BarAwareStderr`] steps around. Call it with the bar before the
/// work starts and with `None` after `finish_and_clear`; leaving a finished bar published is not
/// unsafe, only pointless — `suspend` on a finished bar is a plain write.
pub fn set_active_bar(pb: Option<ProgressBar>) {
    if let Ok(mut g) = ACTIVE_BAR.write() {
        *g = pb;
    }
}

/// The subscriber's writer: stderr, but through the active bar's `suspend` when one is published.
///
/// `suspend` clears the bar, runs the write, and redraws — which is indicatif's own answer to this
/// and the only one that keeps both outputs intact. With no bar published, or a hidden one (not a
/// TTY), it is an ordinary stderr write.
#[derive(Clone, Copy)]
pub struct BarAwareStderr;

impl std::io::Write for BarAwareStderr {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let bar = ACTIVE_BAR.read().ok().and_then(|g| g.clone());
        match bar {
            // `suspend` takes the bar's own lock; the closure only writes, so it cannot re-enter.
            Some(pb) => pb.suspend(|| std::io::stderr().write(buf)),
            None => std::io::stderr().write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        std::io::stderr().flush()
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for BarAwareStderr {
    type Writer = Self;
    fn make_writer(&'a self) -> Self::Writer {
        *self
    }
}

/// The braille spinner frames every bar in this module uses. One const because there are three
/// styles now and a fourth would otherwise be a fourth copy of the same ten strings.
const TICKS: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Re-aim an existing [`progress_bar`] at a new phase: `label` becomes the prefix, `total` becomes
/// the denominator, and the position restarts at 0.
///
/// `total = None` swaps in a template WITHOUT `[{pos}/{len}]`, which is the whole reason this is a
/// function. indicatif renders an unset length as `0/0` rather than omitting it, so a phase that
/// cannot know its denominator — an indexing pass's walk, which is what discovers how many files
/// there are — would otherwise sit at `[0/0]` and read as broken. Same switch
/// [`progress_bar_bytes`] already makes for a download with no `Content-Length`.
///
/// A hidden bar (not a TTY) takes all of this and draws nothing, so callers never branch.
pub fn set_phase(pb: &ProgressBar, label: &str, total: Option<u64>) {
    let template = if total.is_some() {
        "{spinner:.white} {prefix} [{pos}/{len}] {wide_bar:.white} {elapsed_precise}{msg}"
    } else {
        "{spinner:.white} {prefix} {elapsed_precise}{msg}"
    };
    pb.set_style(
        ProgressStyle::with_template(template)
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .tick_strings(TICKS),
    );
    pb.set_prefix(label.to_string());
    pb.set_length(total.unwrap_or(0));
    pb.set_position(0);
}

/// The one canonical progress bar for the whole toolkit (kbx + kb). Braille spinner + width-adaptive
/// `{wide_bar}`, steady 90ms tick. Returns a hidden bar when `no_progress` or stderr isn't a TTY, so
/// callers never branch. Callers set their own `{prefix}` (stage word) and drive `{msg}`/`inc`.
pub fn progress_bar(len: u64, no_progress: bool) -> ProgressBar {
    if no_progress || !std::io::stderr().is_terminal() {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new(len);
    pb.set_style(
        ProgressStyle::with_template(
            "{spinner:.white} {prefix} [{pos}/{len}] {wide_bar:.white} {elapsed_precise}{msg}",
        )
        .unwrap_or_else(|_| ProgressStyle::default_bar())
        .tick_strings(TICKS),
    );
    pb.enable_steady_tick(std::time::Duration::from_millis(90));
    pb
}

/// [`progress_bar`]'s byte-counting sibling, for a download rather than a count of items: same
/// spinner, same tick, same hidden-when-not-a-TTY contract, but `{bytes}/{total_bytes}` and a rate.
/// `len = None` means the server sent no `Content-Length`, so the bar shows bytes-so-far with no
/// total instead of pretending to know one.
///
/// Separate function rather than a parameter because the template differs; keeping both here is
/// what stops a third style appearing somewhere else in the toolkit.
pub fn progress_bar_bytes(len: Option<u64>, no_progress: bool) -> ProgressBar {
    if no_progress || !std::io::stderr().is_terminal() {
        return ProgressBar::hidden();
    }
    let pb = match len {
        Some(n) => ProgressBar::new(n),
        None => ProgressBar::new_spinner(),
    };
    let template = if len.is_some() {
        "{spinner:.white} {prefix} [{bytes}/{total_bytes}] {wide_bar:.white} {bytes_per_sec} {elapsed_precise}{msg}"
    } else {
        "{spinner:.white} {prefix} {bytes} {bytes_per_sec} {elapsed_precise}{msg}"
    };
    pb.set_style(
        ProgressStyle::with_template(template)
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .tick_strings(TICKS),
    );
    pb.enable_steady_tick(std::time::Duration::from_millis(90));
    pb
}

/// True when stdout is an interactive terminal and color isn't disabled via NO_COLOR.
pub fn use_color() -> bool {
    std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

fn paint(code: &str, s: &str) -> String {
    if use_color() {
        format!("\x1b[{code}m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}
pub fn dim(s: &str) -> String {
    paint("2", s)
}
pub fn cyan(s: &str) -> String {
    paint("36", s)
}
pub fn bold(s: &str) -> String {
    paint("1", s)
}
pub fn magenta(s: &str) -> String {
    paint("35", s)
}
pub fn green(s: &str) -> String {
    paint("32", s)
}

/// Human-readable elapsed duration for CLI summaries (`1.23s`, `2m 05.1s`).
pub fn format_elapsed(d: std::time::Duration) -> String {
    let secs = d.as_secs_f64();
    if secs < 60.0 {
        format!("{secs:.2}s")
    } else {
        let mins = (secs / 60.0).floor() as u64;
        let rem = secs - (mins as f64) * 60.0;
        format!("{mins}m {rem:04.1}s")
    }
}

/// Suffix for a no-match hint: ` — did you mean: "a", "b"?` or "" when empty.
pub fn format_did_you_mean(candidates: &[String]) -> String {
    if candidates.is_empty() {
        String::new()
    } else {
        format!(
            " — did you mean: {}?",
            candidates
                .iter()
                .map(|l| format!("\"{l}\""))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

/// Query tokens to highlight in snippets: alphanumeric runs of length ≥ 2.
fn query_terms(q: &str) -> Vec<String> {
    q.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 2)
        .map(|t| t.to_string())
        .collect()
}

/// Wrap every case-insensitive occurrence of any `term` in `text` using `wrap`. Pure (no TTY),
/// so it is unit-testable; the color wrapper is applied by `highlight`.
fn highlight_with(text: &str, terms: &[String], wrap: impl Fn(&str) -> String) -> String {
    // Case-insensitive matching needs byte offsets that line up between `text` and its lowercase
    // form; bail (no highlight) if lowercasing changes the byte length (rare: ß, İ, …).
    let lower = text.to_lowercase();
    if terms.is_empty() || lower.len() != text.len() {
        return text.to_string();
    }
    let mut marked = vec![false; text.len()];
    for t in terms {
        let tl = t.to_lowercase();
        if tl.len() < 2 {
            continue;
        }
        let mut start = 0;
        while let Some(pos) = lower[start..].find(&tl) {
            let s = start + pos;
            let e = s + tl.len();
            for b in marked.iter_mut().take(e).skip(s) {
                *b = true;
            }
            start = e;
        }
    }
    let mut out = String::new();
    let mut i = 0;
    while i < text.len() {
        let s = i;
        let on = marked[i];
        while i < text.len() && marked[i] == on {
            i += 1;
        }
        let run = &text[s..i]; // run boundaries are term-aligned → valid char boundaries
        if on {
            out.push_str(&wrap(run));
        } else {
            out.push_str(run);
        }
    }
    out
}

/// Highlight query terms in a snippet (bold red), only when color is enabled.
fn highlight(text: &str, terms: &[String]) -> String {
    if use_color() {
        highlight_with(text, terms, |m| paint("1;31", m))
    } else {
        text.to_string()
    }
}

/// True when stdout is an interactive terminal (independent of NO_COLOR — used for format choice).
pub fn stdout_is_tty() -> bool {
    std::io::stdout().is_terminal()
}

/// One search hit prepared for the pretty (log-line) view.
pub struct DisplayHit {
    pub file: String,     // path shown to the human (relative to root if possible)
    pub location: String, // display label: heading | "(no-text)" | "" (p.N pages are dropped upstream)
    pub snippet: String,
    pub score: Option<f32>, // Some for --rank
    /// Chunk ordinal, when known. `Some` → the pretty view leads the hit with the copy-ready
    /// `path#ord` token that `kb read` consumes (same contract as the MCP tools). Both the index
    /// search and `--scan` carry one (per-document, 1-based); `None` only when a caller has no
    /// chunk to address at all.
    pub ord: Option<u64>,
    /// Other places holding byte-identical text that this hit stands in for, as `path#ord` tokens
    /// (see `RankedHit::same_text`). Rendered in the PRETTY view only: `--format rg` is a
    /// grep-compatibility contract, so an extra line there would break a downstream `| wc -l`.
    pub same_text: Vec<String>,
}

/// Render results as two-line entries — `#N  score  path  · loc`, then the snippet indented below —
/// so long paths never collide with the snippet. `score` is shown first (for `--rank`). The `#N` is
/// the result number for `kb read <#>` and always counts from the most relevant hit (`#1`).
///
/// When `reverse` is true (used for `--rank`), entries print worst-first so the **most relevant hit
/// sits last, right above the prompt** — no scrolling up — and the footer moves to the top. `#1` still
/// labels the best hit. Empty → "no results".
pub fn render_search_pretty(hits: &[DisplayHit], reverse: bool, query: &str) -> String {
    if hits.is_empty() {
        return "no results".to_string();
    }
    let total = hits.len();
    let idx_w = total.to_string().len();
    let terms = query_terms(query);
    let footer = dim(&format!("{total} results · kb read <#> to open"));

    let entry = |i: usize, h: &DisplayHit| -> String {
        // Line 1: #N  [score]  path   (path kept alone so a long path can't orphan the location)
        let mut l1 = dim(&format!("#{:<w$}", i + 1, w = idx_w));
        l1.push_str("  ");
        if let Some(s) = h.score {
            l1.push_str(&cyan(&format!("{s:.3}")));
            l1.push_str("  ");
        }
        l1.push_str(&magenta(&h.file));
        // Append the chunk ordinal so line 1 is the copy-ready `path#ord` token to paste into
        // `kb read` (mirrors the MCP tools).
        if let Some(o) = h.ord {
            l1.push_str(&magenta(&format!("#{o}")));
        }
        // Line 2: indented  location  snippet (with the matched term highlighted).
        let mut l2 = String::from("    ");
        if !h.location.is_empty() {
            l2.push_str(&green(&h.location));
            l2.push_str("  ");
        }
        l2.push_str(&highlight(h.snippet.trim(), &terms));
        // Line 3, only when this hit collapsed byte-identical copies: the same words live in those
        // places too, and a reader deciding WHICH to cite needs to know they exist. Without it the
        // window silently shows one of several equally correct answers.
        if h.same_text.is_empty() {
            return format!("{l1}\n{l2}\n\n");
        }
        let also = dim(&format!("    same text: {}", h.same_text.join(", ")));
        format!("{l1}\n{l2}\n{also}\n\n")
    };

    let mut out = String::new();
    if reverse {
        out.push_str(&footer);
        out.push_str("\n\n");
        for (i, h) in hits.iter().enumerate().rev() {
            out.push_str(&entry(i, h));
        }
        // Drop the trailing blank line so the best hit sits right above the prompt.
        while out.ends_with('\n') {
            out.pop();
        }
        out.push('\n');
    } else {
        for (i, h) in hits.iter().enumerate() {
            out.push_str(&entry(i, h));
        }
        out.push_str(&footer);
        out.push('\n');
    }
    out
}

/// Display name for a hit — the copy-ready path the reader consumes, so it MUST round-trip.
///
/// `p` is normally the index/graph canonical key: already corpus-root-relative with forward slashes
/// (see `index::store::rel_key`). That is the exact ref `kb read`/the MCP tools take, so a relative
/// key is returned verbatim — never shortened to the file name, which would drop the directory
/// prefix (e.g. `sub/doc.pdf` → `doc.pdf`) and break the printed `path#ord` round-trip.
pub fn rel_file(root: &Path, p: &str) -> String {
    let pp = Path::new(p);
    if pp.is_relative() {
        return p.to_string();
    }
    // Absolute (rare here): show it relative to the root when it lives under it, matching the
    // canonical forward-slash form; otherwise keep the whole path — a foreign path is still a valid
    // ref, and truncating to the file name would again break the round-trip.
    match pp.strip_prefix(root) {
        Ok(r) => r.display().to_string().replace('\\', "/"),
        Err(_) => p.to_string(),
    }
}

/// The location label worth showing beside a hit or in a read header. Now that the ordinal
/// (`path#ord`) is the chunk's address and `location` is just a display label, a `p.N` page label
/// is a label like any other — it used to be stripped here on the theory that it duplicated the
/// `#ord` already in the ref, but that argument belonged to the world where the two were different
/// addresses for the same thing. `None` means "nothing to show" (an empty label — e.g. a
/// heading-less chunk); callers put it in the label slot via `.unwrap_or("")`.
pub fn display_location(location: &str) -> Option<&str> {
    (!location.is_empty()).then_some(location)
}

/// How a persisted hit was found — the resolver `kb read <n>` must use to read it back. Written
/// into the TSV's third column as exactly `"index"` / `"scan"` (lowercase): a serialization format,
/// not a UI string, so an unrecognized value is a parse error, never a default — a record we can't
/// read is safer than one we misread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitSource {
    Index,
    Scan,
}

impl std::fmt::Display for HitSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HitSource::Index => "index",
            HitSource::Scan => "scan",
        })
    }
}

impl std::str::FromStr for HitSource {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "index" => Ok(HitSource::Index),
            "scan" => Ok(HitSource::Scan),
            _ => Err(()),
        }
    }
}

/// One persisted `last_search` hit: which document, which chunk ordinal within it, and how it was
/// found — the fact `kb read <n>` needs to resolve it, instead of guessing from the shape of a
/// second column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LastHit {
    pub path: String,
    pub ord: u64,
    pub source: HitSource,
}

/// Persist the ordered hits so `kb read <#>` can resolve them later — each one carries not just
/// its chunk ordinal but HOW it was found, so the read side branches on a recorded fact instead of
/// guessing from the shape of the ordinal column.
///
/// `root` is the **state base** (where `.glossa` lives), not necessarily the corpus root — the two
/// coincide today (co-located CLI), but callers must pass the resolved state base once `--state-dir`
/// lands so this keeps writing beside the index/graph rather than into the corpus.
pub fn write_last_search(root: &Path, records: &[LastHit]) -> std::io::Result<()> {
    let dir = root.join(".glossa");
    std::fs::create_dir_all(&dir)?;
    let mut s = String::new();
    for r in records {
        s.push_str(&r.path);
        s.push('\t');
        s.push_str(&r.ord.to_string());
        s.push('\t');
        s.push_str(&r.source.to_string());
        s.push('\n');
    }
    std::fs::write(dir.join("last_search.tsv"), s)
}

/// Read the raw last-search TSV (None if absent). `root` is the state base — see
/// [`write_last_search`].
pub fn read_last_search(root: &Path) -> Option<String> {
    std::fs::read_to_string(root.join(".glossa").join("last_search.tsv")).ok()
}

/// 1-based lookup of a `path<TAB>ord<TAB>source` record in last-search TSV content. Exactly three
/// fields are required; a missing field, an unparseable ordinal, an unrecognized source, or extra
/// fields all yield `None`. A file written by an older (two-column) build is refused this way —
/// not guessed at — because the next search rewrites it anyway.
pub fn nth_record(tsv: &str, n: usize) -> Option<LastHit> {
    if n == 0 {
        return None;
    }
    let line = tsv.lines().nth(n - 1)?;
    let mut fields = line.split('\t');
    let path = fields.next()?.to_string();
    let ord: u64 = fields.next()?.parse().ok()?;
    let source: HitSource = fields.next()?.parse().ok()?;
    if fields.next().is_some() {
        return None;
    }
    Some(LastHit { path, ord, source })
}

/// The canonical CLI summary block as a String (pure, so it is unit-testable): a dim separator
/// rule, then `label: value` pairs with the values emphasized. One line when it fits (<= 60 visible
/// chars), else one pair per line. Empty `pairs` -> empty string. The ONE place the summary format
/// lives — `kb` and `kbx` both call it, so a format change here changes both.
pub fn summary_string(pairs: &[(&str, String)]) -> String {
    if pairs.is_empty() {
        return String::new();
    }
    let visible: usize = pairs
        .iter()
        .map(|(k, v)| k.len() + 2 + v.len())
        .sum::<usize>()
        + 2 * pairs.len().saturating_sub(1);
    let rule = dim(&"─".repeat(visible.clamp(8, 60)));
    let rendered: Vec<String> = pairs
        .iter()
        .map(|(k, v)| format!("{k}: {}", bold(v)))
        .collect();
    let body = if visible <= 60 {
        rendered.join("  ")
    } else {
        rendered.join("\n")
    };
    format!("{rule}\n{body}")
}

/// Print the canonical summary block to STDOUT. Call LAST in a reporting command — nothing prints
/// on stdout after it. No-op for empty `pairs`.
pub fn summary(pairs: &[(&str, String)]) {
    let s = summary_string(pairs);
    if !s.is_empty() {
        println!("{s}");
    }
}

/// A suggestion/banner to the user — STDERR, so it never pollutes the piped stdout result.
pub fn hint(msg: &str) {
    eprintln!("{}", dim(msg));
}
/// A neutral status line — STDERR.
pub fn note(msg: &str) {
    eprintln!("{msg}");
}

/// Human-readable rendering of a graph node with its outgoing edges.
pub fn render_node(n: &Node, edges: &[Edge]) -> String {
    let mut out = String::new();
    out.push_str(&format!("{} {}\n", dim("node:"), bold(&n.id)));
    out.push_str(&format!("  type:   {}\n", n.node_type));
    out.push_str(&format!("  label:  {}\n", n.label));
    if !n.aliases.is_empty() {
        out.push_str(&format!("  aliases: {}\n", n.aliases.join(", ")));
    }
    let p = &n.prov;
    out.push_str(&format!(
        "  origin: {}   confidence: {:.2}   created_at: {}\n",
        p.origin, p.confidence, p.created_at
    ));
    match &p.range {
        Some(r) => out.push_str(&format!("  source: {} @ {}\n", p.source_path, r)),
        None => out.push_str(&format!("  source: {}\n", p.source_path)),
    }
    if edges.is_empty() {
        out.push_str(&format!("  {}\n", dim("edges: none")));
    } else {
        out.push_str(&format!("  edges ({}):\n", edges.len()));
        for e in edges {
            out.push_str(&format!("    --{}--> {}\n", e.edge_type, e.to));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    /// The bar-aware writer is the one thing in this module whose failure mode is a HANG, not a
    /// wrong pixel: it takes our `ACTIVE_BAR` lock and then the bar's own lock inside `suspend`.
    /// Rendering can only be judged by eye on a real terminal, so what is pinned here is the part
    /// that can be pinned — a write succeeds, reports the whole buffer, and does not deadlock, both
    /// with a bar published and without one.
    #[test]
    fn the_bar_aware_writer_does_not_deadlock_with_a_bar_published() {
        use std::io::Write;

        // No bar: the ordinary path every non-interactive run takes.
        set_active_bar(None);
        let mut w = BarAwareStderr;
        assert_eq!(w.write(b"").unwrap(), 0, "an empty write is still a write");

        // A bar published. `progress_bar` hands back a HIDDEN bar here (the test harness is not a
        // TTY), which is exactly the state a redirected run is in — and the one where a mistake in
        // the lock order would still hang.
        let pb = progress_bar(10, false);
        set_active_bar(Some(pb.clone()));
        let n = w
            .write(
                b"line
",
            )
            .unwrap();
        assert_eq!(
            n, 5,
            "the writer must report the bytes it took, not the bar's opinion"
        );
        // A second write while the bar is also being driven: `suspend` and `inc` contend for the
        // bar's internal lock, and taking them in the wrong order is the hang this test exists for.
        pb.inc(1);
        assert_eq!(
            w.write(
                b"again
"
            )
            .unwrap(),
            6
        );

        set_active_bar(None);
        assert_eq!(
            w.write(
                b"after
"
            )
            .unwrap(),
            6,
            "clearing the bar restores the plain path"
        );
    }

    use super::*;
    use crate::graph::store::{Edge, Node, Provenance};

    fn prov() -> Provenance {
        Provenance {
            source_path: "a.md".into(),
            range: Some("Intro".into()),
            file_sig: None,
            origin: "auto-structural".into(),
            confidence: 1.0,
            created_at: 0,
        }
    }

    /// Regression: `write_last_search`/`read_last_search` must key off whatever base they're given —
    /// pinned so a future refactor can't silently reintroduce a corpus-root assumption once callers
    /// are fed the resolved state base (which may differ from the corpus root under `--state-dir`).
    #[test]
    fn last_search_is_written_under_the_given_base_only() {
        let state = tempfile::tempdir().unwrap();
        write_last_search(
            state.path(),
            &[LastHit {
                path: "A/x.md".into(),
                ord: 1,
                source: HitSource::Index,
            }],
        )
        .unwrap();
        assert!(state
            .path()
            .join(".glossa")
            .join("last_search.tsv")
            .exists());
        let raw = read_last_search(state.path()).unwrap();
        assert!(raw.contains("A/x.md\t1\tindex"));
    }

    /// Regression: the canonical index key (corpus-root-relative, forward slashes) is the ref
    /// `kb read` consumes, so `rel_file` must return it WHOLE — dropping the `sub/` directory (the
    /// old `file_name()` fallback) breaks copy-pasting the printed `path#ord` back into `kb read`.
    #[test]
    fn rel_file_keeps_relative_key_whole() {
        // A relative key is returned WHOLE on every platform (the common case).
        let root = Path::new("E:/glossa/kb-abac");
        assert_eq!(
            rel_file(root, "PLK/Manual_v_1_14.pdf"),
            "PLK/Manual_v_1_14.pdf"
        );
        // Absolute under root → relativized (forward slashes); absolute outside → kept whole. The
        // absolute-path branch turns on `Path::is_relative()`, which is platform-specific (a Windows
        // drive path reads as RELATIVE on Unix, and a Unix `/abs` path reads as relative on Windows),
        // so assert with a root that is genuinely absolute on the host OS.
        #[cfg(windows)]
        {
            assert_eq!(
                rel_file(
                    Path::new("E:/glossa/kb-abac"),
                    "E:/glossa/kb-abac/PLK/doc.pdf"
                ),
                "PLK/doc.pdf"
            );
            assert_eq!(rel_file(root, "D:/other/doc.pdf"), "D:/other/doc.pdf");
        }
        #[cfg(not(windows))]
        {
            let root = Path::new("/glossa/kb-abac");
            assert_eq!(rel_file(root, "/glossa/kb-abac/PLK/doc.pdf"), "PLK/doc.pdf");
            assert_eq!(rel_file(root, "/other/doc.pdf"), "/other/doc.pdf");
        }
    }

    /// An empty location is the only thing `display_location` hides; every other label, `p.N`
    /// page labels included, passes through unchanged.
    #[test]
    fn display_location_only_hides_an_empty_label() {
        assert_eq!(display_location(""), None);
        assert_eq!(display_location("Introduction"), Some("Introduction"));
        // `p.N` was the pre-ordinal page label. No extractor has emitted it since `f1784c7`
        // (pdf.rs writes an empty location), and an index below schema 4 is out of support —
        // kept as a regression guard against reintroducing the strip.
        assert_eq!(display_location("p.7"), Some("p.7"));
    }

    #[test]
    fn render_node_shows_fields_and_edges() {
        let n = Node {
            id: "a.md".into(),
            node_type: "Document".into(),
            label: "a.md".into(),
            aliases: vec!["alpha".into()],
            prov: prov(),
        };
        let edges = vec![Edge {
            from: "a.md".into(),
            to: "a.md#Intro".into(),
            edge_type: "CONTAINS".into(),
            prov: prov(),
        }];
        let s = render_node(&n, &edges);
        assert!(s.contains("node: a.md"));
        assert!(s.contains("type:   Document"));
        assert!(s.contains("aliases: alpha"));
        assert!(s.contains("source: a.md @ Intro"));
        assert!(s.contains("--CONTAINS--> a.md#Intro"));
    }

    #[test]
    fn render_node_handles_no_edges() {
        let n = Node {
            id: "x".into(),
            node_type: "Term".into(),
            label: "x".into(),
            aliases: vec![],
            prov: prov(),
        };
        assert!(render_node(&n, &[]).contains("edges: none"));
    }

    #[test]
    fn render_search_pretty_two_line_score_first() {
        let hits = vec![
            DisplayHit {
                file: "a.md".into(),
                location: "p.1".into(),
                snippet: " hello ".into(),
                score: None,
                ord: None,
                same_text: Vec::new(),
            },
            DisplayHit {
                file: "deep\\longname.pdf".into(),
                location: "Sec".into(),
                snippet: "world".into(),
                score: Some(1.234),
                ord: Some(7),
                same_text: Vec::new(),
            },
        ];
        let s = render_search_pretty(&hits, false, "hello");
        // Line 1: number, then (for ranked) score BEFORE the path.
        assert!(s.contains("#1  a.md"));
        assert!(
            s.contains("#2  1.234  deep\\longname.pdf"),
            "score precedes the path"
        );
        // The chunk ordinal is appended to line 1 as the copy-ready `path#ord` token (fed to
        // `kb read`); a hit with no ordinal at all (no chunk to address, not `--scan` — every
        // index AND scan hit carries one) shows the bare path.
        assert!(
            s.contains("deep\\longname.pdf#7"),
            "index hit leads with the copy-ready path#ord token: {s}"
        );
        assert!(
            !s.contains("a.md#"),
            "a hit with no ordinal must not gain a #suffix: {s}"
        );
        // Line 2: location leads the indented snippet line (page can't orphan off a long path).
        assert!(s.contains("\n    p.1  hello\n"));
        assert!(s.contains("2 results · kb read <#> to open"));
        // Forward order: #1 printed before #2; footer last.
        assert!(s.find("#1").unwrap() < s.find("#2").unwrap());
        assert!(s.find("#2").unwrap() < s.find("2 results").unwrap());
    }

    #[test]
    fn render_search_pretty_reverse_puts_best_last() {
        let hits = vec![
            DisplayHit {
                file: "best.md".into(),
                location: "p.1".into(),
                snippet: "a".into(),
                score: Some(9.0),
                ord: None,
                same_text: Vec::new(),
            },
            DisplayHit {
                file: "worst.md".into(),
                location: "p.2".into(),
                snippet: "b".into(),
                score: Some(1.0),
                ord: None,
                same_text: Vec::new(),
            },
        ];
        let s = render_search_pretty(&hits, true, "");
        // Footer at the top; worst (#2) above best (#1), so #1 is nearest the prompt.
        let f = s.find("2 results").unwrap();
        let p1 = s.find("#1").unwrap();
        let p2 = s.find("#2").unwrap();
        assert!(
            f < p2 && p2 < p1,
            "footer top, then #2 (worst), then #1 (best) last"
        );
        // #1 still labels the most relevant hit (best.md).
        assert!(s.contains("#1  9.000  best.md"));
    }

    #[test]
    fn highlight_with_wraps_case_insensitive_multibyte() {
        let out = highlight_with(
            "Presenting Résumé and résumé",
            &["résum".to_string()],
            |m| format!("[{m}]"),
        );
        assert_eq!(out, "Presenting [Résum]é and [résum]é");
    }

    #[test]
    fn query_terms_keeps_words_of_len_2_plus() {
        assert_eq!(
            query_terms("MODULE PLC"),
            vec!["MODULE".to_string(), "PLC".to_string()]
        );
        assert!(query_terms("a .").is_empty());
    }

    #[test]
    fn format_elapsed_under_a_minute() {
        assert_eq!(
            format_elapsed(std::time::Duration::from_millis(1234)),
            "1.23s"
        );
    }

    #[test]
    fn format_elapsed_minutes() {
        assert_eq!(
            format_elapsed(std::time::Duration::from_secs(125)),
            "2m 05.0s"
        );
    }

    #[test]
    fn render_search_pretty_empty_is_no_results() {
        assert_eq!(render_search_pretty(&[], false, ""), "no results");
    }

    #[test]
    fn summary_string_one_line_when_short() {
        let s = summary_string(&[("matches", "42".into()), ("shown", "10".into())]);
        let lines: Vec<&str> = s.lines().collect();
        assert_eq!(lines.len(), 2, "separator + one pair line:\n{s}");
        assert!(
            lines[0]
                .chars()
                .all(|c| c == '─' || c == '\u{1b}' || c.is_ascii()),
            "sep is a rule"
        );
        assert!(lines[1].contains("matches: 42") && lines[1].contains("shown: 10"));
    }

    #[test]
    fn summary_string_multiline_when_long() {
        let pairs = [
            ("alpha", "1".into()),
            ("bravo", "2".into()),
            ("charlie", "3".into()),
            ("delta", "4".into()),
            ("echo", "5".into()),
            ("foxtrot", "6".into()),
        ];
        let s = summary_string(&pairs);
        assert!(
            s.lines().count() > pairs.len(),
            "one pair per line when long:\n{s}"
        );
    }

    #[test]
    fn summary_string_empty_is_empty() {
        assert_eq!(summary_string(&[]), "");
    }

    #[test]
    fn nth_record_is_1based_and_bounded() {
        let tsv = "a.md\t1\tindex\nb.pdf\t3\tscan\n";
        assert_eq!(
            nth_record(tsv, 1),
            Some(LastHit {
                path: "a.md".into(),
                ord: 1,
                source: HitSource::Index
            })
        );
        assert_eq!(
            nth_record(tsv, 2),
            Some(LastHit {
                path: "b.pdf".into(),
                ord: 3,
                source: HitSource::Scan
            })
        );
        assert_eq!(nth_record(tsv, 3), None);
        assert_eq!(nth_record(tsv, 0), None);
    }

    #[test]
    fn a_record_round_trips_with_its_resolver() {
        let dir = tempfile::tempdir().unwrap();
        write_last_search(
            dir.path(),
            &[
                LastHit {
                    path: "a.md".into(),
                    ord: 7,
                    source: HitSource::Index,
                },
                LastHit {
                    path: "b.md".into(),
                    ord: 2,
                    source: HitSource::Scan,
                },
            ],
        )
        .unwrap();
        let tsv = read_last_search(dir.path()).unwrap();
        assert_eq!(nth_record(&tsv, 2).unwrap().source, HitSource::Scan);
        assert_eq!(nth_record(&tsv, 2).unwrap().ord, 2);
        assert_eq!(nth_record(&tsv, 3), None);
    }

    /// A file written by an older build is two columns. It must be refused, not guessed at: the
    /// guessing is the bug this phase removes. The file is a cache of the last search and the next
    /// search rewrites it.
    #[test]
    fn a_two_column_record_from_an_older_build_is_refused() {
        assert_eq!(nth_record("a.md\tp.1\n", 1), None);
        assert_eq!(nth_record("a.md\t7\n", 1), None);
    }

    /// A hit that stands in for identical copies names them — and only in the pretty view. The
    /// `--format rg` path never renders a `DisplayHit` at all (it prints its own lines), so this
    /// test plus `tests/cli_it.rs`'s grep-compatibility pins cover both sides of the contract.
    #[test]
    fn render_search_pretty_names_the_places_holding_the_same_text() {
        let hits = vec![DisplayHit {
            file: "one/form.md".into(),
            location: String::new(),
            snippet: "swap the valve".into(),
            score: None,
            ord: Some(1),
            same_text: vec!["two/form.md#1".into(), "three/form.md#1".into()],
        }];
        let out = render_search_pretty(&hits, false, "swap");

        assert!(
            out.contains("same text: two/form.md#1, three/form.md#1"),
            "the dropped copies are named: {out}"
        );
    }

    #[test]
    fn render_search_pretty_says_nothing_when_nothing_collapsed() {
        let hits = vec![DisplayHit {
            file: "a.md".into(),
            location: String::new(),
            snippet: "hello".into(),
            score: None,
            ord: Some(1),
            same_text: Vec::new(),
        }];
        let out = render_search_pretty(&hits, false, "hello");

        assert!(
            !out.contains("same text"),
            "no line for the ordinary hit: {out}"
        );
    }
}
