//! Default `.ignore` seeding.
//!
//! glossa walks EVERY file and reads unknown types as text (see `extract::extract_file`), so a
//! corpus that happens to contain installers or archives (a 3 GB `.exe`, a `.zip`) gets slurped
//! into memory and indexed as binary garbage — the dominant cost of a first index on a real mixed
//! folder. Rather than hard-code a blacklist of binary extensions, we seed a `.ignore` that
//! *whitelists* the types we actually extract, using the gitignore idiom "ignore everything, then
//! re-include": `*` drops all files, `!*/` keeps directories so the walk still descends, and each
//! `!*.ext` re-includes a supported type. The whole policy lives in this one editable file — add
//! `!*.myext` to include a non-standard type, delete a line to exclude one. glossa's walk honours
//! `.ignore` through ripgrep's `ignore` crate, so the TYPE policy needs no walk-side code.
//!
//! WHERE the walk goes is a different question and this file cannot answer it. See
//! `walk::is_hidden_entry`: the `!*/` line every whitelist in this idiom needs makes each directory
//! a `Whitelist` match, and the crate consults its own `hidden` option only when nothing matched, so
//! no ignore file can keep the walk out of `AppData` or `.cargo`. That rule lives in
//! `walk::skip_entry` instead, which is ours and un-bypassable.

use std::path::{Path, PathBuf};

/// The seeded whitelist. Kept in sync with the extractors in `walk::extractors` + the text/csv/html
/// fallbacks in `extract::extract_file`. Editable by the user after seeding.
///
/// Three things about its ORDER, because gitignore gives the last matching rule and the file reads
/// top to bottom:
/// - the folder block sits after `!*/`, so each folder beats that blanket re-include and the walk
///   never descends — nothing inside is stat-ed, extracted or indexed. This is where the cost is:
///   measured on a development tree, the whitelist matched 249,889 files, of which ~218,000 were
///   build output; excluding the folders left 32,140.
///
///   It lists only folders that are NOT hidden. Hidden and dot directories are skipped by
///   `walk::skip_entry`, in code, because no ignore file can express it (see this module's header);
///   lines for `.git/` or `.venv/` here would be decoration. The exceptions are share and volume
///   artifacts, which a Samba or NAS export often serves with the hidden attribute stripped — those
///   are named because the attribute cannot be relied on.
/// - only what an extractor can PARSE is re-included. A type with no extractor falls through to
///   `extract::text::stream_text`, which labels every chunk `String::new()`, so each becomes a
///   graph node with no name that `resolve`/`find_by_label` can never match. Measured on a real
///   corpus: md/docx/csv carried a label, and 0.0% of sections did for all fourteen other
///   extensions, `.c` and `.json` alone supplying 94% of half a million nameless nodes.
/// - flat formats are the exception that proves it. `.txt`/`.log`/`.rst`/`.ini` have no structure
///   to miss, so the flat reader is the right reader and they stay.
/// - a block of generated-file patterns (`*.min.js`, `*-lock.json`, `*_pb2.py`) used to sit last,
///   beating the `!*.ext` lines. It is gone with the types it qualified: once `.js`/`.json`/`.py`
///   are not re-included, the blanket `*` drops the generated ones too, and lines for them would
///   be decoration.
pub const DEFAULT_IGNORE: &str = "\
# glossa: index only supported document types. This file is a WHITELIST via the gitignore idiom:
#   `*` ignores everything, `!*/` keeps directories so the walk descends, each `!*.ext` re-includes
#   a type glossa can extract.
#
#   THIS FILE IS REGENERATED. It is rewritten from glossa's defaults whenever it is missing, so an
#   edit here lasts only until the state directory is recreated. To change which types are indexed
#   DURABLY, put an `.ignore` in the corpus root instead -- it lives with your documents and glossa
#   never writes to it.
#
#   One thing to know before you do: a corpus that has its own `.ignore` (or `.gitignore`) REPLACES
#   this whitelist entirely rather than adding to it. glossa then indexes every type your file does
#   not exclude, including ones it has no parser for, which it reads as plain text. That is a
#   deliberate choice -- your rules win -- but it means `!*.json` in a corpus `.ignore` re-includes
#   JSON *and* drops the type discipline this file provides.
*
!*/

# Folders that are never content: dependency trees and build output. The walk does not descend into
# them. Delete a line if your corpus has a real folder by that name.
#
# Hidden and dot folders (`.git`, `.venv`, `.cache`, `AppData`, ...) are NOT listed here -- glossa
# skips them in the walk itself, which an ignore file cannot do.
node_modules/
vendor/
vendored/
target/
dist/
build/
out/
obj/
coverage/
__pycache__/
venv/
env/
Pods/
DerivedData/

# Share and volume artifacts. Usually hidden, but a Samba/NAS export often serves them with the
# attribute stripped, so the walk rule cannot be relied on for these.
$RECYCLE.BIN/
RECYCLER/
System Volume Information/
\\#recycle/
@Recycle/
@Recently-Snapshot/
~snapshot/
lost+found/

# documents
!*.pdf
!*.docx
!*.doc
!*.xlsx
!*.xlsb
!*.xls
!*.pptx
!*.ppt
!*.rtf
!*.odt
!*.ods
!*.odp
!*.md
!*.markdown
!*.csv
!*.tsv
!*.html
!*.htm

# images (indexed by filename)
!*.png
!*.jpg
!*.jpeg
!*.gif
!*.webp
!*.bmp
!*.tif
!*.tiff

# Flat text and flat config. These have no NESTING to miss, so reading them as a stream of lines is
# the CORRECT reading, not a fallback. Code and structured data are deliberately NOT here: see
# the doc comment on DEFAULT_IGNORE for why a type with no extractor must not be indexed at all.
!*.txt
!*.log
!*.rst
!*.ini
!*.cfg
!*.conf
!*.toml

";

/// Write the default whitelist BESIDE THE INDEX (`<state_base>/.glossa/ignore`), but ONLY when
/// neither it nor an ignore file of the corpus's own (`.ignore`/`.gitignore`) exists. Returns the
/// written path, or `None` when one already existed or the write failed. Idempotent.
///
/// It goes in the state dir because indexing has no business writing into someone's documents —
/// a dotfile appearing among their files is the surprise this removed, and "glossa only reads your
/// corpus" should hold for every command rather than for the reader alone.
///
/// A corpus that has its own `.ignore`/`.gitignore` does not get a whitelist at all — not a
/// lower-precedence one. `crate::walk::state_ignore` returns `None` for exactly these roots (see
/// its comment for why: in a multi-root corpus the seeded file is SHARED, so a root with its own
/// rules would otherwise be type-whitelisted by a file written for its neighbour). The consequence
/// is worth stating because it is easy to read the opposite: a folder of documents is governed by
/// the whitelist and a project working copy is not, so the same content indexes by different rules
/// depending on whether a dotfile sits in the root, and nothing reports which happened.
///
/// Durable type changes therefore belong in the corpus `.ignore`, which is the place this file's
/// own header points at — the seeded file is regenerated whenever it is absent, so an edit to it
/// survives only until the state directory is recreated.
///
/// `.glossa/` is per STATE BASE, so a multi-root corpus shares one file. That is the right shape
/// for a list of TYPES; a root that needs its own exclusions keeps using its own `.ignore`.
pub fn seed_if_absent(root: &Path, state_base: &Path) -> Option<PathBuf> {
    if root.join(".ignore").exists() || root.join(".gitignore").exists() {
        return None;
    }
    let dir = state_base.join(".glossa");
    let target = dir.join(crate::walk::STATE_IGNORE_NAME);
    if target.exists() {
        return None;
    }
    std::fs::create_dir_all(&dir).ok()?;
    std::fs::write(&target, DEFAULT_IGNORE).ok()?;
    Some(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `#recycle` is a real NAS trash folder and `#` starts a COMMENT in the gitignore idiom, so
    /// the line has to be written `\\#recycle/` — and a line that silently became a comment would
    /// look exactly like a line that works. Asserted through the walk for the same reason as the
    /// test below: the property is the exclusion, not the presence of text in the file.
    #[test]
    fn the_seeded_whitelist_escapes_the_hash_in_a_nas_trash_folder() {
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        for d in ["#recycle", "keep"] {
            std::fs::create_dir_all(corpus.path().join(d)).unwrap();
            std::fs::write(corpus.path().join(d).join("a.md"), b"# x\n").unwrap();
        }
        seed_if_absent(corpus.path(), state.path()).expect("seeds when nothing exists");

        let m = crate::walk::state_ignore(corpus.path(), state.path());
        let mut seen: Vec<String> = Vec::new();
        crate::walk::walk_files(corpus.path(), None, true, m.as_ref(), &mut |p| {
            seen.push(
                p.strip_prefix(corpus.path())
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/"),
            );
            Ok(())
        })
        .unwrap();
        seen.sort();
        assert_eq!(seen, vec!["keep/a.md".to_string()]);
    }

    /// The whitelist says WHICH TYPES to index; it said nothing about WHERE, and `!*/` told the
    /// walk to descend into every directory. On a tree that carries build output that is most of
    /// the work: `node_modules`, `target` and `dist` are walked, stat-ed and (for the types the
    /// whitelist re-included AT THE TIME — `.js`, `.json`, `.ts`, since removed, see this module's
    /// own header) extracted and indexed, so the corpus is
    /// dominated by generated files nobody asked about. Asserted through the WALK rather than by
    /// searching the file's text, because the property that matters is gitignore precedence —
    /// a later rule beating the earlier `!*/` — not the presence of a line.
    #[test]
    fn the_seeded_whitelist_does_not_descend_into_build_output() {
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        for d in [
            "node_modules/pkg",
            "target/debug",
            "dist",
            "build",
            "__pycache__",
            "$RECYCLE.BIN",
            "System Volume Information",
            "src",
        ] {
            std::fs::create_dir_all(corpus.path().join(d)).unwrap();
            std::fs::write(corpus.path().join(d).join("a.md"), b"# x\n").unwrap();
        }
        std::fs::write(corpus.path().join("src").join("real.md"), b"# r\n").unwrap();
        seed_if_absent(corpus.path(), state.path()).expect("seeds when nothing exists");

        let m = crate::walk::state_ignore(corpus.path(), state.path());
        let mut seen: Vec<String> = Vec::new();
        crate::walk::walk_files(corpus.path(), None, true, m.as_ref(), &mut |p| {
            seen.push(
                p.strip_prefix(corpus.path())
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/"),
            );
            Ok(())
        })
        .unwrap();
        seen.sort();

        assert_eq!(
            seen,
            vec!["src/a.md".to_string(), "src/real.md".to_string()],
            "only real content is walked; build output is not descended into"
        );
    }

    #[test]
    fn seeds_a_whitelist_ignore_when_none_present() {
        let d = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let p = seed_if_absent(d.path(), state.path()).expect("seeds when no ignore file exists");
        assert_eq!(p, state.path().join(".glossa").join("ignore"));
        let content = std::fs::read_to_string(&p).unwrap();
        // The gitignore-whitelist idiom must be intact.
        assert!(content.contains("\n*\n"), "ignores everything first");
        assert!(
            content.contains("!*/"),
            "keeps directories so the walk descends"
        );
        assert!(content.contains("!*.pdf") && content.contains("!*.docx"));
        assert!(content.contains("!*.png"), "images stay whitelisted");
    }

    #[test]
    fn every_extension_an_extractor_claims_is_whitelisted() {
        // This file is what the walk obeys, so a type missing here makes its extractor dead code:
        // `*` drops the file before any extractor is asked. The failure is silent — no skip, no
        // error, the document simply never appears — which is how four uppercase `.PDF` files sat
        // outside an index, and how a `.rtf` extractor would have shipped unreachable.
        for ex in crate::walk::extractors() {
            for ext in ex.file_types() {
                assert!(
                    DEFAULT_IGNORE.contains(&format!("!*.{ext}")),
                    "an extractor claims .{ext}, but the seeded whitelist does not re-include it"
                );
            }
        }
        // `extract_file`'s second tier is hardcoded rather than registered, and needs the same.
        for ext in ["csv", "tsv", "html", "htm"] {
            assert!(
                DEFAULT_IGNORE.contains(&format!("!*.{ext}")),
                "the streaming tier handles .{ext}, but the whitelist does not re-include it"
            );
        }
    }

    #[test]
    fn is_idempotent_and_never_clobbers_existing() {
        let d = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let seeded = seed_if_absent(d.path(), state.path()).unwrap();
        // Second call is a no-op — the file already exists.
        assert!(seed_if_absent(d.path(), state.path()).is_none());
        // A user edit must survive a later seed attempt, wherever they made it.
        std::fs::write(&seeded, "*\n!*.pdf\n").unwrap();
        assert!(seed_if_absent(d.path(), state.path()).is_none());
        assert_eq!(std::fs::read_to_string(&seeded).unwrap(), "*\n!*.pdf\n");
    }

    /// Seeding writes BESIDE the index now: `kb index` must leave the corpus exactly as it found
    /// it. That is the whole point — a dotfile appearing among someone's documents is the surprise
    /// this removes, and "we only read your files" should be true of every command.
    #[test]
    fn seeds_beside_the_index_and_leaves_the_corpus_untouched() {
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("a.md"), b"# a\n").unwrap();

        let p = seed_if_absent(corpus.path(), state.path()).expect("seeds when nothing exists");

        assert_eq!(p, state.path().join(".glossa").join("ignore"));
        assert_eq!(std::fs::read_to_string(&p).unwrap(), DEFAULT_IGNORE);
        assert!(
            !corpus.path().join(".ignore").exists(),
            "the corpus was not written to"
        );
        let left: Vec<String> = std::fs::read_dir(corpus.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(left, vec!["a.md"], "nothing new appeared in the corpus");
    }

    #[test]
    fn seeding_is_idempotent_beside_the_index() {
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        assert!(seed_if_absent(corpus.path(), state.path()).is_some());
        assert!(
            seed_if_absent(corpus.path(), state.path()).is_none(),
            "a second index must not rewrite a file the operator may have edited"
        );
    }

    /// A corpus that already carries its own ignore file keeps it and gets NO competing second
    /// file beside the index. Two whitelists for one corpus is a configuration nobody asked for.
    #[test]
    fn an_existing_corpus_ignore_file_suppresses_seeding() {
        for name in [".ignore", ".gitignore"] {
            let corpus = tempfile::tempdir().unwrap();
            let state = tempfile::tempdir().unwrap();
            std::fs::write(corpus.path().join(name), "*.tmp\n").unwrap();

            assert!(
                seed_if_absent(corpus.path(), state.path()).is_none(),
                "{name} in the corpus must suppress seeding"
            );
            assert!(
                !state.path().join(".glossa").join("ignore").exists(),
                "and must not produce a second whitelist beside the index"
            );
        }
    }

    /// The case this change improves rather than merely tidies: a corpus on a read-only share used
    /// to get no whitelist at all, so the first index walked every installer and archive in it.
    /// The state dir is ours and is writable, so now it gets one.
    #[test]
    fn a_read_only_corpus_still_gets_a_whitelist_beside_the_index() {
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let mut perms = std::fs::metadata(corpus.path()).unwrap().permissions();
        perms.set_readonly(true);
        // Best effort: on some filesystems a directory cannot be made read-only for the owner. The
        // assertion below does not depend on it — seeding never touches the corpus either way.
        let _ = std::fs::set_permissions(corpus.path(), perms);

        let p = seed_if_absent(corpus.path(), state.path());

        assert!(
            p.is_some(),
            "the whitelist lands in the state dir regardless"
        );
        let mut perms = std::fs::metadata(corpus.path()).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        let _ = std::fs::set_permissions(corpus.path(), perms);
    }

    /// Multi-root: `.glossa/` is per state base, so N per-root files collapse into one shared
    /// whitelist. For a list of TYPES that is right, and a root that needs its own still has one —
    /// its corpus-level `.ignore`, which the walk honours at higher precedence.
    #[test]
    fn a_second_root_shares_the_one_whitelist() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();

        let first = seed_if_absent(a.path(), state.path()).expect("first root seeds");
        let second = seed_if_absent(b.path(), state.path());

        assert!(
            second.is_none(),
            "the second root finds the shared whitelist already there, and does not rewrite it"
        );
        assert_eq!(first, state.path().join(".glossa").join("ignore"));
    }
}
