//! `kbx download`: fetch the ONNX NLI model + tokenizer from a HuggingFace repo into a local
//! `model_dir` (the dir `[verify.nli].model_dir` then points at). Split into a PURE URL-building
//! core (unit-tested, no network) and a thin blocking fetch on top of `ureq` (not network-tested —
//! CI has no network; see the module tests for what IS covered).

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

/// HuggingFace "resolve" URL for one file in a repo at a given revision:
/// `https://huggingface.co/<repo>/resolve/<revision>/<file>`. Leading/trailing slashes on `repo`
/// and `file` are trimmed so callers can pass either `"org/repo"` or `"org/repo/"` and either
/// `"file.bin"` or `"/file.bin"` without producing a doubled-slash URL. `revision` is used as
/// given; callers resolve what to pass via [`default_revision`] when no `--revision` was named.
pub fn hf_resolve_url(repo: &str, revision: &str, file: &str) -> String {
    let repo = repo.trim_matches('/');
    let file = file.trim_matches('/');
    format!("https://huggingface.co/{repo}/resolve/{revision}/{file}")
}

/// Download `files` from `repo`@`revision` into `to_dir` (created if absent), streaming each
/// response body straight to disk (no full in-memory buffer). Returns `(path, bytes)` per file, in
/// the same order as `files`.
///
/// No checksum verification: this crate does not depend on `sha2`, so integrity is checked
/// size-only — every downloaded file is checked for non-emptiness (`bytes > 0`). A future
/// `--sha256` flag can add real verification (and the `sha2` dependency) if needed.
pub fn download_files(
    repo: &str,
    revision: &str,
    files: &[String],
    to_dir: &Path,
    no_progress: bool,
) -> Result<Vec<(PathBuf, u64)>> {
    download_files_tolerant(repo, revision, files, to_dir, &[], no_progress)
}

/// Like [`download_files`], but a `404` on a file listed in `optional` is skipped (not an error) —
/// used for `model.onnx.data`, which exists only when the fp32 export has external data. Any other
/// error, or a `404` on a non-optional file, still fails.
pub fn download_files_tolerant(
    repo: &str,
    revision: &str,
    files: &[String],
    to_dir: &Path,
    optional: &[&str],
    no_progress: bool,
) -> Result<Vec<(PathBuf, u64)>> {
    std::fs::create_dir_all(to_dir)
        .with_context(|| format!("creating download dir {}", to_dir.display()))?;

    let mut out = Vec::with_capacity(files.len());
    for file in files {
        let url = hf_resolve_url(repo, revision, file);
        // Save under the BASENAME, not the repo-relative path: a repo may publish its exports in a
        // subdirectory (upstream's reranker keeps them under `onnx/`), and `to_dir.join("onnx/x")`
        // would fail at `File::create` because only `to_dir` itself is created. Flattening keeps
        // the model dir flat, which is what every engine's `resolve_model_file` expects. For a repo
        // whose files are already at the root this is byte-identical to the previous behaviour.
        let dest = to_dir.join(basename(file));

        let resp = match ureq::get(&url).call() {
            Ok(r) => r,
            Err(ureq::Error::Status(404, _)) if optional.contains(&file.as_str()) => {
                continue; // optional file absent on the repo (e.g. single-file fp32 has no .data)
            }
            Err(e) => return Err(anyhow::anyhow!("GET {url}: {e}")),
        };
        // A model file is hundreds of megabytes to over a gigabyte. Without this the command
        // printed nothing at all until it finished, which is indistinguishable from a hang on a
        // slow link. Content-Length is advisory: HuggingFace sends it, a proxy may not, and the
        // bar degrades to a byte counter rather than inventing a total.
        let total = resp
            .header("Content-Length")
            .and_then(|v| v.parse::<u64>().ok());
        let pb = glossa::cli_fmt::progress_bar_bytes(total, no_progress);
        pb.set_prefix(format!("download {file}"));
        let mut reader = pb.wrap_read(resp.into_reader());
        let mut out_file =
            std::fs::File::create(&dest).with_context(|| format!("creating {}", dest.display()))?;
        let bytes = std::io::copy(&mut reader, &mut out_file)
            .with_context(|| format!("writing {} from {url}", dest.display()))?;
        pb.finish_and_clear();

        if bytes == 0 {
            let _ = std::fs::remove_file(&dest);
            bail!("empty download: {url} wrote 0 bytes");
        }

        out.push((dest, bytes));
    }
    Ok(out)
}

/// The default reranker model. Published by someone outside this project, so its revision is PINNED
/// below rather than tracking a branch.
pub const RERANK_REPO: &str = "sshalimov04/ru-reranker-edge-150m";

/// The commit [`RERANK_REPO`] is pinned to. A HuggingFace revision is an immutable git commit, so
/// pinning is what keeps an upstream we do not control from changing the weights that a default
/// install downloads — this crate verifies no checksums (see [`download_files`]), and adding a
/// digest dependency would not help while the revision itself still floats. Bump deliberately,
/// after re-measuring: a reranker's scores are a behaviour change, not a dependency update.
pub const RERANK_REVISION: &str = "aa7d003322b1372533e754d6e24ee85daafffa4f";

/// The revision to use for `repo` when the caller named no `--revision`. Only repos we do not
/// publish are pinned; our own default to the branch, as they always have.
///
/// The id is normalized the SAME way [`hf_resolve_url`] normalizes it. Comparing the raw string
/// would let a spelling that still resolves to the pinned repo — a trailing slash, different case —
/// miss the pin and silently fall back to the floating branch, which is the one outcome pinning
/// exists to prevent. Matching a spelling too eagerly is harmless by comparison: the worst case is
/// pinning a request that was going to the same place anyway.
pub fn default_revision(repo: &str) -> &'static str {
    if repo.trim_matches('/').eq_ignore_ascii_case(RERANK_REPO) {
        RERANK_REVISION
    } else {
        "main"
    }
}

/// The last path segment of a repo-relative file name (`onnx/model_fp16.onnx` -> `model_fp16.onnx`).
/// Repo paths always use `/`, so this does not go through `std::path`.
pub fn basename(file: &str) -> &str {
    file.rsplit('/').next().unwrap_or(file)
}

/// A published ONNX precision variant. Each maps to a distinct HuggingFace filename; a downloaded
/// dir is canonicalized so the loaded file is always `model.onnx` (see [`download_variant`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Fp32,
    Fp16,
    Int8,
}

impl Variant {
    /// The repo filename for this variant's ONNX graph.
    pub fn onnx_file(self) -> &'static str {
        match self {
            Variant::Fp32 => "model.onnx",
            Variant::Fp16 => "model.fp16.onnx",
            Variant::Int8 => "model.int8.onnx",
        }
    }

    /// Where this variant's graph may live, most-preferred first: our own flat convention, then the
    /// layout the upstream exporter produces (`optimum`/`transformers.js` put every export under
    /// `onnx/` and name the quantized one `model_quantized.onnx`). Trying both is what lets a repo
    /// id point straight at a third-party model instead of requiring a re-published copy of it.
    pub fn onnx_candidates(self) -> &'static [&'static str] {
        match self {
            Variant::Fp32 => &["model.onnx", "onnx/model.onnx"],
            Variant::Fp16 => &["model.fp16.onnx", "onnx/model_fp16.onnx"],
            Variant::Int8 => &["model.int8.onnx", "onnx/model_quantized.onnx"],
        }
    }
}

/// The HuggingFace files to fetch once the graph's repo path is known: the graph itself
/// (+ `model.onnx.data` for a root fp32 export, which may be absent for a single-file one — treated
/// as optional) plus the shared tokenizer/config, which every publisher keeps at the repo root.
pub fn variant_files_at(onnx_path: &str, v: Variant) -> Vec<String> {
    let mut f = vec![onnx_path.to_string()];
    if v == Variant::Fp32 {
        // External data sits beside the graph, so it follows the graph's directory.
        f.push(match onnx_path.rsplit_once('/') {
            Some((dir, _)) => format!("{dir}/model.onnx.data"),
            None => "model.onnx.data".to_string(),
        });
    }
    f.push("tokenizer.json".to_string());
    f.push("config.json".to_string());
    f
}

/// The files for a variant in our own flat layout. Kept for callers and tests that describe the
/// canonical repo shape; the download path resolves the real location via [`Variant::onnx_candidates`].
pub fn variant_files(v: Variant) -> Vec<String> {
    variant_files_at(v.onnx_file(), v)
}

/// Rename the downloaded graph to `<dir>/model.onnx` so the model dir is canonical and the engine's
/// `resolve_model_file` loads it unchanged. Files land flattened (see `download_files_tolerant`), so
/// the source is the basename of whatever repo path was resolved. No-op when it is already right.
pub fn canonicalize_onnx(dir: &Path, onnx_path: &str) -> Result<()> {
    let name = basename(onnx_path);
    if name == "model.onnx" {
        return Ok(());
    }
    let from = dir.join(name);
    let to = dir.join("model.onnx");
    std::fs::rename(&from, &to)
        .with_context(|| format!("renaming {} -> {}", from.display(), to.display()))?;
    Ok(())
}

/// Resolve which of a variant's candidate repo paths actually exists, by asking for headers only.
/// Returns the first that answers; errors naming every candidate when none does, so a wrong repo id
/// or a model published under a third layout fails with the list it looked for.
pub fn resolve_onnx_path(repo: &str, revision: &str, v: Variant) -> Result<&'static str> {
    let mut tried = Vec::new();
    for cand in v.onnx_candidates() {
        let url = hf_resolve_url(repo, revision, cand);
        match ureq::head(&url).call() {
            Ok(_) => return Ok(cand),
            Err(ureq::Error::Status(404, _)) => tried.push(*cand),
            Err(e) => return Err(anyhow::anyhow!("HEAD {url}: {e}")),
        }
    }
    bail!(
        "no {v:?} graph in {repo}@{revision}; looked for: {}",
        tried.join(", ")
    )
}

/// Download one precision `variant` from `repo`@`revision` into `to_dir` and canonicalize the ONNX to
/// `model.onnx`. `model.onnx.data` (fp32 external data) is optional. Returns the `(path, bytes)` of
/// the files actually fetched.
pub fn download_variant(
    repo: &str,
    revision: &str,
    to_dir: &Path,
    variant: Variant,
    no_progress: bool,
) -> Result<Vec<(PathBuf, u64)>> {
    let onnx_path = resolve_onnx_path(repo, revision, variant)?;
    let files = variant_files_at(onnx_path, variant);
    let optional: Vec<&str> = files
        .iter()
        .filter(|f| basename(f) == "model.onnx.data")
        .map(|f| f.as_str())
        .collect();
    let out = download_files_tolerant(repo, revision, &files, to_dir, &optional, no_progress)?;
    canonicalize_onnx(to_dir, onnx_path)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_url_basic() {
        assert_eq!(
            hf_resolve_url("metalmon/rubert-nli-threeway-onnx", "main", "model.onnx"),
            "https://huggingface.co/metalmon/rubert-nli-threeway-onnx/resolve/main/model.onnx"
        );
    }

    #[test]
    fn resolve_url_trims_repo_slashes() {
        assert_eq!(
            hf_resolve_url("metalmon/repo/", "main", "tokenizer.json"),
            "https://huggingface.co/metalmon/repo/resolve/main/tokenizer.json"
        );
    }

    #[test]
    fn resolve_url_trims_leading_repo_slash() {
        assert_eq!(
            hf_resolve_url("/metalmon/repo", "main", "config.json"),
            "https://huggingface.co/metalmon/repo/resolve/main/config.json"
        );
    }

    #[test]
    fn resolve_url_trims_file_slashes() {
        assert_eq!(
            hf_resolve_url("metalmon/repo", "main", "/model.onnx"),
            "https://huggingface.co/metalmon/repo/resolve/main/model.onnx"
        );
    }

    #[test]
    fn resolve_url_non_main_revision() {
        assert_eq!(
            hf_resolve_url("metalmon/repo", "v1.0", "model.onnx"),
            "https://huggingface.co/metalmon/repo/resolve/v1.0/model.onnx"
        );
    }
}

#[cfg(test)]
mod variant_tests {
    use super::*;

    fn v(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn variant_files_map() {
        assert_eq!(
            variant_files(Variant::Fp32),
            v(&[
                "model.onnx",
                "model.onnx.data",
                "tokenizer.json",
                "config.json"
            ])
        );
        assert_eq!(
            variant_files(Variant::Fp16),
            v(&["model.fp16.onnx", "tokenizer.json", "config.json"])
        );
        assert_eq!(
            variant_files(Variant::Int8),
            v(&["model.int8.onnx", "tokenizer.json", "config.json"])
        );
    }

    #[test]
    fn canonicalize_renames_fp16_to_model_onnx() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("model.fp16.onnx"), b"x").unwrap();
        canonicalize_onnx(d.path(), Variant::Fp16.onnx_file()).unwrap();
        assert!(d.path().join("model.onnx").is_file());
        assert!(!d.path().join("model.fp16.onnx").exists());
    }

    #[test]
    fn canonicalize_fp32_is_noop() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("model.onnx"), b"x").unwrap();
        canonicalize_onnx(d.path(), Variant::Fp32.onnx_file()).unwrap();
        assert!(d.path().join("model.onnx").is_file());
    }

    #[test]
    fn canonicalize_renames_an_upstream_subdir_export() {
        // The graph arrives FLATTENED (see `download_files_tolerant`), so what is on disk is the
        // basename even though the repo path had a directory. An fp32 export under `onnx/` is the
        // case the old `Variant::Fp32` early-return silently got wrong: it left the dir with no
        // `model.onnx` at all and the engine then failed to resolve a model.
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("model_fp16.onnx"), b"x").unwrap();
        canonicalize_onnx(d.path(), "onnx/model_fp16.onnx").unwrap();
        assert!(d.path().join("model.onnx").is_file());
    }

    #[test]
    fn basename_strips_repo_directories() {
        assert_eq!(basename("onnx/model_fp16.onnx"), "model_fp16.onnx");
        assert_eq!(basename("model.onnx"), "model.onnx");
    }

    #[test]
    fn our_flat_layout_is_tried_before_the_upstream_one() {
        // Order matters: a repo of ours publishes `model.fp16.onnx` at the root, and must not be
        // resolved to someone else's `onnx/` convention just because both could exist.
        for v in [Variant::Fp32, Variant::Fp16, Variant::Int8] {
            let c = v.onnx_candidates();
            assert_eq!(c[0], v.onnx_file(), "{v:?} must try our own name first");
            assert!(
                c.len() > 1 && c[1].starts_with("onnx/"),
                "{v:?} needs an upstream fallback"
            );
        }
    }

    #[test]
    fn external_data_follows_the_graph_directory() {
        // `model.onnx.data` sits beside the graph, so for a subdir export it is NOT at the root.
        // Asking for the root path would 404 and (being optional) be skipped, producing a graph
        // whose weights are missing.
        assert!(variant_files_at("onnx/model.onnx", Variant::Fp32)
            .contains(&"onnx/model.onnx.data".to_string()));
        assert!(
            variant_files_at("model.onnx", Variant::Fp32).contains(&"model.onnx.data".to_string())
        );
        // Only fp32 has external data at all.
        assert!(!variant_files_at("onnx/model_fp16.onnx", Variant::Fp16)
            .iter()
            .any(|f| f.ends_with(".data")));
    }

    #[test]
    fn the_third_party_default_is_pinned_not_floating() {
        // The whole point: our own repos may track a branch, but the reranker is published by
        // someone outside this project, so a default install must not follow whatever they push.
        assert_eq!(default_revision(RERANK_REPO), RERANK_REVISION);
        assert_ne!(default_revision(RERANK_REPO), "main");
        assert_eq!(RERANK_REVISION.len(), 40, "a pin must be a full commit sha");
        assert!(RERANK_REVISION.chars().all(|c| c.is_ascii_hexdigit()));
        // Anything we did not pin keeps the previous behaviour exactly.
        assert_eq!(
            default_revision("metalmon80/rubert-nli-threeway-onnx"),
            "main"
        );
        assert_eq!(default_revision("someone/else"), "main");
    }

    #[test]
    fn a_spelling_that_still_resolves_to_the_pinned_repo_keeps_the_pin() {
        // `hf_resolve_url` trims slashes, so these all fetch from the pinned repo. If the lookup
        // compared the raw string they would quietly fall back to the floating branch instead —
        // a pin that any caller can bypass with a trailing slash is not a pin.
        for spelling in [
            "sshalimov04/ru-reranker-edge-150m/",
            "/sshalimov04/ru-reranker-edge-150m",
            "SShalimov04/RU-Reranker-Edge-150M",
        ] {
            assert_eq!(
                default_revision(spelling),
                RERANK_REVISION,
                "{spelling} must still be pinned"
            );
            // And it really is the same URL, which is what makes the two agree.
            assert_eq!(
                hf_resolve_url(spelling, RERANK_REVISION, "config.json").to_ascii_lowercase(),
                hf_resolve_url(RERANK_REPO, RERANK_REVISION, "config.json").to_ascii_lowercase()
            );
        }
    }

    #[test]
    fn variant_files_keeps_the_canonical_flat_shape() {
        assert_eq!(
            variant_files(Variant::Fp16),
            vec!["model.fp16.onnx", "tokenizer.json", "config.json"]
        );
    }
}
