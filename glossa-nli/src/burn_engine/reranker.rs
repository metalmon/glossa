//! In-process ModernBERT cross-encoder reranker on the burn backend. Mirrors [`super::InProcessBurnNli`]:
//! it loads the tokenizer + safetensors weights (with the ModernBERT -> burn key remap) and builds
//! the [`ModernBertRerankerModel`] from the model's `config.json`; `rerank()` delegates the
//! tokenization/truncation/batching to the shared [`crate::harness::rerank`], and this engine only
//! supplies the raw cross-encoder forward via [`RerankForward`], so ORT and burn cannot diverge in
//! anything but the forward itself.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use burn::prelude::*;
use burn::tensor::TensorData;
use burn_store::{ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore};
use tokenizers::{Tokenizer, TruncationParams, TruncationStrategy};

use super::reranker_model::{ModernBertRerankerConfig, ModernBertRerankerModel};
use super::{resolve_weights_file, BurnBackend, Dev};
use crate::harness::{self, RerankForward, DEFAULT_MAX_SEQ_LEN};

/// Read a required unsigned-integer field from the HF `config.json` object.
fn cfg_usize(v: &serde_json::Value, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .ok_or_else(|| anyhow!("config.json missing/invalid `{key}` (expected unsigned int)"))
}

/// The loaded model + tokenizer for one `model_dir`, shared by every handle pointing at it.
/// Mirrors the ORT engine's `RerankInner`/`RERANK_CACHE`. Without it a burn build reloaded the
/// weights from disk on EVERY query, because `resolve_reranker` runs inside `retrieve()`.
struct BurnRerankInner {
    model: ModernBertRerankerModel<BurnBackend>,
    device: Dev,
    tokenizer: Tokenizer,
    max_seq_len: usize,
    batch_budget_tokens: usize,
}

/// In-process reranker backed by the hand-written burn ModernBERT cross-encoder. A cheap handle
/// onto a [`BurnRerankInner`] shared with every other handle for the same model dir.
pub struct InProcessBurnReranker {
    inner: Arc<BurnRerankInner>,
    /// Per-CALLER override of the cached model's env-derived budget. The cache is keyed by model
    /// directory alone, so a caller serving at a measured budget (`kbi --fit`) would otherwise have
    /// it dropped whenever another handle loaded the same directory first. `None` = use the cached.
    batch_budget: Option<usize>,
}

/// Keyed by canonicalized model dir alone: the burn backend selects its own device, so the ORT
/// key's provider / device-id / memory-limit components have no analogue here.
type BurnRerankCache = harness::LoadOnce<PathBuf, BurnRerankInner>;
static BURN_RERANK_CACHE: BurnRerankCache = BurnRerankCache::new();

impl InProcessBurnReranker {
    /// Load the tokenizer (`tokenizer.json`), model config (`config.json`), and weights (a
    /// `.safetensors` file) from `model_dir`, reusing an already-loaded model for the same dir.
    /// Fail-open: returns `Err` on any missing/garbage file or incomplete weight set; never panics.
    ///
    /// Caching brings the same contract the ORT engines already have: an edited config or weights
    /// file takes effect on the next process start, not on the next query.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let key = model_dir
            .canonicalize()
            .unwrap_or_else(|_| model_dir.to_path_buf());
        let inner = BURN_RERANK_CACHE.get_or_try_init(key, "burn rerank", || {
            Ok(Arc::new(Self::build_inner(model_dir)?))
        })?;
        Ok(Self {
            inner,
            batch_budget: None,
        })
    }

    fn build_inner(model_dir: &Path) -> Result<BurnRerankInner> {
        let tokenizer_path = model_dir.join("tokenizer.json");
        let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow!("tokenizer load ({}): {e}", tokenizer_path.display()))?;
        // Truncate the (query, passage) pair longest-first (so the query survives) to the model's
        // max length — the SAME tokenizer-level truncation the ORT engine uses (`InProcessReranker`),
        // so both engines score identically on overlength inputs (a flat post-tokenize clamp would
        // trim only-second and diverge). The harness's `ids.truncate` is then a redundant safety
        // clamp. Padding is built by the harness from the attention mask, so leave it off here.
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: DEFAULT_MAX_SEQ_LEN,
                strategy: TruncationStrategy::LongestFirst,
                ..Default::default()
            }))
            .map_err(|e| anyhow!("tokenizer truncation config: {e}"))?;
        tokenizer.with_padding(None);

        let config_path = model_dir.join("config.json");
        let config_bytes = std::fs::read(&config_path)
            .map_err(|e| anyhow!("reading config ({}): {e}", config_path.display()))?;
        let hf: serde_json::Value = serde_json::from_slice(&config_bytes)
            .map_err(|e| anyhow!("parsing config ({}): {e}", config_path.display()))?;
        // `norm_eps`, not BERT's `layer_norm_eps`: ModernBERT's config has no such key, so reading
        // the old name here failed the load outright rather than silently using a wrong epsilon.
        let norm_eps = hf
            .get("norm_eps")
            .and_then(|x| x.as_f64())
            .ok_or_else(|| anyhow!("config.json missing/invalid `norm_eps`"))?;
        // The reranker is a single-logit relevance head; take num_labels from id2label, default 1.
        let num_labels = hf
            .get("id2label")
            .and_then(|x| x.as_object())
            .map(|m| m.len())
            .unwrap_or(1)
            .max(1);
        // Which layers see only a window is READ, not computed from `global_attn_every_n_layers`:
        // the published config states it per layer, and a checkpoint whose pattern does not follow
        // the stride would otherwise load cleanly and score as a different model.
        let layer_types = hf
            .get("layer_types")
            .and_then(|x| x.as_array())
            .ok_or_else(|| anyhow!("config.json missing/invalid `layer_types` (expected array)"))?;
        let mut is_sliding = Vec::with_capacity(layer_types.len());
        for (i, t) in layer_types.iter().enumerate() {
            match t.as_str() {
                Some("sliding_attention") => is_sliding.push(true),
                Some("full_attention") => is_sliding.push(false),
                other => {
                    anyhow::bail!("config.json layer_types[{i}] = {other:?}, expected \"full_attention\" or \"sliding_attention\"")
                }
            }
        }
        let declared_layers = cfg_usize(&hf, "num_hidden_layers")?;
        if is_sliding.len() != declared_layers {
            anyhow::bail!(
                "config.json layer_types has {} entries but num_hidden_layers is {declared_layers}",
                is_sliding.len()
            );
        }
        // One rope base per attention type. `rope_parameters` is the current spelling; the flat
        // `global_rope_theta`/`local_rope_theta` keys are the older one and both appear in the
        // published config, so prefer the nested form and fall back rather than require either.
        let theta = |kind: &str, flat: &str| -> Result<f64> {
            hf.get("rope_parameters")
                .and_then(|r| r.get(kind))
                .and_then(|r| r.get("rope_theta"))
                .and_then(|x| x.as_f64())
                .or_else(|| hf.get(flat).and_then(|x| x.as_f64()))
                .ok_or_else(|| anyhow!("config.json has no rope theta for {kind} (`{flat}`)"))
        };
        let cfg = ModernBertRerankerConfig::new(
            cfg_usize(&hf, "vocab_size")?,
            cfg_usize(&hf, "hidden_size")?,
            cfg_usize(&hf, "num_attention_heads")?,
            cfg_usize(&hf, "intermediate_size")?,
            norm_eps,
            num_labels,
            cfg_usize(&hf, "local_attention")?,
            theta("full_attention", "global_rope_theta")?,
            theta("sliding_attention", "local_rope_theta")?,
            is_sliding,
        );

        let device = Dev::default();
        let mut model = cfg.init::<BurnBackend>(&device);

        let weights = resolve_weights_file(model_dir)?;
        // ModernBERT safetensors names already match the burn module tree (`model.layers.N.attn.*`,
        // `head.*`, `classifier.*` are the field paths), so the remap is only the case fold on the
        // fused projections: `Wqkv`/`Wo`/`Wi` -> snake case. `Wo` is deliberately matched without
        // a parent, because both `attn.Wo` and `mlp.Wo` need it.
        let mut store = SafetensorsStore::from_file(
            weights
                .to_str()
                .ok_or_else(|| anyhow!("non-utf8 weights path"))?,
        )
        .with_from_adapter(PyTorchToBurnAdapter)
        .with_key_remapping(r"\.Wqkv\.", ".wqkv.")
        .with_key_remapping(r"\.Wo\.", ".wo.")
        .with_key_remapping(r"\.Wi\.", ".wi.")
        .allow_partial(true);
        let result = model
            .load_from(&mut store)
            .map_err(|e| anyhow!("burn weight load ({}): {e}", weights.display()))?;
        if !result.missing.is_empty() {
            anyhow::bail!(
                "burn weight load incomplete: {} tensor(s) missing from {} (first: {:?})",
                result.missing.len(),
                weights.display(),
                result.missing.iter().take(3).collect::<Vec<_>>()
            );
        }

        Ok(BurnRerankInner {
            model,
            device,
            tokenizer,
            max_seq_len: DEFAULT_MAX_SEQ_LEN,
            batch_budget_tokens: harness::parse_batch_budget_tokens(),
        })
    }

    /// One relevance score per passage (higher = more relevant), in `passages` order. Delegates the
    /// tokenization/truncation/batching to the shared [`harness::rerank`]; this engine only supplies
    /// the raw forward ([`RerankForward`] below).
    pub fn rerank(&self, query: &str, passages: &[&str]) -> Result<Vec<f32>> {
        self.rerank_with_budget(
            query,
            passages,
            self.batch_budget.unwrap_or(self.inner.batch_budget_tokens),
        )
    }

    /// [`Self::rerank`] at an explicit per-call budget. The ORT reranker carries the same method,
    /// and that symmetry is what lets a consumer hold one engine-neutral handle
    /// (`glossa_nli::Reranker`) without caring which engine it got.
    pub fn rerank_with_budget(
        &self,
        query: &str,
        passages: &[&str],
        batch_tokens: usize,
    ) -> Result<Vec<f32>> {
        harness::rerank(
            self,
            &self.inner.tokenizer,
            self.inner.max_seq_len,
            batch_tokens,
            query,
            passages,
        )
    }

    /// Serve this handle at `batch_tokens` instead of the cached model's budget; see the field.
    #[must_use]
    pub fn with_batch_budget(mut self, batch_tokens: usize) -> Self {
        self.batch_budget = Some(batch_tokens);
        self
    }
}

impl RerankForward for InProcessBurnReranker {
    fn forward_logits(&self, ids: &[i64], mask: &[i64], n: usize, seq: usize) -> Result<Vec<f32>> {
        let mk = |v: &[i64]| {
            Tensor::<BurnBackend, 2, Int>::from_data(
                TensorData::new(v.to_vec(), [n, seq]),
                &self.inner.device,
            )
        };
        self.inner
            .model
            .forward(mk(ids), mk(mask))
            .into_data()
            .to_vec::<f32>()
            .map_err(|e| anyhow!("burn rerank logits to_vec: {e:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The staged weights dir the other burn tests are gated on. CI stages it (the burn job
    /// fetches the published safetensors), so these RUN there; the gate stays for a local
    /// `cargo test` with no model on disk.
    fn staged_model_dir() -> Option<PathBuf> {
        std::env::var("RERANK_SAFETENSORS_DIR")
            .ok()
            .map(PathBuf::from)
    }

    /// The defect: `resolve_reranker` runs inside `retrieve()`, so before the cache every search
    /// rebuilt tokenizer, model and weights from disk.
    #[test]
    fn two_loads_of_one_dir_share_one_instance() {
        let Some(dir) = staged_model_dir() else {
            return;
        };
        let a = InProcessBurnReranker::load(&dir).unwrap();
        let b = InProcessBurnReranker::load(&dir).unwrap();
        assert!(
            Arc::ptr_eq(&a.inner, &b.inner),
            "a second load must reuse the cached model, not rebuild it"
        );
    }

    /// The race the cache itself introduces: whoever loses the insert must adopt the winner's
    /// instance rather than keep a second copy of a 1.5 GB model.
    #[test]
    fn concurrent_loads_converge_on_one_instance() {
        let Some(dir) = staged_model_dir() else {
            return;
        };
        let other = dir.clone();
        let h = std::thread::spawn(move || InProcessBurnReranker::load(&other).unwrap());
        let a = InProcessBurnReranker::load(&dir).unwrap();
        let b = h.join().unwrap();
        assert!(Arc::ptr_eq(&a.inner, &b.inner));
    }

    /// Golden-parity + ordering (env-gated on `RERANK_SAFETENSORS_DIR`, which CI sets; without the
    /// staged model it skips). Loads the real `ru-reranker-edge-150m` weights, runs the burn forward
    /// on the fixed generic pair, and checks both the relevance order and the absolute logits.
    ///
    /// This is the ONLY test that distinguishes "the ModernBERT forward loads" from "the ModernBERT
    /// forward is the same function as the reference". The shape tests in `reranker_model` cannot:
    /// a wrong rope base, an off-by-one window or a swapped GLU half all keep every shape and
    /// produce plausible numbers.
    #[test]
    fn burn_reranker_matches_golden_and_orders() {
        let Ok(dir) = std::env::var("RERANK_SAFETENSORS_DIR") else {
            return;
        };
        let rr = InProcessBurnReranker::load(Path::new(&dir)).unwrap();
        let q = "What is the capital of France?";
        let s = rr
            .rerank(
                q,
                &[
                    "Paris is the capital of France.",
                    "Bananas are a yellow fruit.",
                ],
            )
            .unwrap();
        assert_eq!(s.len(), 2);
        assert!(s[0] > s[1], "relevant {} > irrelevant {}", s[0], s[1]);
        // Golden reference measured on this model's own fp32 ONNX export, CUDA EP, on exactly this
        // pair; the fp16 export agrees to 2e-3 and padding does not move it. The tolerance is far
        // tighter than the logit gap (9.06) on purpose: any structural divergence lands outside it,
        // while f32 backend drift (~1e-5 on the NLI model, CPU and Vulkan alike) stays well inside.
        assert!(
            (s[0] - 1.9431).abs() < 0.05,
            "relevant {} vs golden 1.9431",
            s[0]
        );
        assert!(
            (s[1] - (-7.1182)).abs() < 0.05,
            "irrelevant {} vs golden -7.1182",
            s[1]
        );
    }
}
