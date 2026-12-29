//! Hand-written ModernBERT cross-encoder reranker forward in burn (`ru-reranker-edge-150m`).
//!
//! Unlike the NLI model this shares NOTHING with [`super::model`]'s `Bert*` blocks, and that is the
//! whole point of the file: ModernBERT is not a BERT variant with different constants. It is
//! pre-norm where BERT is post-norm, it has no learned position table (rotary, applied per layer
//! with one of TWO base frequencies), its FFN is a GLU pair rather than a single projection, it
//! carries no bias on any projection or norm, and two thirds of its layers see only a sliding
//! window. Reusing `BertLayer` here would have produced a model that loads and scores plausibly
//! while being a different function.
//!
//! Everything below is pinned to the published `config.json`, not to constants:
//!   - `layer_types` names each layer `full_attention` or `sliding_attention` — read, not derived
//!     from `global_attn_every_n_layers`, so a checkpoint with an irregular pattern still loads;
//!   - `rope_parameters` gives a theta per attention type (160000 global / 10000 local);
//!   - `local_attention` is the FULL window (256), so a token attends +/- half of it;
//!   - `skip_first_prenorm` is why layer 0 has no `attn_norm` tensor at all — the embedding norm
//!     has already normalized its input. The field is `Option`, so the absent tensor is absent by
//!     construction rather than tolerated by `allow_partial`.
//!
//! Naming mirrors the HF tensor names (`model.layers.N.attn.Wqkv.weight`) so the key remap in
//! [`super::reranker`] is only the `Wqkv`/`Wo`/`Wi` case fold.

// See `super::model`'s note: burn's `#[derive(Config)]` emits `Self { field: field, .. }` for
// positional fields and clippy lints inside the expansion, against the declarations.
#![allow(clippy::redundant_field_names)]

use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::TensorData;

/// Masked-out positions get this additive penalty, the same value [`super::model`] uses for padding
/// (and which measured 1e-6 parity against ORT there). Large enough to zero a softmax weight in f32,
/// small enough not to produce a NaN when a row is entirely masked.
const MASK_FILL: f32 = -1.0e4;

/// Config for the ModernBERT reranker. Positional, like the model it replaced, so the loader fills
/// it straight from `config.json`. Real dims for `ru-reranker-edge-150m`: vocab 50368, hidden 768,
/// 22 layers, 12 heads, intermediate 1152 (so `Wi` emits 2304), window 256, thetas 160000/10000,
/// norm_eps 1e-5, 1 label.
#[derive(Config, Debug)]
pub struct ModernBertRerankerConfig {
    pub vocab_size: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub norm_eps: f64,
    pub num_labels: usize,
    /// FULL sliding window from `local_attention`; a token attends `local_window / 2` either side.
    pub local_window: usize,
    pub global_rope_theta: f64,
    pub local_rope_theta: f64,
    /// One entry per layer, `true` where `layer_types` said `sliding_attention`. A `Vec<bool>`
    /// rather than an enum because `#[derive(Config)]` serializes every field and this crate does
    /// not carry serde's derive — the layer builder is the only reader, and it is two lines away.
    pub is_sliding: Vec<bool>,
}

/// LayerNorm with a scale and NO shift. ModernBERT sets `norm_bias: false`, so the checkpoint has
/// one tensor per norm; burn's own `LayerNorm` carries a `beta` that would then be reported missing
/// and fail the load. The variance is the population one (divide by N, not N-1), which is what
/// LayerNorm means everywhere and what the reference implementation computes.
#[derive(Module, Debug)]
pub struct Norm<B: Backend> {
    pub weight: Param<Tensor<B, 1>>,
    eps: f64,
}

impl<B: Backend> Norm<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [_b, _s, hidden] = x.dims();
        let mean = x.clone().mean_dim(2);
        let centered = x - mean;
        let var = (centered.clone() * centered.clone()).mean_dim(2);
        let normed = centered / (var + self.eps).sqrt();
        normed * self.weight.val().reshape([1, 1, hidden])
    }

    /// The pooled `[batch, hidden]` path through the same norm, for the prediction head.
    fn forward2(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let [b, hidden] = x.dims();
        self.forward(x.reshape([b, 1, hidden])).reshape([b, hidden])
    }
}

/// Self-attention with a fused QKV projection, rotary position embeddings, and either global or
/// windowed scope. `window`/`theta` are plain fields: burn treats a non-module field as a constant,
/// exactly as `BertSelfAttention::heads` already does.
#[derive(Module, Debug)]
pub struct ModernBertAttention<B: Backend> {
    pub wqkv: Linear<B>,
    pub wo: Linear<B>,
    heads: usize,
}

impl<B: Backend> ModernBertAttention<B> {
    fn forward(
        &self,
        h: Tensor<B, 3>,
        add_mask: Tensor<B, 4>,
        cos: Tensor<B, 4>,
        sin: Tensor<B, 4>,
    ) -> Tensor<B, 3> {
        let [b, s, hidden] = h.dims();
        let hd = hidden / self.heads;
        let qkv = self.wqkv.forward(h);
        // `Wqkv` emits `[b, s, 3 * hidden]` which the reference reads as `(3, heads, head_dim)` —
        // so q, k and v are contiguous thirds, in that order.
        let split = |from: usize| {
            qkv.clone()
                .slice([0..b, 0..s, from * hidden..(from + 1) * hidden])
                .reshape([b, s, self.heads, hd])
                .swap_dims(1, 2)
        };
        let (q, k, v) = (split(0), split(1), split(2));
        let q = rope(q, cos.clone(), sin.clone());
        let k = rope(k, cos, sin);
        let scores = q.matmul(k.swap_dims(2, 3)) / (hd as f64).sqrt() + add_mask;
        let ctx = softmax(scores, 3).matmul(v); // [b, heads, s, hd]
        self.wo.forward(ctx.swap_dims(1, 2).reshape([b, s, hidden]))
    }
}

/// Rotate the second half of each head onto the first, negated: `cat(-x2, x1)`. The non-interleaved
/// (NeoX) convention, which `rotary_emb_interleaved: false` selects.
fn rotate_half<B: Backend>(x: Tensor<B, 4>) -> Tensor<B, 4> {
    let [b, h, s, hd] = x.dims();
    let half = hd / 2;
    let x1 = x.clone().slice([0..b, 0..h, 0..s, 0..half]);
    let x2 = x.slice([0..b, 0..h, 0..s, half..hd]);
    Tensor::cat(vec![x2.neg(), x1], 3)
}

fn rope<B: Backend>(x: Tensor<B, 4>, cos: Tensor<B, 4>, sin: Tensor<B, 4>) -> Tensor<B, 4> {
    x.clone() * cos + rotate_half(x) * sin
}

/// `cos`/`sin` tables for one base frequency, shaped `[1, 1, seq, head_dim]` to broadcast over
/// batch and heads. Built on the host in f64 and cast once: `seq * head_dim` is a few thousand
/// values, and computing them in the graph would cost more than it saves.
fn rope_tables<B: Backend>(
    seq: usize,
    head_dim: usize,
    theta: f64,
    device: &B::Device,
) -> (Tensor<B, 4>, Tensor<B, 4>) {
    let half = head_dim / 2;
    let mut cos = Vec::with_capacity(seq * head_dim);
    let mut sin = Vec::with_capacity(seq * head_dim);
    for p in 0..seq {
        // The frequency block is concatenated with itself, matching `cat([freqs, freqs])`, which is
        // what makes the `rotate_half` pairing line up with element j and element j + half.
        for _ in 0..2 {
            for j in 0..half {
                let f = p as f64 / theta.powf(2.0 * j as f64 / head_dim as f64);
                cos.push(f.cos() as f32);
                sin.push(f.sin() as f32);
            }
        }
    }
    let shape = [1, 1, seq, head_dim];
    (
        Tensor::from_data(TensorData::new(cos, shape), device),
        Tensor::from_data(TensorData::new(sin, shape), device),
    )
}

/// Additive mask that keeps only `|i - j| <= local_window / 2`. Added to the padding mask, so a
/// sliding layer sees both constraints and a global layer sees only padding.
fn window_mask<B: Backend>(seq: usize, local_window: usize, device: &B::Device) -> Tensor<B, 4> {
    let reach = (local_window / 2) as i64;
    let mut v = vec![0f32; seq * seq];
    for i in 0..seq {
        for j in 0..seq {
            if (i as i64 - j as i64).abs() > reach {
                v[i * seq + j] = MASK_FILL;
            }
        }
    }
    Tensor::from_data(TensorData::new(v, [1, 1, seq, seq]), device)
}

/// The GLU feed-forward: `Wi` emits twice the intermediate width, which splits into a value and a
/// gate; the activation applies to the value only (`mlp_layer: "glu"`, `hidden_activation: "gelu"`).
#[derive(Module, Debug)]
pub struct ModernBertMlp<B: Backend> {
    pub wi: Linear<B>,
    pub wo: Linear<B>,
}

impl<B: Backend> ModernBertMlp<B> {
    fn forward(&self, h: Tensor<B, 3>) -> Tensor<B, 3> {
        let [b, s, _] = h.dims();
        let both = self.wi.forward(h);
        let width = both.dims()[2] / 2;
        let value = both.clone().slice([0..b, 0..s, 0..width]);
        let gate = both.slice([0..b, 0..s, width..2 * width]);
        self.wo.forward(gelu(value) * gate)
    }
}

/// One pre-norm block. `attn_norm` is `None` only for layer 0 (`skip_first_prenorm`).
#[derive(Module, Debug)]
pub struct ModernBertLayer<B: Backend> {
    pub attn_norm: Option<Norm<B>>,
    pub attn: ModernBertAttention<B>,
    pub mlp_norm: Norm<B>,
    pub mlp: ModernBertMlp<B>,
    /// Which mask/rope pair this layer takes. Not a tensor: a constant of the architecture.
    sliding: bool,
}

impl<B: Backend> ModernBertLayer<B> {
    fn forward(
        &self,
        h: Tensor<B, 3>,
        add_mask: Tensor<B, 4>,
        cos: Tensor<B, 4>,
        sin: Tensor<B, 4>,
    ) -> Tensor<B, 3> {
        let normed = match &self.attn_norm {
            Some(n) => n.forward(h.clone()),
            None => h.clone(),
        };
        let h = h + self.attn.forward(normed, add_mask, cos, sin);
        let normed = self.mlp_norm.forward(h.clone());
        h + self.mlp.forward(normed)
    }
}

/// Token embeddings, normalized. There is no position table (`embedding_layer: "sans_pos"`) and no
/// token-type table at all.
#[derive(Module, Debug)]
pub struct ModernBertEmbeddings<B: Backend> {
    pub tok_embeddings: Embedding<B>,
    pub norm: Norm<B>,
}

#[derive(Module, Debug)]
pub struct ModernBertEncoder<B: Backend> {
    pub embeddings: ModernBertEmbeddings<B>,
    pub layers: Vec<ModernBertLayer<B>>,
    pub final_norm: Norm<B>,
}

/// `dense -> gelu -> norm` over the pooled state, then the single-logit classifier. The dense has
/// no bias (`classifier_bias: false`); the classifier does — that flag governs the head, and the
/// published weights carry `classifier.bias`, as plain `nn.Linear` defaults do.
#[derive(Module, Debug)]
pub struct ModernBertHead<B: Backend> {
    pub dense: Linear<B>,
    pub norm: Norm<B>,
}

#[derive(Module, Debug)]
pub struct ModernBertRerankerModel<B: Backend> {
    pub model: ModernBertEncoder<B>,
    pub head: ModernBertHead<B>,
    pub classifier: Linear<B>,
    /// Cached architecture constants, so `forward` needs no config handle.
    heads: usize,
    local_window: usize,
    global_rope_theta: f64,
    local_rope_theta: f64,
}

impl ModernBertRerankerConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> ModernBertRerankerModel<B> {
        let norm = || Norm {
            weight: Param::from_tensor(Tensor::<B, 1>::ones([self.hidden], device)),
            eps: self.norm_eps,
        };
        // Every projection in the body is bias-free (`attn_qkv_bias`, `attn_out_bias`, `mlp_in_bias`,
        // `mlp_out_bias`, `classifier_bias` are all false); only the classifier keeps one.
        let lin = |i: usize, o: usize| LinearConfig::new(i, o).with_bias(false).init::<B>(device);
        let layer = |idx: usize| ModernBertLayer {
            // Plain `norm`, not `&norm` and not `|| norm()`: clippy rejects both wrappers, and the
            // closure is `Copy` (it captures two shared references), so passing it here does not
            // stop the later `mlp_norm: norm()` from using it.
            attn_norm: (idx > 0).then(norm),
            attn: ModernBertAttention {
                wqkv: lin(self.hidden, 3 * self.hidden),
                wo: lin(self.hidden, self.hidden),
                heads: self.heads,
            },
            mlp_norm: norm(),
            mlp: ModernBertMlp {
                wi: lin(self.hidden, 2 * self.intermediate),
                wo: lin(self.intermediate, self.hidden),
            },
            sliding: self.is_sliding.get(idx).copied().unwrap_or(false),
        };
        ModernBertRerankerModel {
            model: ModernBertEncoder {
                embeddings: ModernBertEmbeddings {
                    tok_embeddings: EmbeddingConfig::new(self.vocab_size, self.hidden).init(device),
                    norm: norm(),
                },
                layers: (0..self.is_sliding.len()).map(layer).collect(),
                final_norm: norm(),
            },
            head: ModernBertHead {
                dense: lin(self.hidden, self.hidden),
                norm: norm(),
            },
            classifier: LinearConfig::new(self.hidden, self.num_labels).init::<B>(device),
            heads: self.heads,
            local_window: self.local_window,
            global_rope_theta: self.global_rope_theta,
            local_rope_theta: self.local_rope_theta,
        }
    }
}

impl<B: Backend> ModernBertRerankerModel<B> {
    /// Raw relevance logits `[batch, num_labels]` (num_labels == 1), higher is more relevant.
    pub fn forward(&self, ids: Tensor<B, 2, Int>, mask: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let [b, s] = ids.dims();
        let device = ids.device();
        let hidden = self.head.dense.weight.dims()[0];
        let hd = hidden / self.heads;

        // Padding, as in the BERT path: 0 where a token is real, MASK_FILL where it is padding.
        let pad_mask = (mask.float().neg() + 1.0).reshape([b, 1, 1, s]) * MASK_FILL as f64;
        // Both rope bases and the window are built ONCE per forward, not per layer: there are only
        // two distinct frequencies and one window, shared by 22 layers.
        let (gcos, gsin) = rope_tables::<B>(s, hd, self.global_rope_theta, &device);
        let (lcos, lsin) = rope_tables::<B>(s, hd, self.local_rope_theta, &device);
        let sliding_mask = pad_mask.clone() + window_mask::<B>(s, self.local_window, &device);

        let mut h = self
            .model
            .embeddings
            .norm
            .forward(self.model.embeddings.tok_embeddings.forward(ids));
        for layer in &self.model.layers {
            let (m, cos, sin) = if layer.sliding {
                (sliding_mask.clone(), lcos.clone(), lsin.clone())
            } else {
                (pad_mask.clone(), gcos.clone(), gsin.clone())
            };
            h = layer.forward(h, m, cos, sin);
        }
        let h = self.model.final_norm.forward(h);

        // `classifier_pooling: "cls"` — token 0, not a mean over the mask.
        let cls = h.slice([0..b, 0..1]).reshape([b, hidden]);
        let pooled = self.head.norm.forward2(gelu(self.head.dense.forward(cls)));
        self.classifier.forward(pooled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type B = NdArray;

    /// A tiny stand-in for the real 22-layer model: the shapes and the branch structure are what
    /// these tests exercise, not the weights.
    fn tiny() -> ModernBertRerankerConfig {
        ModernBertRerankerConfig::new(
            64,                      // vocab
            32,                      // hidden
            4,                       // heads
            48,                      // intermediate
            1e-5,                    // norm_eps
            1,                       // labels
            4,                       // local_window -> reach 2
            160000.0,                // global theta
            10000.0,                 // local theta
            vec![false, true, true], // layer_types: full, sliding, sliding
        )
    }

    fn ids_and_mask() -> (Tensor<B, 2, Int>, Tensor<B, 2, Int>) {
        let dev = Default::default();
        (
            Tensor::<B, 2, Int>::from_data(
                TensorData::new(vec![5i64, 6, 7, 1, 5i64, 8, 1, 1], [2, 4]),
                &dev,
            ),
            Tensor::<B, 2, Int>::from_data(
                TensorData::new(vec![1i64, 1, 1, 0, 1i64, 1, 0, 0], [2, 4]),
                &dev,
            ),
        )
    }

    #[test]
    fn forward_shape_is_b_by_1() {
        let m = tiny().init::<B>(&Default::default());
        let (ids, mask) = ids_and_mask();
        assert_eq!(m.forward(ids, mask).dims(), [2, 1]);
    }

    #[test]
    fn layer_zero_alone_has_no_attn_norm() {
        // `skip_first_prenorm`. If this flips, the loader starts demanding a tensor the checkpoint
        // does not have (or silently applies a norm the reference does not), and the only symptom
        // is wrong scores.
        let m = tiny().init::<B>(&Default::default());
        assert!(m.model.layers[0].attn_norm.is_none());
        assert!(m.model.layers[1].attn_norm.is_some());
        assert!(m.model.layers[2].attn_norm.is_some());
    }

    #[test]
    fn layer_scope_comes_from_the_config_list() {
        let m = tiny().init::<B>(&Default::default());
        assert_eq!(
            m.model.layers.iter().map(|l| l.sliding).collect::<Vec<_>>(),
            vec![false, true, true]
        );
    }

    #[test]
    fn the_window_mask_keeps_exactly_the_reach() {
        // window 4 -> reach 2: |i-j| <= 2 open, beyond it closed. An off-by-one here is invisible
        // in the output shape and changes every score.
        let dev = Default::default();
        let m = window_mask::<B>(6, 4, &dev).reshape([6, 6]);
        let v = m.into_data().to_vec::<f32>().unwrap();
        for i in 0..6usize {
            for j in 0..6usize {
                let open = (i as i64 - j as i64).abs() <= 2;
                assert_eq!(
                    v[i * 6 + j] == 0.0,
                    open,
                    "({i},{j}) should be {}",
                    if open { "open" } else { "masked" }
                );
            }
        }
    }

    #[test]
    fn rope_is_identity_at_position_zero() {
        // cos(0)=1, sin(0)=0, so position 0 must pass through untouched whatever the base is.
        let dev = Default::default();
        let (cos, sin) = rope_tables::<B>(1, 8, 160000.0, &dev);
        let x = Tensor::<B, 4>::from_data(
            TensorData::new(
                (0..8).map(|i| i as f32 + 1.0).collect::<Vec<_>>(),
                [1, 1, 1, 8],
            ),
            &dev,
        );
        let out = rope(x.clone(), cos, sin)
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let want = x.into_data().to_vec::<f32>().unwrap();
        for (a, b) in out.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn rope_preserves_the_norm_of_each_pair() {
        // A rotation changes direction, never length: |(x_j, x_{j+half})| is invariant. This is the
        // cheap invariant that catches a wrong table layout — pairing j with j+1 instead of
        // j+half still produces plausible numbers but breaks it.
        let dev = Default::default();
        let (cos, sin) = rope_tables::<B>(5, 8, 10000.0, &dev);
        let n = 5 * 8;
        let x = Tensor::<B, 4>::from_data(
            TensorData::new(
                (0..n).map(|i| (i % 7) as f32 - 3.0).collect::<Vec<_>>(),
                [1, 1, 5, 8],
            ),
            &dev,
        );
        let before = x.clone().into_data().to_vec::<f32>().unwrap();
        let after = rope(x, cos, sin).into_data().to_vec::<f32>().unwrap();
        for p in 0..5usize {
            for j in 0..4usize {
                let (a1, a2) = (before[p * 8 + j], before[p * 8 + j + 4]);
                let (b1, b2) = (after[p * 8 + j], after[p * 8 + j + 4]);
                let (na, nb) = (a1 * a1 + a2 * a2, b1 * b1 + b2 * b2);
                assert!((na - nb).abs() < 1e-4, "pos {p} pair {j}: {na} vs {nb}");
            }
        }
    }

    #[test]
    fn padding_does_not_change_a_real_token_score() {
        // The mask must actually exclude padding: scoring the same pair with two extra pad tokens
        // has to give the same logit. A mask wired to the wrong axis passes every shape test and
        // fails this one.
        let dev = Default::default();
        let m = tiny().init::<B>(&dev);
        let short = m.forward(
            Tensor::<B, 2, Int>::from_data(TensorData::new(vec![5i64, 6, 7], [1, 3]), &dev),
            Tensor::<B, 2, Int>::from_data(TensorData::new(vec![1i64, 1, 1], [1, 3]), &dev),
        );
        let padded = m.forward(
            Tensor::<B, 2, Int>::from_data(TensorData::new(vec![5i64, 6, 7, 1, 1], [1, 5]), &dev),
            Tensor::<B, 2, Int>::from_data(TensorData::new(vec![1i64, 1, 1, 0, 0], [1, 5]), &dev),
        );
        let a = short.into_data().to_vec::<f32>().unwrap()[0];
        let b = padded.into_data().to_vec::<f32>().unwrap()[0];
        assert!((a - b).abs() < 1e-4, "unpadded {a} vs padded {b}");
    }
}
