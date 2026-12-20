//! Shared config-resolution helpers: env-var readers and execution-provider normalization.
//! Extracted from `gate::config` so other config resolvers (e.g. a future `RerankConfig`) can
//! reuse them without duplicating the parsing/fail-open behavior.

/// Execution providers the runtime actually knows how to register — exactly the EPs `glossa-nli`
/// has a Cargo feature for (`nli-cuda`, `nli-directml`, `nli-coreml`, `nli-rocm`, `nli-vitisai`)
/// plus the implicit `"cpu"` fallback. Anything else is dropped with a warning rather than
/// erroring — fail-open, since a bad/typo'd EP name should never block config resolution.
///
/// `vitisai` (AMD XDNA2 NPU) is the one entry with no `dispatch_for_gpu_name` arm: it is
/// registered by name straight onto the session builder, because `ort`'s
/// `ExecutionProviderDispatch::new` is `pub(crate)` and cannot be built from outside that crate.
pub const KNOWN_EXECUTION_PROVIDERS: &[&str] =
    &["cpu", "cuda", "directml", "coreml", "rocm", "vitisai"];

/// Lowercase + trim each entry, drop anything outside [`KNOWN_EXECUTION_PROVIDERS`] (warning, not
/// error), and default to `["cpu"]` when the result is empty — whether because the input was empty
/// or because every entry was unknown.
pub fn normalize_eps(raw: impl Iterator<Item = String>) -> Vec<String> {
    let normalized: Vec<String> = raw
        .map(|s| s.trim().to_lowercase())
        .filter(|s| {
            let known = KNOWN_EXECUTION_PROVIDERS.contains(&s.as_str());
            if !known {
                tracing::warn!(execution_provider = %s, "unknown execution_providers entry dropped");
            }
            known
        })
        .collect();
    if normalized.is_empty() {
        vec!["cpu".to_string()]
    } else {
        normalized
    }
}

/// Expand a single `--device` selection into the ordered execution-provider list the engine wants:
/// `None`/`"cpu"` ⇒ `["cpu"]`, else `[device, "cpu"]` (auto CPU fallback), then normalized (an
/// unknown device drops to `["cpu"]`). Replaces the old comma-list `--ep`; the internal
/// `execution_providers: Vec<String>` is unchanged.
pub fn expand_device(device: Option<&str>) -> Vec<String> {
    match device
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
    {
        None => normalize_eps(std::iter::once("cpu".to_string())),
        Some(d) if d == "cpu" => normalize_eps(std::iter::once("cpu".to_string())),
        Some(d) => normalize_eps([d, "cpu".to_string()].into_iter()),
    }
}

/// Reject the device knobs that mean nothing for `vitisai` instead of ignoring them. The VitisAI
/// EP takes no device id and exposes no memory cap — it is registered by name with a config file
/// and a cache directory, and there is exactly one NPU. Silently dropping `gpu_id`/`gpu_mem_mb`
/// would read, from the outside, exactly like honoring them.
///
/// Every other device keeps today's fail-open behavior: unknown knobs are the engine's business.
pub fn reject_device_options(
    device: &str,
    gpu_id: Option<i32>,
    gpu_mem_mb: Option<usize>,
) -> anyhow::Result<()> {
    if device.trim().to_lowercase() != "vitisai" {
        return Ok(());
    }
    if gpu_id.is_some() {
        anyhow::bail!(
            "device = \"vitisai\" takes no gpu_id: the VitisAI execution provider binds the one \
             NPU and has no device selector. Remove gpu_id."
        );
    }
    if gpu_mem_mb.is_some() {
        anyhow::bail!(
            "device = \"vitisai\" takes no gpu_mem_mb: the VitisAI execution provider exposes no \
             memory cap. Remove gpu_mem_mb."
        );
    }
    Ok(())
}

pub fn env_f32(key: &str) -> Option<f32> {
    std::env::var(key).ok().and_then(|v| v.parse().ok())
}
pub fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok().and_then(|v| v.parse().ok())
}
pub fn env_bool(key: &str) -> Option<bool> {
    std::env::var(key).ok().and_then(|v| v.parse().ok())
}
pub fn env_string(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}
/// Parse an env var as `i32`. Absent/empty ⇒ `None`; a set-but-non-integer value is ignored with a
/// warning (fail-open — a typo'd device id should never take config resolution down, it just falls
/// back to the default device).
pub fn env_i32(key: &str) -> Option<i32> {
    let raw = std::env::var(key).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<i32>() {
        Ok(n) => Some(n),
        Err(_) => {
            tracing::warn!(key, value = %raw, "non-integer EP device id ignored");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_eps_drops_unknown_and_lowercases() {
        let out = normalize_eps(["CUDA".to_string(), "bogus".to_string()].into_iter());
        assert_eq!(out, vec!["cuda".to_string()]);
    }

    #[test]
    fn normalize_eps_empty_falls_back_to_cpu() {
        let out = normalize_eps(std::iter::empty());
        assert_eq!(out, vec!["cpu".to_string()]);
    }

    #[test]
    fn vitisai_rejects_gpu_id_and_mem_limit() {
        let err = reject_device_options("vitisai", Some(0), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("gpu_id"), "{err}");
        assert!(err.contains("vitisai"), "{err}");
        let err = reject_device_options("vitisai", None, Some(512))
            .unwrap_err()
            .to_string();
        assert!(err.contains("gpu_mem_mb"), "{err}");
        assert!(reject_device_options("vitisai", None, None).is_ok());
        assert!(reject_device_options("cuda", Some(0), Some(512)).is_ok());
    }

    #[test]
    fn expand_device_vitisai_keeps_cpu_fallback() {
        // CPU остаётся в списке намеренно: VitisAI честно отдаёт часть узлов на CPU
        // (в спайке так ушёл `dequantize-linear` как неподдерживаемый целью NPU).
        assert_eq!(
            expand_device(Some("vitisai")),
            vec!["vitisai".to_string(), "cpu".to_string()]
        );
    }
}
