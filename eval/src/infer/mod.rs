//! `kbi` internals: server state + startup (one session per model), HTTP handlers +
//! router, and the auth/interlock/overload guard.
pub mod cli;
pub mod guard;
pub mod handlers;
pub mod state;

/// Stack size for every thread the `kbi` runtime spawns, in bytes.
///
/// MEASURED, not chosen for taste: AMD's VitisAI provider selects AIE kernels LAZILY, on the first
/// forward pass rather than at session creation, and it does so by recursing over the graph. On a
/// 4x512 ModernBERT reranker that recursion printed 255 frames of
/// `libonnxruntime_vitisai_ep.so` and then killed the process with
/// `thread 'tokio-rt-worker' has overflowed its stack` — tokio's default is 2 MiB and the first
/// inference runs on a blocking-pool thread. A vendor compiler that recurses deeply is not
/// something we can fix, but it must not take the whole server down with it.
///
/// 64 MiB is virtual address space, not memory: pages commit only when touched, so a session that
/// never recurses deeply pays nothing for the headroom.
pub const fn worker_stack_bytes() -> usize {
    64 * 1024 * 1024
}

#[cfg(test)]
mod stack_tests {
    use super::worker_stack_bytes;

    /// Deep recursion on a thread with the configured stack must COMPLETE. The frames here are
    /// 8 KiB each and there are 1024 of them: 8 MiB of stack, far past tokio's 2 MiB default, so
    /// this test fails (by aborting) if the size ever shrinks back to something ordinary.
    #[test]
    fn the_configured_stack_survives_recursion_that_a_default_one_would_not() {
        fn deep(n: usize) -> usize {
            let frame = [0u8; 8 * 1024];
            if n == 0 {
                return frame[0] as usize;
            }
            std::hint::black_box(&frame);
            deep(n - 1)
        }
        let handle = std::thread::Builder::new()
            .stack_size(worker_stack_bytes())
            .spawn(|| deep(1024))
            .expect("spawn");
        assert_eq!(handle.join().expect("deep recursion must not overflow"), 0);
        assert!(
            worker_stack_bytes() >= 8 * 1024 * 1024,
            "the headroom this test proves must not be whittled away"
        );
    }
}
