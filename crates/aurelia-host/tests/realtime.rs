// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Real-time contract of the assembled chain: no heap traffic on the audio thread.
//! The only `unsafe` here is the counting allocator, which forwards to the system one.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use aurelia_core::{AureliaCore, CoreParams, HybridNupcConvolver, fdn_workspace_len};
use aurelia_host::{AtomicCoreParams, FaustBackend, FaustLiveNode, RtFftBackend};
use rtconv_simd::fft::Backend as SimdBackend;

thread_local! {
    static HEAP_CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        HEAP_CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HEAP_CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn full_chain_never_touches_the_heap_while_processing() {
    const FS: f64 = 48_000.0;
    const BLOCK: usize = 256;
    let ir: Vec<f32> = (0..16_384)
        .map(|i| if i == 0 { 0.8 } else { 0.01 * (-(i as f32) / 2000.0).exp() * (i as f32).sin() })
        .collect();
    for backend in [FaustBackend::Interp, FaustBackend::Cranelift] {
        let name = format!("{backend:?}");
        let (fft_l, fft_r) = (RtFftBackend::new(), RtFftBackend::new());
        let req = HybridNupcConvolver::memory_requirements(ir.len(), 64, BLOCK, &fft_l).unwrap();
        let (mut wa, mut wb) = (vec![0.0; req.total_f32], vec![0.0; req.total_f32]);
        let simd = SimdBackend::detect_or_baseline();
        let mut ca = HybridNupcConvolver::prepare(&ir, 64, BLOCK, &mut wa, simd, fft_l).unwrap();
        let mut cb = HybridNupcConvolver::prepare(&ir, 64, BLOCK, &mut wb, simd, fft_r).unwrap();
        let mut node = FaustLiveNode::from_source(
            "lp",
            "lp = *(0.2) : + ~ *(0.8); process = lp, lp;",
            FS,
            BLOCK,
            backend,
        )
        .unwrap_or_else(|e| panic!("{e:?}"));
        let mut ws = vec![0.0; fdn_workspace_len(FS)];
        let mut core = AureliaCore::prepare(FS, &mut ws).unwrap();
        let published = AtomicCoreParams::new(CoreParams {
            analog_enabled: true,
            eq_enabled: true,
            convolver_enabled: true,
            live_enabled: true,
            crossfeed_enabled: true,
            widener_enabled: true,
            reverb_enabled: true,
            limiter_enabled: true,
            dither_enabled: true,
            post_gain_lin: 1.2,
            ..CoreParams::default()
        });
        let (mut l, mut r) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
        let (mut tl, mut tr) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
        let mut run = |blocks: usize| {
            let mut slowest = 0.0f64;
            for b in 0..blocks {
                for (i, (x, y)) in l.iter_mut().zip(r.iter_mut()).enumerate() {
                    *x = 0.4 * ((b * BLOCK + i) as f32 * 0.13).sin();
                    *y = -*x;
                }
                let start = Instant::now();
                if b % 40 == 39 {
                    // The UI drags a module and toggles two others while audio runs.
                    let mut p = published.load();
                    p.order = p.order.moved(0, 6);
                    p.convolver_enabled = !p.convolver_enabled;
                    p.live_enabled = !p.live_enabled;
                    published.store(p);
                }
                core.params = published.load();
                core.process_f32_planar(
                    &mut l,
                    &mut r,
                    Some((&mut ca, &mut cb, &mut tl, &mut tr)),
                    Some(&mut node),
                );
                slowest = slowest.max(start.elapsed().as_secs_f64());
            }
            slowest
        };
        // Unoptimized builds are ~70x slower and only the heap count means anything there.
        let (blocks, profile) = if cfg!(debug_assertions) { (300, "debug") } else { (2000, "release") };
        run(100);
        let before = HEAP_CALLS.with(Cell::get);
        let slowest = run(blocks);
        let calls = HEAP_CALLS.with(Cell::get) - before;
        println!(
            "full chain, Faust {name}: {calls} heap calls in {blocks} blocks, slowest block ({profile}) {:.2} ms of a {:.2} ms deadline",
            slowest * 1e3,
            BLOCK as f64 / FS * 1e3
        );
        assert_eq!(calls, 0);
    }
}
