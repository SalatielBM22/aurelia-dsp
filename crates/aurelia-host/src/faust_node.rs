// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-FileCopyrightText: GRAME-CNCM / faust-rs contributors (LGPL-2.1-or-later)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Real-time Faust Live DSP node powered by `grame-cncm/faust-rs` (`Backend::Cranelift` JIT
//! or `Backend::Interp` bytecode VM), implementing `aurelia_core::LiveDspNode`.
//!
//! Compiles Faust `.dsp` code off the audio thread; pre-allocates scratch buffers on creation
//! so `process_in_place()` performs zero heap allocations on the real-time audio thread.

use aurelia_core::LiveDspNode;
pub use faust::{
    Backend as FaustBackend, CompileOptions, Dsp as FaustDsp, Error as FaustError, Factory as FaustFactory,
    Param as FaustParam,
};

/// Stereo real-time Faust processor plugging directly into `aurelia_core::LiveDspNode`.
pub struct FaustLiveNode {
    dsp: FaustDsp,
    /// Second instance of a mono program, which runs the right channel.
    right: Option<FaustDsp>,
    in_l: Vec<f32>,
    in_r: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    max_block: usize,
    /// Paths of the writable controls, in the program's order: what an index stands for.
    controls: Vec<Box<str>>,
    /// The same program again, for the node to be moved in the chain without dropping out.
    twin: Option<Box<FaustLiveNode>>,
}

impl FaustLiveNode {
    pub fn from_source(
        name: &str,
        source: &str,
        sample_rate: f64,
        max_block: usize,
        backend: FaustBackend,
    ) -> Result<Self, FaustError> {
        let options = CompileOptions {
            backend,
            ..Default::default()
        };
        let factory = FaustFactory::from_source(name, source, &options)?;
        let rate = sample_rate.round() as i32;
        let mut node = Self::instance(&factory, rate, max_block)?;
        node.twin = Some(Box::new(Self::instance(&factory, rate, max_block)?));
        Ok(node)
    }

    fn instance(factory: &FaustFactory, rate: i32, max_block: usize) -> Result<Self, FaustError> {
        let dsp = factory.create_dsp_instance(rate)?;
        let right = if (dsp.get_num_inputs(), dsp.get_num_outputs()) == (1, 1) {
            Some(factory.create_dsp_instance(rate)?)
        } else {
            None
        };
        let cap = max_block.max(64);
        let controls = dsp
            .params()
            .filter(|p| p.kind.is_writable())
            .map(|p| p.path.as_str().into())
            .collect();
        Ok(Self {
            dsp,
            right,
            in_l: vec![0.0; cap],
            in_r: vec![0.0; cap],
            out_l: vec![0.0; cap],
            out_r: vec![0.0; cap],
            max_block: cap,
            controls,
            twin: None,
        })
    }

    pub fn set_param(&mut self, name: &str, value: f64) -> Result<(), FaustError> {
        if let Some(twin) = &mut self.twin {
            twin.set_param(name, value)?;
        }
        if let Some(right) = &mut self.right {
            right.set_param_value(name, value)?;
        }
        self.dsp.set_param_value(name, value)
    }

    pub fn get_param(&self, name: &str) -> Result<f64, FaustError> {
        self.dsp.get_param_value(name)
    }

    pub fn params(&self) -> impl Iterator<Item = &FaustParam> {
        self.dsp.params()
    }

    /// Paths of the writable controls (sliders, buttons, entries) in the program's order: index
    /// `i` here is index `i` of [`LiveDspNode::set_control_by_index`] and of
    /// `Command::LiveParamByIndex`.
    pub fn controls(&self) -> &[Box<str>] {
        &self.controls
    }

    pub fn num_inputs(&self) -> usize {
        self.dsp.get_num_inputs()
    }

    pub fn num_outputs(&self) -> usize {
        self.dsp.get_num_outputs()
    }
}

impl LiveDspNode for FaustLiveNode {
    fn twin(&mut self) -> Option<&mut dyn LiveDspNode> {
        self.twin.as_deref_mut().map(|twin| twin as &mut dyn LiveDspNode)
    }

    fn set_sample_rate(&mut self, fs: f64) {
        if let Some(twin) = &mut self.twin {
            twin.set_sample_rate(fs);
        }
        for dsp in core::iter::once(&mut self.dsp).chain(&mut self.right) {
            dsp.init(fs.round() as i32);
        }
    }

    fn reset(&mut self) {
        for dsp in core::iter::once(&mut self.dsp).chain(&mut self.right) {
            dsp.instance_clear();
        }
    }

    fn set_control(&mut self, name: &str, value: f64) -> bool {
        // Looked up first: the error `set_param` builds for a bad name allocates.
        value.is_finite()
            && self.dsp.param(name).is_some_and(|p| p.kind.is_writable())
            && self.set_param(name, value).is_ok()
    }

    fn set_control_by_index(&mut self, index: usize, value: f64) -> bool {
        // The path was stored when the program was compiled: nothing is built here.
        let Some(path) = self.controls.get(index) else {
            return false;
        };
        if !value.is_finite() {
            return false;
        }
        if let Some(twin) = &mut self.twin {
            twin.set_control_by_index(index, value);
        }
        let mut set = true;
        for dsp in core::iter::once(&mut self.dsp).chain(&mut self.right) {
            set &= dsp.set_param_value(path, value).is_ok();
        }
        set
    }

    fn process_in_place(&mut self, left: &mut [f32], right: &mut [f32]) {
        let total = left.len().min(right.len());
        let n_in = self.dsp.get_num_inputs();
        let n_out = self.dsp.get_num_outputs();
        if total == 0 || n_out == 0 {
            return;
        }
        let mut off = 0;
        while off < total {
            let chunk = (total - off).min(self.max_block);
            self.in_l[..chunk].copy_from_slice(&left[off..off + chunk]);
            self.in_r[..chunk].copy_from_slice(&right[off..off + chunk]);

            let res = match (n_in, n_out) {
                (2, 2) => self.dsp.compute(
                    chunk,
                    &[&self.in_l[..chunk], &self.in_r[..chunk]],
                    &mut [&mut self.out_l[..chunk], &mut self.out_r[..chunk]],
                ),
                (1, 1) => {
                    let l = self
                        .dsp
                        .compute(chunk, &[&self.in_l[..chunk]], &mut [&mut self.out_l[..chunk]]);
                    let r = self.right.as_mut().map_or(Ok(()), |dsp| {
                        dsp.compute(chunk, &[&self.in_r[..chunk]], &mut [&mut self.out_r[..chunk]])
                    });
                    l.and(r)
                }
                (0, 2) => self
                    .dsp
                    .compute(chunk, &[], &mut [&mut self.out_l[..chunk], &mut self.out_r[..chunk]]),
                (0, 1) => {
                    let r = self.dsp.compute(chunk, &[], &mut [&mut self.out_l[..chunk]]);
                    self.out_r[..chunk].copy_from_slice(&self.out_l[..chunk]);
                    r
                }
                // Any other shape has no place in a stereo chain: keep the signal.
                _ => return,
            };

            if res.is_ok() {
                left[off..off + chunk].copy_from_slice(&self.out_l[..chunk]);
                right[off..off + chunk].copy_from_slice(&self.out_r[..chunk]);
            }
            off += chunk;
        }
    }
}
