// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

//! How a Faust program of each channel shape sits in the stereo chain.

#![forbid(unsafe_code)]
#![cfg(feature = "faust")]

use aurelia_core::LiveDspNode;
use aurelia_host::{FaustBackend, FaustLiveNode};

const LEN: usize = 256;

fn run(source: &str) -> ([f32; LEN], [f32; LEN]) {
    let mut node =
        FaustLiveNode::from_source("t", source, 48_000.0, 64, FaustBackend::Interp).unwrap_or_else(|e| panic!("{e:?}"));
    let (mut l, mut r) = ([0.5f32; LEN], [-0.25f32; LEN]);
    node.process_in_place(&mut l, &mut r);
    (l, r)
}

#[test]
fn a_mono_program_processes_each_channel_on_its_own() {
    let (l, r) = run("process = *(0.5);");
    assert_eq!((l, r), ([0.25; LEN], [-0.125; LEN]));
}

#[test]
fn a_shape_the_chain_cannot_feed_keeps_the_signal() {
    for source in ["process = _ <: _, _;", "process = _, _ :> _;", "process = _, _, _, _;"] {
        let (l, r) = run(source);
        assert_eq!((l, r), ([0.5; LEN], [-0.25; LEN]), "{source}");
    }
}

#[test]
fn a_faust_node_brings_the_second_instance_a_move_needs() {
    let mut node = FaustLiveNode::from_source(
        "g",
        "g = hslider(\"gain\", 0.5, 0, 1, 0.01); process = *(g), *(g);",
        48_000.0,
        64,
        FaustBackend::Interp,
    )
    .unwrap();
    // A control set on the node reaches both.
    assert!(node.set_control("gain", 0.25));
    let (mut l, mut r) = ([1.0f32; 8], [1.0f32; 8]);
    node.twin().expect("a second instance").process_in_place(&mut l, &mut r);
    assert_eq!(l, [0.25; 8]);
}

#[test]
fn a_control_can_be_set_by_its_index_on_every_instance() {
    let mut node = FaustLiveNode::from_source(
        "g",
        "g = hslider(\"gain\", 0.5, 0, 1, 0.01); process = *(g);",
        48_000.0,
        64,
        FaustBackend::Interp,
    )
    .unwrap();
    assert_eq!(node.controls().len(), 1);
    assert!(node.set_control_by_index(0, 0.25));
    assert!(!node.set_control_by_index(1, 0.25));
    assert!(!node.set_control_by_index(0, f64::NAN));
    // Mono: the right channel runs a second instance, and the twin has both.
    let (mut l, mut r) = ([1.0f32; 8], [1.0f32; 8]);
    node.process_in_place(&mut l, &mut r);
    assert_eq!((l, r), ([0.25; 8], [0.25; 8]));
    node.twin().expect("a second instance").process_in_place(&mut l, &mut r);
    assert_eq!((l, r), ([0.0625; 8], [0.0625; 8]));
}
