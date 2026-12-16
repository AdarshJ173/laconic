//! # laconic-core
//!
//! A neural text codec for links that charge by the byte.
//!
//! The cost of sending a message is its surprisal under a model that sender and
//! receiver share (Shannon, 1948). `laconic-core` makes a small language model
//! that shared model, and turns its predictions into bits with an arithmetic coder.
//!
//! The whole codec path uses **integer arithmetic only**. Integer addition is
//! associative, so any SIMD width or summation order on any CPU gives
//! bit-identical probabilities. An encoder on an x86 server and a decoder in a
//! browser or on a microcontroller therefore always agree, which is what makes
//! neural compression safe to deploy across heterogeneous devices.
//!
//! The crate is `no_std` (with `alloc`), so it runs on microcontrollers.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

pub mod armor;
pub mod cdf;
pub mod codec;
pub mod coder;
pub mod engine;
pub mod fixed;
pub mod model;
