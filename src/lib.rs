//! # lau-signal-processing
//!
//! Digital signal processing — filters, transforms, spectral analysis,
//! and adaptive filtering for agent telemetry streams.

#![allow(clippy::needless_range_loop)]

pub mod adaptive;
pub mod convolution;
pub mod correlation;
mod error;
pub mod filters;
pub mod frequency_response;
pub mod linear_prediction;
pub mod resampling;
pub mod telemetry;
pub mod timefreq;

pub use adaptive::*;
pub use convolution::*;
pub use correlation::*;
pub use error::DspError;
pub use filters::*;
pub use frequency_response::*;
pub use linear_prediction::*;
pub use resampling::*;
pub use telemetry::*;
pub use timefreq::*;
