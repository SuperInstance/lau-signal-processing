//! FIR and IIR filter design (Butterworth, Chebyshev, windowing, bilinear transform).

use crate::error::{require, DspError};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

/// FIR filter coefficients.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirFilter {
    /// Feed-forward taps (b coefficients).
    pub coeffs: Vec<f64>,
}

impl FirFilter {
    pub fn new(coeffs: Vec<f64>) -> Self {
        Self { coeffs }
    }

    /// Design FIR filter via windowing method.
    pub fn design_windowed(
        order: usize,
        cutoff: f64,
        window: &str,
        filter_type: &str,
    ) -> Result<Self, DspError> {
        let highpass = is_highpass(filter_type)?;
        require(
            cutoff > 0.0 && cutoff < 0.5,
            "cutoff must be between 0 and 0.5",
        )?;
        require(order <= 1 << 20, "order is too large")?;
        require(
            !highpass || order.is_multiple_of(2),
            "a highpass needs an even order (an odd one has no gain at Nyquist)",
        )?;
        require(
            matches!(window, "rectangular" | "hann" | "hamming" | "blackman"),
            "window must be rectangular, hann, hamming or blackman",
        )?;
        let num_taps = order + 1;
        let mut coeffs = Vec::with_capacity(num_taps);
        let m = order as f64;

        for n in 0..num_taps {
            let nm = n as f64 - m / 2.0;
            let low = if nm.abs() < 1e-10 {
                2.0 * cutoff
            } else {
                (2.0 * cutoff * std::f64::consts::PI * nm).sin() / (std::f64::consts::PI * nm)
            };
            // Highpass by spectral inversion: an impulse minus the lowpass.
            let ideal = match (highpass, nm.abs() < 1e-10) {
                (false, _) => low,
                (true, true) => 1.0 - low,
                (true, false) => -low,
            };
            let w = if order == 0 {
                1.0
            } else {
                apply_window(n, num_taps, window)
            };
            coeffs.push(ideal * w);
        }
        Ok(Self { coeffs })
    }

    /// Apply filter to input signal (direct-form convolution).
    pub fn filter(&self, input: &[f64]) -> Vec<f64> {
        let n = input.len();
        let m = self.coeffs.len();
        let mut output = vec![0.0; n];
        for i in 0..n {
            for j in 0..m {
                if i >= j {
                    output[i] += self.coeffs[j] * input[i - j];
                }
            }
        }
        output
    }
}

fn is_highpass(filter_type: &str) -> Result<bool, DspError> {
    match filter_type {
        "lowpass" => Ok(false),
        "highpass" => Ok(true),
        _ => Err(DspError(
            "filter type must be lowpass or highpass".to_string(),
        )),
    }
}

/// Highest IIR order designed.
const MAX_IIR_ORDER: usize = 32;

fn check_iir(order: usize, cutoff: f64) -> Result<(), DspError> {
    require(
        (1..=MAX_IIR_ORDER).contains(&order),
        "order must be 1 to 32",
    )?;
    require(
        cutoff > 0.0 && cutoff < 0.5,
        "cutoff must be between 0 and 0.5",
    )
}

/// Second-order sections from the analog poles of a lowpass prototype with
/// its edge at 1 rad/s, using the bilinear transform s = (z-1)/(z+1).
/// `edge_gain` is the gain wanted at DC (lowpass) or Nyquist (highpass).
fn sections(
    order: usize,
    cutoff: f64,
    highpass: bool,
    edge_gain: f64,
    pole: impl Fn(usize) -> Complex64,
) -> IirFilter {
    let wc = (std::f64::consts::PI * cutoff).tan();
    let one = Complex64::new(1.0, 0.0);
    let z_eval = if highpass { -1.0 } else { 1.0 };
    let sign = if highpass { -1.0 } else { 1.0 };
    let mut sos: Vec<[f64; 6]> = Vec::new();
    // Poles k and order-1-k are conjugates; an odd order has one real pole.
    for k in 0..order.div_ceil(2) {
        let real = 2 * k + 1 == order;
        let proto = pole(k);
        let s = if highpass { wc / proto } else { proto * wc };
        let z = (one + s) / (one - s);
        let mut section = if real {
            [1.0, sign, 0.0, 1.0, -z.re, 0.0]
        } else {
            [1.0, 2.0 * sign, 1.0, 1.0, -2.0 * z.re, z.norm_sqr()]
        };
        let num = section[0] + section[1] * z_eval + section[2];
        let den = 1.0 + section[4] * z_eval + section[5];
        for b in &mut section[..3] {
            *b *= den / num;
        }
        sos.push(section);
    }
    if let Some(first) = sos.first_mut() {
        for b in &mut first[..3] {
            *b *= edge_gain;
        }
    }
    let (b, a) = combine_sos(&sos);
    IirFilter { b, a, sos }
}

fn apply_window(n: usize, size: usize, window: &str) -> f64 {
    let n_f = n as f64;
    let size_f = (size - 1) as f64;
    match window {
        "hann" => 0.5 * (1.0 - (2.0 * std::f64::consts::PI * n_f / size_f).cos()),
        "hamming" => 0.54 - 0.46 * (2.0 * std::f64::consts::PI * n_f / size_f).cos(),
        "blackman" => {
            0.42 - 0.5 * (2.0 * std::f64::consts::PI * n_f / size_f).cos()
                + 0.08 * (4.0 * std::f64::consts::PI * n_f / size_f).cos()
        }
        _ => 1.0,
    }
}

/// IIR filter using second-order sections (biquad cascade).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IirFilter {
    /// Numerator (b) coefficients (combined).
    pub b: Vec<f64>,
    /// Denominator (a) coefficients (combined, a[0] = 1.0).
    pub a: Vec<f64>,
    /// Second-order sections: each is [b0, b1, b2, 1.0, a1, a2].
    pub sos: Vec<[f64; 6]>,
}

impl IirFilter {
    pub fn new(b: Vec<f64>, a: Vec<f64>) -> Self {
        Self { b, a, sos: vec![] }
    }

    /// Design Butterworth filter.
    /// Uses analog prototype → bilinear transform → SOS cascade.
    pub fn butterworth(order: usize, cutoff: f64, filter_type: &str) -> Result<Self, DspError> {
        let highpass = is_highpass(filter_type)?;
        check_iir(order, cutoff)?;
        Ok(sections(order, cutoff, highpass, 1.0, |k| {
            let theta = std::f64::consts::PI * (2 * k + 1) as f64 / (2 * order) as f64
                + std::f64::consts::FRAC_PI_2;
            Complex64::from_polar(1.0, theta)
        }))
    }

    /// Chebyshev type I. `cutoff` is where the passband ripple ends.
    pub fn chebyshev(
        order: usize,
        cutoff: f64,
        ripple_db: f64,
        filter_type: &str,
    ) -> Result<Self, DspError> {
        let highpass = is_highpass(filter_type)?;
        check_iir(order, cutoff)?;
        require(
            ripple_db > 0.0 && ripple_db <= 60.0,
            "ripple must be over 0 and at most 60 dB",
        )?;
        let eps = (10.0_f64.powf(ripple_db / 10.0) - 1.0).sqrt();
        let alpha = (1.0 / eps).asinh() / order as f64;
        // An even order starts at the bottom of the ripple.
        let edge = if order.is_multiple_of(2) {
            1.0 / (1.0 + eps * eps).sqrt()
        } else {
            1.0
        };
        Ok(sections(order, cutoff, highpass, edge, |k| {
            let theta = std::f64::consts::PI * (2 * k + 1) as f64 / (2 * order) as f64;
            Complex64::new(-alpha.sinh() * theta.sin(), alpha.cosh() * theta.cos())
        }))
    }

    /// Apply IIR filter using SOS (numerically stable).
    pub fn filter(&self, input: &[f64]) -> Vec<f64> {
        if self.sos.is_empty() {
            return self.filter_direct(input);
        }
        let mut signal = input.to_vec();
        for section in &self.sos {
            signal = Self::apply_sos_section(section, &signal);
        }
        signal
    }

    fn apply_sos_section(section: &[f64; 6], input: &[f64]) -> Vec<f64> {
        let b0 = section[0];
        let b1 = section[1];
        let b2 = section[2];
        let a1 = section[4];
        let a2 = section[5];
        let n = input.len();
        let mut output = vec![0.0; n];
        let mut w1 = 0.0f64;
        let mut w2 = 0.0f64;
        for i in 0..n {
            let w0 = input[i] - a1 * w1 - a2 * w2;
            output[i] = b0 * w0 + b1 * w1 + b2 * w2;
            w2 = w1;
            w1 = w0;
        }
        output
    }

    fn filter_direct(&self, input: &[f64]) -> Vec<f64> {
        let n = input.len();
        let a0 = self.a.first().copied().unwrap_or(1.0);
        if a0 == 0.0 || !a0.is_finite() {
            return vec![f64::NAN; n];
        }
        let nb = self.b.len();
        let na = self.a.len();
        let nf = nb.max(na).max(1);
        let mut w = vec![0.0; nf];
        let mut output = vec![0.0; n];
        for i in 0..n {
            let y = self.b.first().copied().unwrap_or(0.0) / a0 * input[i] + w[0];
            for j in 1..nf {
                let bj = self.b.get(j).copied().unwrap_or(0.0) / a0;
                let aj = self.a.get(j).copied().unwrap_or(0.0) / a0;
                w[j - 1] = bj * input[i] - aj * y + w.get(j).copied().unwrap_or(0.0);
            }
            output[i] = y;
        }
        output
    }
}

/// Combine second-order sections into a single transfer function.
fn combine_sos(sos: &[[f64; 6]]) -> (Vec<f64>, Vec<f64>) {
    let mut b = vec![1.0_f64];
    let mut a = vec![1.0_f64];
    for section in sos {
        let sb = [section[0], section[1], section[2]];
        let sa = [section[3], section[4], section[5]];
        b = poly_mul(&b, &sb);
        a = poly_mul(&a, &sa);
    }
    // Normalize a[0] = 1
    if a[0].abs() > 1e-15 {
        let a0 = a[0];
        b = b.iter().map(|x| x / a0).collect();
        a = a.iter().map(|x| x / a0).collect();
    }
    (b, a)
}

fn poly_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut result = vec![0.0; a.len() + b.len() - 1];
    for i in 0..a.len() {
        for j in 0..b.len() {
            result[i + j] += a[i] * b[j];
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_fir_rectangular_window() {
        let fir = FirFilter::design_windowed(10, 0.1, "rectangular", "lowpass").unwrap();
        assert_eq!(fir.coeffs.len(), 11);
    }

    #[test]
    fn test_fir_hann_window() {
        let fir = FirFilter::design_windowed(20, 0.2, "hann", "lowpass").unwrap();
        assert_eq!(fir.coeffs.len(), 21);
        assert_relative_eq!(fir.coeffs[0], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_fir_highpass() {
        let fir = FirFilter::design_windowed(10, 0.2, "hamming", "highpass").unwrap();
        assert_eq!(fir.coeffs.len(), 11);
    }

    #[test]
    fn test_fir_filter_identity() {
        let fir = FirFilter::new(vec![1.0]);
        let output = fir.filter(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(output, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_fir_filter_moving_average() {
        let fir = FirFilter::new(vec![0.5, 0.5]);
        let output = fir.filter(&[2.0, 4.0, 6.0]);
        assert_relative_eq!(output[0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(output[1], 3.0, epsilon = 1e-10);
        assert_relative_eq!(output[2], 5.0, epsilon = 1e-10);
    }

    #[test]
    fn test_iir_butterworth_lowpass() {
        let iir = IirFilter::butterworth(4, 0.1, "lowpass").unwrap();
        assert_relative_eq!(iir.a[0], 1.0, epsilon = 1e-10);
        // High frequency signal at 0.4 normalized freq
        let input: Vec<f64> = (0..2000)
            .map(|i| (2.0 * std::f64::consts::PI * 0.4 * i as f64).sin())
            .collect();
        let output = iir.filter(&input);
        let out_rms = (output[1000..].iter().map(|x| x * x).sum::<f64>() / 1000.0).sqrt();
        let in_rms = (input[1000..].iter().map(|x| x * x).sum::<f64>() / 1000.0).sqrt();
        assert!(
            out_rms < in_rms * 0.1,
            "Should attenuate: in={}, out={}",
            in_rms,
            out_rms
        );
    }

    #[test]
    fn test_iir_butterworth_passes_low() {
        let iir = IirFilter::butterworth(4, 0.1, "lowpass").unwrap();
        let input: Vec<f64> = (0..2000)
            .map(|i| (2.0 * std::f64::consts::PI * 0.01 * i as f64 / 1000.0).sin())
            .collect();
        let output = iir.filter(&input);
        let out_rms = (output[1000..].iter().map(|x| x * x).sum::<f64>() / 1000.0).sqrt();
        let in_rms = (input[1000..].iter().map(|x| x * x).sum::<f64>() / 1000.0).sqrt();
        assert!(
            out_rms > in_rms * 0.5,
            "Should pass low freq: in={}, out={}",
            in_rms,
            out_rms
        );
    }

    #[test]
    fn test_iir_chebyshev() {
        let iir = IirFilter::chebyshev(4, 0.1, 1.0, "lowpass").unwrap();
        assert_relative_eq!(iir.a[0], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_iir_filter_stability() {
        let iir = IirFilter::butterworth(2, 0.25, "lowpass").unwrap();
        let output = iir.filter(&vec![1.0; 100]);
        assert!(output.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_blackman_window() {
        let fir = FirFilter::design_windowed(20, 0.2, "blackman", "lowpass").unwrap();
        assert_eq!(fir.coeffs.len(), 21);
        assert_relative_eq!(fir.coeffs[0], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_iir_butterworth_dc_gain() {
        let iir = IirFilter::butterworth(4, 0.1, "lowpass").unwrap();
        let input = vec![1.0; 500];
        let output = iir.filter(&input);
        let steady = output[400..].iter().sum::<f64>() / 100.0;
        assert_relative_eq!(steady, 1.0, epsilon = 0.01);
    }
}
