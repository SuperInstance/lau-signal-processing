//! Filter frequency response: magnitude, phase, group delay.

use crate::filters::{FirFilter, IirFilter};
use num_complex::Complex64;

/// Compute frequency response of an FIR filter at normalized frequencies.
pub fn fir_freq_response(filter: &FirFilter, freqs: &[f64]) -> Vec<Complex64> {
    freqs
        .iter()
        .map(|&f| {
            let mut h = Complex64::new(0.0, 0.0);
            for (n, &b) in filter.coeffs.iter().enumerate() {
                let angle = -2.0 * std::f64::consts::PI * f * n as f64;
                h += b * Complex64::from_polar(1.0, angle);
            }
            h
        })
        .collect()
}

/// Compute frequency response of an IIR filter at normalized frequencies.
pub fn iir_freq_response(filter: &IirFilter, freqs: &[f64]) -> Vec<Complex64> {
    freqs
        .iter()
        .map(|&f| {
            // Sections are far more accurate than the multiplied-out form.
            if !filter.sos.is_empty() {
                let z = Complex64::from_polar(1.0, -2.0 * std::f64::consts::PI * f);
                return filter.sos.iter().fold(Complex64::new(1.0, 0.0), |h, s| {
                    h * (s[0] + z * (s[1] + z * s[2])) / (s[3] + z * (s[4] + z * s[5]))
                });
            }
            let mut num = Complex64::new(0.0, 0.0);
            for (n, &b) in filter.b.iter().enumerate() {
                let angle = -2.0 * std::f64::consts::PI * f * n as f64;
                num += b * Complex64::from_polar(1.0, angle);
            }
            let mut den = Complex64::new(0.0, 0.0);
            for (n, &a) in filter.a.iter().enumerate() {
                let angle = -2.0 * std::f64::consts::PI * f * n as f64;
                den += a * Complex64::from_polar(1.0, angle);
            }
            // At a pole on the unit circle this is infinite.
            num / den
        })
        .collect()
}

/// Compute magnitude response in dB.
pub fn magnitude_db(response: &[Complex64]) -> Vec<f64> {
    response
        .iter()
        .map(|h| 20.0 * h.norm().max(1e-30).log10())
        .collect()
}

/// Compute phase response in radians (unwrapped approximation).
pub fn phase_response(response: &[Complex64]) -> Vec<f64> {
    response.iter().map(|h| h.arg()).collect()
}

/// Compute group delay (samples) via numerical differentiation of phase.
pub fn group_delay(response: &[Complex64], freq_step: f64) -> Vec<f64> {
    let phases: Vec<f64> = phase_response(response);
    let n = phases.len();
    if n < 3 || freq_step == 0.0 || !freq_step.is_finite() {
        return vec![f64::NAN; n];
    }
    let mut gd = vec![0.0; n];
    // Phase step between neighbours, wrapped into [-pi, pi)
    let step = |a: f64, b: f64| {
        (b - a + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI) - std::f64::consts::PI
    };
    for i in 1..n - 1 {
        let change = step(phases[i - 1], phases[i]) + step(phases[i], phases[i + 1]);
        gd[i] = -change / (2.0 * freq_step * 2.0 * std::f64::consts::PI);
    }
    gd[0] = gd[1];
    gd[n - 1] = gd[n - 2];
    gd
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_fir_magnitude_dc() {
        let fir = FirFilter::new(vec![0.25, 0.5, 0.25]);
        let resp = fir_freq_response(&fir, &[0.0]);
        // DC gain = sum of coefficients
        assert_relative_eq!(resp[0].norm(), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_fir_magnitude_nyquist() {
        let fir = FirFilter::new(vec![0.5, -0.5]);
        let resp = fir_freq_response(&fir, &[0.5]);
        assert_relative_eq!(resp[0].norm(), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_iir_magnitude_dc() {
        let iir = IirFilter::butterworth(2, 0.25, "lowpass").unwrap();
        let resp = iir_freq_response(&iir, &[0.0]);
        // DC gain should be ~1 for normalized Butterworth
        assert_relative_eq!(resp[0].norm(), 1.0, epsilon = 0.2);
    }

    #[test]
    fn test_magnitude_db() {
        let resp = vec![Complex64::new(1.0, 0.0), Complex64::new(0.1, 0.0)];
        let db = magnitude_db(&resp);
        assert_relative_eq!(db[0], 0.0, epsilon = 1e-10);
        assert_relative_eq!(db[1], -20.0, epsilon = 1e-10);
    }

    #[test]
    fn test_group_delay_basic() {
        let fir = FirFilter::new(vec![0.5, 0.5]);
        let freqs: Vec<f64> = (0..50).map(|i| i as f64 / 100.0).collect();
        let resp = fir_freq_response(&fir, &freqs);
        let gd = group_delay(&resp, 0.01);
        // Linear-phase FIR should have constant group delay = (N-1)/2 = 0.5
        // Just check it's finite
        assert!(gd.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_lowpass_attenuation() {
        let fir = FirFilter::design_windowed(80, 0.15, "hann", "lowpass").unwrap();
        let freqs = [0.05, 0.15, 0.35, 0.49];
        let resp = fir_freq_response(&fir, &freqs);
        let mag: Vec<f64> = resp.iter().map(|h| h.norm()).collect();
        assert!(
            mag[0] > 0.3,
            "Passband should have significant gain: {}",
            mag[0]
        );
        assert!(mag[3] < 0.1, "Stopband should be attenuated: {}", mag[3]);
    }
}
