use lau_signal_processing::convolution::{convolve_direct, fft, ifft};
use lau_signal_processing::filters::{FirFilter, IirFilter};
use num_complex::Complex64;

#[test]
fn fft_parseval_and_inverse() {
    let x: Vec<Complex64> = (0..16)
        .map(|i| Complex64::new((i as f64 * 0.7).sin(), 0.0))
        .collect();
    let spec = fft(&x);
    let time_energy: f64 = x.iter().map(|v| v.norm_sqr()).sum();
    let freq_energy: f64 = spec.iter().map(|v| v.norm_sqr()).sum::<f64>() / 16.0;
    assert!((time_energy - freq_energy).abs() < 1e-9);
    let back = ifft(&spec);
    for (a, b) in x.iter().zip(back.iter()) {
        assert!((a - b).norm() < 1e-10);
    }
}

#[test]
fn fir_highpass_has_offcentre_taps_and_blocks_dc() {
    // Regression: highpass sinc must use sin(2*pi*fc*n), not sin(pi*n).
    let hp = FirFilter::design_windowed(20, 0.2, "hann", "highpass");
    assert!(hp.coeffs.iter().filter(|c| c.abs() > 1e-6).count() > 5);
    let out = hp.filter(&vec![1.0; 200]);
    assert!(out[199].abs() < 0.05, "DC through highpass: {}", out[199]);
}

#[test]
fn butterworth_lowpass_unity_dc_and_convolution() {
    let lp = IirFilter::butterworth(4, 0.1, "lowpass");
    let out = lp.filter(&vec![1.0; 500]);
    assert!((out[499] - 1.0).abs() < 1e-6);
    assert_eq!(
        convolve_direct(&[1.0, 2.0, 3.0], &[1.0, 1.0]),
        vec![1.0, 3.0, 5.0, 3.0]
    );
}
