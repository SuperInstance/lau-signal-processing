use lau_signal_processing::*;
use num_complex::Complex64;
use std::f64::consts::PI;

fn gain(f: &IirFilter, hz: f64) -> f64 {
    iir_freq_response(f, &[hz])[0].norm()
}

/// Chebyshev polynomial T_n(x).
fn cheb(n: usize, x: f64) -> f64 {
    let (mut a, mut b) = (1.0, x);
    for _ in 1..n {
        (a, b) = (b, 2.0 * x * b - a);
    }
    b
}

#[test]
fn iir_designs_match_the_textbook_magnitude() {
    let ripple: f64 = 1.0;
    let eps2 = 10f64.powf(ripple / 10.0) - 1.0;
    for order in 1..=8 {
        for cutoff in [0.05, 0.13, 0.25, 0.4] {
            for kind in ["lowpass", "highpass"] {
                let bw = IirFilter::butterworth(order, cutoff, kind).unwrap();
                let ch = IirFilter::chebyshev(order, cutoff, ripple, kind).unwrap();
                for hz in [0.01, 0.1, 0.2, 0.3, 0.45] {
                    let mut x = (PI * hz).tan() / (PI * cutoff).tan();
                    if kind == "highpass" {
                        x = 1.0 / x;
                    }
                    let want_bw = 1.0 / (1.0 + x.powi(2 * order as i32)).sqrt();
                    let want_ch = 1.0 / (1.0 + eps2 * cheb(order, x).powi(2)).sqrt();
                    assert!(
                        (gain(&bw, hz) - want_bw).abs() < 1e-7,
                        "bw {order} {cutoff} {kind} {hz}"
                    );
                    assert!(
                        (gain(&ch, hz) - want_ch).abs() < 1e-7,
                        "ch {order} {cutoff} {kind} {hz}"
                    );
                }
            }
        }
    }
}

#[test]
fn highpass_fir_passes_nyquist_only() {
    let f = FirFilter::design_windowed(100, 0.1, "hamming", "highpass").unwrap();
    let h = fir_freq_response(&f, &[0.0, 0.5]);
    assert!(h[0].norm() < 0.01 && (h[1].norm() - 1.0).abs() < 0.01);
}

#[test]
fn fft_of_any_length_matches_the_plain_dft() {
    for n in 1..50usize {
        let x: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new((i as f64 * 1.3).sin(), (i as f64 * 0.7).cos()))
            .collect();
        let got = fft(&x);
        for (k, g) in got.iter().enumerate() {
            let want: Complex64 = (0..n)
                .map(|i| x[i] * Complex64::from_polar(1.0, -2.0 * PI * (i * k) as f64 / n as f64))
                .sum();
            assert!((g - want).norm() < 1e-9, "n={n} k={k}");
        }
    }
}

#[test]
fn stft_and_back_returns_the_signal() {
    for (n, win, hop, size) in [(100, 16, 4, 64), (5, 8, 8, 8), (103, 32, 16, 32)] {
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() + 0.2).collect();
        let s = stft(&x, win, hop, size).unwrap();
        let y = istft(&s, hop, size, n).unwrap();
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 1e-9, "n={n} {a} {b}");
        }
    }
}

#[test]
fn group_delay_of_a_long_delay() {
    let mut c = vec![0.0; 41];
    c[40] = 1.0;
    let freqs: Vec<f64> = (0..200).map(|i| i as f64 * 0.002).collect();
    let h = fir_freq_response(&FirFilter::new(c), &freqs);
    assert!(group_delay(&h, 0.002)
        .iter()
        .all(|d| (d - 40.0).abs() < 1e-6));
}

#[test]
fn zero_block_size_and_empty_input_do_not_hang_or_panic() {
    assert!(convolve_direct(&[], &[]).is_empty());
    assert!(group_delay(&[], 0.1).is_empty());
    assert!(cross_correlation(&[], &[], None).is_empty());
}
