# lau-signal-processing

Digital signal processing library — filters, transforms, spectral analysis, and adaptive filtering for agent telemetry streams.

## Features

- **Filters**: FIR design via windowing, IIR via bilinear transform (Butterworth, Chebyshev)
- **Frequency Response**: Magnitude, phase, group delay analysis
- **Convolution**: Direct, FFT-based overlap-save, overlap-add
- **Correlation**: Auto-correlation and cross-correlation
- **Resampling**: Decimation, interpolation, rational resampling (`resample_polyphase` interpolates then decimates; it is not a polyphase structure)
- **Adaptive Filters**: LMS and RLS algorithms
- **Time-Frequency**: STFT and spectrogram computation
- **Linear Prediction**: Levinson-Durbin recursion, reflection coefficients
- **Telemetry Monitoring**: Filter noise from agent telemetry streams, anomaly detection

## Usage

```rust
use lau_signal_processing::filters::IirFilter;

let signal: Vec<f64> = (0..200).map(|i| (i as f64 * 0.1).sin()).collect();
// Design a 4th-order Butterworth lowpass filter
let filter = IirFilter::butterworth(4, 0.1, "lowpass").unwrap();
let filtered = filter.filter(&signal);
```

## Errors and limits

Design, resampling, STFT, adaptive filtering, linear prediction and telemetry functions return `Result`. A cutoff outside (0, 0.5), an unknown filter or window name, an IIR order outside 1 to 32, an odd-order FIR highpass, mismatched lengths or a diverging adaptive filter are errors. Where a number is not known (statistics of nothing, correlation of silence, a sample no STFT frame covers) it is NaN.

The STFT window is a Hann window sampled at half steps, and the last frame is padded with zeros.

## License

MIT
