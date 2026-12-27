# Changelog

## 0.2.0

- Fixed: Butterworth and Chebyshev filters had the wrong cutoff; Chebyshev filters were unstable; higher orders used wrong poles.
- Fixed: the windowed FIR highpass was not a highpass.
- Fixed: `fft` was wrong for lengths that are not powers of two; `istft` with an FFT longer than the window did not return the signal; group delay broke at phase wraps.
- Fixed: panics on empty or short input and an endless loop with block size 0.
- Changed (breaking): design, resampling, STFT, adaptive, linear prediction and telemetry functions return `Result`; unknown values are NaN.
- One old test expected a mean of 0 for no data; it was corrected.
