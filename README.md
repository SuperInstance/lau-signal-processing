# lau-signal-processing

Digital signal processing over `f64` slices: FIR/IIR filter design and
application, FFT-based convolution, correlation, resampling, LMS/RLS
adaptive filters, STFT/spectrogram, Levinson–Durbin linear prediction,
and a telemetry channel with anomaly detection. Frequencies are
normalised cycles per sample throughout: 0 is DC, 0.5 is Nyquist. There
is no sample-rate parameter anywhere — converting hertz to normalised
frequency ($f/f_s$) is the caller's job, and getting it wrong silently
designs the wrong filter.

```toml
[dependencies]
lau-signal-processing = "0.1.1"
```

## Why it exists

How do you clean, transform, and summarise a sampled stream with
classical DSP and no framework? The crate is the textbook toolkit at
slice level. The negative space: no streaming/block-processing state
machines (filters are applied to whole buffers; IIR state starts at
zero each call, so chunked application clicks at boundaries), no
multichannel audio, no codecs, no GPU. For production audio use a
dedicated DSP crate. Earlier documentation was a 29-line feature list
whose single example referenced an undefined variable; this README
replaces it, and one defect found while writing it — the windowed FIR
highpass taps were computed with $\sin(\pi n)$ where the sinc requires
$\sin(2\pi f_c n)$, zeroing every off-centre tap at even orders — is
fixed in this release with a regression test.

## Theory

**FIR.** `FirFilter::design_windowed(order, cutoff, window, type)`
samples the ideal lowpass impulse response
$h\[n] = \sin(2\pi f_c (n-M/2))/(\pi(n-M/2))$ (centre tap $2f_c$),
highpass as $\delta - h$, multiplied by a hann/hamming/blackman window
(unknown window names silently mean rectangular; any `filter_type`
other than `"highpass"` means lowpass). Coefficients are **not**
renormalised after windowing, so DC gain is approximately, not exactly,
unity. `filter` is direct convolution truncated to input length, zero
initial conditions: the first `order` outputs are transient.

**IIR.** `IirFilter::butterworth(order, cutoff, type)` and
`chebyshev(order, cutoff, ripple_db, type)` place analog prototype
poles, pre-warp the cutoff ($\omega_c = \tan(\pi f_c)$), apply the
bilinear transform, and cascade second-order sections, normalised to
unity gain at DC (lowpass) or Nyquist (highpass). Butterworth magnitude
is maximally flat with $|H(f_c)|^2 = 1/2$ (−3 dB at cutoff) up to
bilinear warping; Chebyshev trades passband ripple (specified in dB)
for a steeper transition. Filtering is direct-form over the SOS
cascade with zero initial state.

**FFT/convolution.** `fft` is iterative radix-2 Cooley–Tukey, forward
sign convention $X_k = \sum x_n e^{-2\pi i kn/N}$, unnormalised;
`ifft` carries the $1/N$. **Length must be a power of two**: other
lengths are not rejected and produce wrong results (bit-reversal
truncates $\log_2 N$) — pad before calling. `convolve_direct` is
$O(nm)$ full convolution; overlap-add/save use the FFT in blocks and
agree with direct up to floating-point rounding.

**Correlation.** `autocorrelation(signal, max_lag)` is the biased
estimator normalised by $r\[0\]$, so lag 0 is exactly 1 and values lie
in $\[-1, 1\]$; the bias (dividing by $n$, not $n - \text{lag}$)
shrinks large-lag values toward zero. `cross_correlation` normalises
by the geometric mean of the two signal energies and returns lags
$-(m-1)\dots(m-1)$.

**Resampling.** `decimate` lowpasses (4th-order Butterworth at
$1/(2M)$) then keeps every $M$-th sample starting at index 0 — the
filter transient contaminates early outputs. `interpolate` zero-stuffs,
lowpasses, and scales by $L$. `resample_polyphase(l, m)` is, despite
the name, a cascade of interpolate-then-decimate, not a polyphase
filter bank; the result is correct resampling at cascade cost.

**Adaptive.** `LmsFilter` (step size $\mu$; stability needs
$\mu \lesssim 2/(L \cdot \text{input power})$, unchecked) and
`RlsFilter` (forgetting factor $\lambda$, regularisation $\delta$)
adapt over a buffer and return (output, error) traces.

**Time–frequency / prediction.** `stft`/`spectrogram`/`istft` with
caller window/hop; `levinson_durbin` solves the Yule–Walker equations
from an autocorrelation sequence in $O(p^2)$, returning LPC
coefficients and reflection coefficients; `lpc_synthesize` runs the
all-pole filter. **Telemetry**: timestamped channel, IIR smoothing,
LPC-residual anomaly flags at a caller threshold, summary statistics.

## Worked example

FFT of a unit impulse is flat; of a constant is a DC spike. A
4th-order Butterworth lowpass at $f_c = 0.1$ passes DC at gain 1 and
is −3 dB at cutoff.

```rust
use lau_signal_processing::convolution::{convolve_direct, fft};
use lau_signal_processing::filters::IirFilter;
use num_complex::Complex64;

let impulse: Vec<Complex64> = (0..8)
    .map(|i| Complex64::new(if i == 0 { 1.0 } else { 0.0 }, 0.0))
    .collect();
assert!(fft(&impulse).iter().all(|x| (x.norm() - 1.0).abs() < 1e-12));

assert_eq!(convolve_direct(&[1.0, 2.0, 3.0], &[1.0, 1.0]),
           vec![1.0, 3.0, 5.0, 3.0]);

let lp = IirFilter::butterworth(4, 0.1, "lowpass");
let dc = lp.filter(&vec![1.0; 500]);
assert!((dc[499] - 1.0).abs() < 1e-6); // settled to unity DC gain
```

(`num_complex` is a dependency of this crate; add it to your manifest
to name `Complex64`, or use the real-valued entry points.)

## API guide

Modules: `filters`, `frequency_response`, `convolution`, `correlation`,
`resampling`, `adaptive`, `timefreq`, `linear_prediction`, `telemetry`;
re-exported at the root. Signals are `&[f64]`, spectra
`Vec<Complex64>`. Stringly-typed options (`window`, `filter_type`) fall
back silently as documented above. No error types: invalid parameters
(cutoff outside $(0, 0.5)$, order 0, non-power-of-two FFT length)
produce degenerate or wrong output rather than errors — validate at
your boundary.

## Honest limitations

- Whole-buffer, zero-state filtering; no streaming state.
- FFT length restriction is unenforced (see Theory).
- Filter design covers lowpass/highpass only; no bandpass/bandstop,
  no equiripple (Parks–McClellan) FIR.
- Adaptive filter stability is the caller's problem.
- Frequency-response helpers evaluate at caller frequencies; group
  delay is a finite difference of unwrapped phase and inherits its
  noise near response nulls.

## Not this? Look next

- Need entropy/spectral-flatness style summaries of a spectrum? Use
  [lau-information-theory](https://github.com/SuperInstance/lau-information-theory)
  on the normalised spectrum.
- Need dynamics of the system producing the signal (Lyapunov, attractors)?
  Use [lau-chaos-theory](https://github.com/SuperInstance/lau-chaos-theory).
- Need polynomial/spline approximation of a curve? Use
  [lau-approximation-theory](https://github.com/SuperInstance/lau-approximation-theory).

## Goes with

Recipe: telemetry stream → `decimate` to a sane rate → Butterworth
lowpass → `stft` spectrogram → per-band energy into
[flux-census](https://github.com/SuperInstance/flux-census) or entropy
via [lau-information-theory](https://github.com/SuperInstance/lau-information-theory).
Handoff types: `&[f64]` samples in, `Vec<f64>`/`Vec<Complex64>` out,
normalised frequencies everywhere.

## Help improve / expand

- Checked FFT entry point returning an error for non-power-of-two
  lengths; additive, `fft` keeps its contract.
- Stateful streaming filter structs carrying delay lines across chunks;
  done when chunked and whole-buffer outputs agree exactly.
- A Butterworth design whose DC gain or −3 dB point misses Theory by
  more than rounding falsifies it — submit order/cutoff/response.

## References

- Oppenheim, A. V. & Schafer, R. W. (2010). *Discrete-Time Signal
  Processing*, 3rd ed. Prentice Hall.
- Proakis, J. G. & Manolakis, D. G. (2007). *Digital Signal
  Processing*, 4th ed. Pearson. (Filter design, Levinson–Durbin.)
- Cooley, J. W. & Tukey, J. W. (1965). An algorithm for the machine
  calculation of complex Fourier series. *Math. Comp.* 19, 297–301.

MIT. Dependencies: `nalgebra`, `num-complex`, `serde`.
