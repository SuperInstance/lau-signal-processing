/// A setting or input that cannot be used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DspError(pub String);

impl std::fmt::Display for DspError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DspError {}

pub(crate) fn require(ok: bool, what: &str) -> Result<(), DspError> {
    if ok {
        Ok(())
    } else {
        Err(DspError(what.to_string()))
    }
}

/// Longest buffer a single call will allocate.
pub(crate) const MAX_LEN: usize = 1 << 26;
