//! sigpi-glm core: fast GLM fitting for one-hot categorical rating factors.
pub mod family;
pub mod fit;
pub mod linalg;

pub use family::{Family, Link};
pub use fit::{fit, Data, FitResult, GlmError, Options, Timings};
