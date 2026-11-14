//! Distribution families and link functions.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    Normal,
    Poisson,
    Gamma,
    Binomial,
    /// Tweedie with variance power p (1 < p < 2 typical).
    Tweedie(f64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Link {
    Identity,
    Log,
    Logit,
}

impl Family {
    pub fn canonical_link(self) -> Link {
        match self {
            Family::Normal => Link::Identity,
            Family::Binomial => Link::Logit,
            _ => Link::Log,
        }
    }

    /// Whether the dispersion is fixed at 1.
    pub fn fixed_dispersion(self) -> bool {
        matches!(self, Family::Poisson | Family::Binomial)
    }

    #[inline(always)]
    pub fn variance(self, mu: f64) -> f64 {
        match self {
            Family::Normal => 1.0,
            Family::Poisson => mu,
            Family::Gamma => mu * mu,
            Family::Binomial => mu * (1.0 - mu),
            Family::Tweedie(p) => mu.powf(p),
        }
    }

    /// Unit deviance d(y, mu) (without prior weight).
    #[inline(always)]
    pub fn unit_deviance(self, y: f64, mu: f64) -> f64 {
        match self {
            Family::Normal => (y - mu) * (y - mu),
            Family::Poisson => {
                let t = if y > 0.0 { y * (y / mu).ln() } else { 0.0 };
                2.0 * (t - (y - mu))
            }
            Family::Gamma => 2.0 * (-(y / mu).ln() + (y - mu) / mu),
            Family::Binomial => {
                let a = if y > 0.0 { y * (y / mu).ln() } else { 0.0 };
                let b = if y < 1.0 { (1.0 - y) * ((1.0 - y) / (1.0 - mu)).ln() } else { 0.0 };
                2.0 * (a + b)
            }
            Family::Tweedie(p) => {
                let a = if y > 0.0 { y.powf(2.0 - p) / ((1.0 - p) * (2.0 - p)) } else { 0.0 };
                let b = y * mu.powf(1.0 - p) / (1.0 - p);
                let c = mu.powf(2.0 - p) / (2.0 - p);
                2.0 * (a - b + c)
            }
        }
    }

    pub fn validate_y(self, y: f64) -> bool {
        match self {
            Family::Normal => y.is_finite(),
            Family::Poisson | Family::Tweedie(_) => y >= 0.0 && y.is_finite(),
            Family::Gamma => y > 0.0 && y.is_finite(),
            Family::Binomial => (0.0..=1.0).contains(&y),
        }
    }
}

impl Link {
    #[inline(always)]
    pub fn inverse(self, eta: f64) -> f64 {
        match self {
            Link::Identity => eta,
            Link::Log => eta.exp(),
            Link::Logit => 1.0 / (1.0 + (-eta).exp()),
        }
    }

    #[inline(always)]
    pub fn link(self, mu: f64) -> f64 {
        match self {
            Link::Identity => mu,
            Link::Log => mu.ln(),
            Link::Logit => (mu / (1.0 - mu)).ln(),
        }
    }

    /// d mu / d eta evaluated at mu.
    #[inline(always)]
    pub fn dmu_deta(self, mu: f64) -> f64 {
        match self {
            Link::Identity => 1.0,
            Link::Log => mu,
            Link::Logit => mu * (1.0 - mu),
        }
    }
}

/// Per-observation weight of the Newton Hessian (observed information, w.r.t. eta,
/// without prior weight). For log link with power variance mu^p the observed information
/// is (p-1) y mu^(1-p) + (2-p) mu^(2-p), positive for 1<=p<=2, which makes full Newton safe
/// and quadratically convergent where Fisher scoring is only linear. Falls back to the
/// expected information `expected` for canonical links or when the observed one is <= 0.
#[inline(always)]
pub fn observed_weight(fam: Family, link: Link, y: f64, mu: f64, expected: f64) -> f64 {
    if link != Link::Log {
        return expected;
    }
    let v = match fam {
        Family::Poisson | Family::Binomial => return expected,
        Family::Gamma => y / mu,
        Family::Normal => mu * (2.0 * mu - y),
        Family::Tweedie(p) => (p - 1.0) * y * mu.powf(1.0 - p) + (2.0 - p) * mu.powf(2.0 - p),
    };
    if v > 0.0 { v } else { expected }
}
