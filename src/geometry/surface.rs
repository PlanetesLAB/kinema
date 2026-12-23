//! Parametric and non-parametric protoplanetary disk emitting surfaces $z(R)$.
//!
//! All radial and vertical coordinates are in astronomical units ($\mathrm{au}$).
//! Surfaces return their unsigned height profile $z(R)$ (typically $z(R) \ge 0$)
//! together with the exact analytical radial slope $\mathrm{d}z/\mathrm{d}R$.
//! Upper ($+z$) and lower ($-z$) emitting layers are selected via
//! [`SurfaceSide`] or paired explicitly with [`SurfacePair`].

use std::f64::consts::FRAC_PI_2;

use spectre::beam::Angle;

use crate::error::KinemaError;
use crate::geometry::coords::SurfaceSide;

/// Exponent threshold above which $\exp(-t)$ underflows to zero in IEEE-754
/// `f64`, preventing $\infty \times 0 = \mathrm{NaN}$ in tapered profiles at
/// $R \gg R_t$.
const TAPER_EXP_UNDERFLOW: f64 = 750.0;

/// Axisymmetric vertical emitting surface $z(R)$ with exact radial slope
/// $\mathrm{d}z/\mathrm{d}R$.
///
/// Implement this trait to couple arbitrary analytical or numerical disk
/// surfaces (including surfaces extracted from 3D `scorpia` models) directly
/// into `kinema`'s projection, masking, and forward-modeling routines.
pub trait Surface {
    /// Evaluates both height $z(R)$ ($\mathrm{au}$) and radial slope
    /// $\mathrm{d}z/\mathrm{d}R$ at cylindrical radius `r_au` ($\mathrm{au}$).
    #[must_use]
    fn height_and_slope(&self, r_au: f64) -> (f64, f64);

    /// Evaluates the emitting height $z(R)$ in $\mathrm{au}$ at cylindrical
    /// radius `r_au` ($\mathrm{au}$).
    #[must_use]
    fn height_au(&self, r_au: f64) -> f64 {
        self.height_and_slope(r_au).0
    }

    /// Evaluates the exact radial slope $\mathrm{d}z/\mathrm{d}R$ at
    /// cylindrical radius `r_au` ($\mathrm{au}$).
    #[must_use]
    fn slope(&self, r_au: f64) -> f64 {
        self.height_and_slope(r_au).1
    }

    /// Evaluates the signed height $\pm z(R)$ in $\mathrm{au}$ on `side`
    /// (`+z` for [`SurfaceSide::Upper`], `-z` for [`SurfaceSide::Lower`]).
    #[must_use]
    fn height_on_side_au(&self, r_au: f64, side: SurfaceSide) -> f64 {
        side.sign() * self.height_au(r_au)
    }

    /// Evaluates the signed radial slope $\pm \mathrm{d}z/\mathrm{d}R$ on `side`.
    #[must_use]
    fn slope_on_side(&self, r_au: f64, side: SurfaceSide) -> f64 {
        side.sign() * self.slope(r_au)
    }

    /// Evaluates both signed height and signed radial slope on `side`.
    #[must_use]
    fn height_and_slope_on_side(&self, r_au: f64, side: SurfaceSide) -> (f64, f64) {
        let s = side.sign();
        let (z, dz) = self.height_and_slope(r_au);
        (s * z, s * dz)
    }
}

impl<S: Surface + ?Sized> Surface for &S {
    fn height_and_slope(&self, r_au: f64) -> (f64, f64) {
        (**self).height_and_slope(r_au)
    }
}

/// Interpolation kernel used by [`TabulatedSurface`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TabulatedKind {
    /// Piecewise linear interpolation between adjacent radial knots.
    Linear,
    /// Natural cubic spline ($z^{\prime\prime} = 0$ at both endpoints), smooth
    /// to $C^2$.
    CubicSpline,
    /// Shape-preserving monotone piecewise cubic Hermite interpolation
    /// (Fritsch--Carlson 1980), smooth to $C^1$ without overshoot near gaps or
    /// sharp inner cavities.
    Pchip,
}

/// Out-of-bounds behavior for [`TabulatedSurface`] outside
/// $[r_{\min}, r_{\max}]$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SurfaceExtrapolation {
    /// Hold the nearest endpoint height with zero radial slope.
    #[default]
    Clamp,
    /// Return $z = 0$ and $\mathrm{d}z/\mathrm{d}R = 0$ outside the tabulated
    /// domain.
    Zero,
    /// Continue linearly from the nearest endpoint using its boundary slope.
    Linear,
}

/// Non-parametric emitting surface $z(R)$ interpolated from strictly ascending
/// radial knots $(r_k, z_k)$ in $\mathrm{au}$.
#[derive(Clone, Debug, PartialEq)]
pub struct TabulatedSurface {
    r_au: Vec<f64>,
    z_au: Vec<f64>,
    /// Second derivatives $y_2$ for [`TabulatedKind::CubicSpline`], or nodal
    /// first derivatives $d_k$ for [`TabulatedKind::Pchip`]; empty for
    /// [`TabulatedKind::Linear`].
    coeffs: Vec<f64>,
    kind: TabulatedKind,
    extrapolation: SurfaceExtrapolation,
}

impl TabulatedSurface {
    /// Constructs a validated tabulated surface from strictly ascending radii
    /// `r_au` ($\mathrm{au}$, $r_0 \ge 0$) and heights `z_au` ($\mathrm{au}$).
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidSurface`] if fewer than two knots are
    /// given, if `r_au` and `z_au` differ in length, if any value is
    /// non-finite, if `r_au[0] < 0`, or if `r_au` is not strictly ascending.
    pub fn new(
        r_au: Vec<f64>,
        z_au: Vec<f64>,
        kind: TabulatedKind,
        extrapolation: SurfaceExtrapolation,
    ) -> Result<Self, KinemaError> {
        let n = r_au.len();
        if n < 2 {
            return Err(KinemaError::InvalidSurface(
                "tabulated surface requires at least two radial knots",
            ));
        }
        if n != z_au.len() {
            return Err(KinemaError::InvalidSurface(
                "tabulated surface r_au and z_au must have equal length",
            ));
        }
        if !r_au[0].is_finite() || r_au[0] < 0.0 || !z_au[0].is_finite() {
            return Err(KinemaError::InvalidSurface(
                "tabulated surface radii must be nonnegative and all values finite",
            ));
        }
        for i in 1..n {
            if !r_au[i].is_finite() || !z_au[i].is_finite() {
                return Err(KinemaError::InvalidSurface(
                    "tabulated surface values must be finite",
                ));
            }
            if r_au[i] <= r_au[i - 1] {
                return Err(KinemaError::InvalidSurface(
                    "tabulated surface radii must be strictly ascending",
                ));
            }
        }

        let coeffs = tabulated_coeffs(&r_au, &z_au, kind);

        Ok(Self {
            r_au,
            z_au,
            coeffs,
            kind,
            extrapolation,
        })
    }

    /// Radial knots in $\mathrm{au}$.
    #[must_use]
    pub fn r_au(&self) -> &[f64] {
        &self.r_au
    }

    /// Tabulated surface heights in $\mathrm{au}$.
    #[must_use]
    pub fn z_au(&self) -> &[f64] {
        &self.z_au
    }

    /// Interpolation kernel used by this surface.
    #[must_use]
    pub const fn kind(&self) -> TabulatedKind {
        self.kind
    }

    /// Out-of-bounds extrapolation strategy used by this surface.
    #[must_use]
    pub const fn extrapolation(&self) -> SurfaceExtrapolation {
        self.extrapolation
    }

    /// Minimum tabulated radius in $\mathrm{au}$.
    #[must_use]
    pub fn r_min_au(&self) -> f64 {
        self.r_au[0]
    }

    /// Maximum tabulated radius in $\mathrm{au}$.
    #[must_use]
    pub fn r_max_au(&self) -> f64 {
        self.r_au[self.r_au.len() - 1]
    }

    fn eval_cell(&self, cell: usize, r_au: f64) -> (f64, f64) {
        eval_tabulated_cell(&self.r_au, &self.z_au, &self.coeffs, self.kind, cell, r_au)
    }
}

impl Surface for TabulatedSurface {
    fn height_and_slope(&self, r_au: f64) -> (f64, f64) {
        let last = self.r_au.len() - 1;
        if r_au < self.r_au[0] {
            return match self.extrapolation {
                SurfaceExtrapolation::Clamp => (self.z_au[0], 0.0),
                SurfaceExtrapolation::Zero => (0.0, 0.0),
                SurfaceExtrapolation::Linear => {
                    let (z0, s0) = self.eval_cell(0, self.r_au[0]);
                    (z0 + s0 * (r_au - self.r_au[0]), s0)
                }
            };
        }
        if r_au > self.r_au[last] {
            return match self.extrapolation {
                SurfaceExtrapolation::Clamp => (self.z_au[last], 0.0),
                SurfaceExtrapolation::Zero => (0.0, 0.0),
                SurfaceExtrapolation::Linear => {
                    let (zn, sn) = self.eval_cell(last - 1, self.r_au[last]);
                    (zn + sn * (r_au - self.r_au[last]), sn)
                }
            };
        }
        let k = self
            .r_au
            .partition_point(|&rk| rk <= r_au)
            .saturating_sub(1)
            .min(last - 1);
        self.eval_cell(k, r_au)
    }
}

/// Built-in parametric and tabulated emitting surfaces $z(R)$ in $\mathrm{au}$.
#[derive(Clone, Debug, PartialEq)]
pub enum EmittingSurface {
    /// Razor-thin midplane disk: $z(R) = 0$.
    Flat,
    /// Constant opening-angle cone: $z(R) = R \tan\psi$.
    Conical {
        /// Tangent of the opening angle $\tan\psi = z/R$.
        tan_psi: f64,
    },
    /// Single power-law flared surface with optional inner cavity $R_{\mathrm{cav}}$:
    /// $$z(R) = z_0 \left(\frac{\tilde{R}}{R_0}\right)^p, \qquad \tilde{R} = \max(R - R_{\mathrm{cav}}, 0).$$
    PowerLaw {
        /// Reference height $z_0$ in $\mathrm{au}$ at $\tilde{R} = R_0$.
        z0_au: f64,
        /// Reference radius $R_0 > 0$ in $\mathrm{au}$.
        r0_au: f64,
        /// Flaring exponent $p \ge 0$.
        p: f64,
        /// Optional inner cavity radius $R_{\mathrm{cav}} \ge 0$ in $\mathrm{au}$.
        r_cavity_au: Option<f64>,
    },
    /// Exponentially tapered power-law surface with optional inner cavity:
    /// $$z(R) = z_0 \left(\frac{\tilde{R}}{R_0}\right)^p \exp\left[-\left(\frac{\tilde{R}}{R_t}\right)^q\right], \qquad \tilde{R} = \max(R - R_{\mathrm{cav}}, 0).$$
    TaperedPowerLaw {
        /// Reference height $z_0$ in $\mathrm{au}$ at $\tilde{R} = R_0$ (before tapering).
        z0_au: f64,
        /// Reference radius $R_0 > 0$ in $\mathrm{au}$.
        r0_au: f64,
        /// Flaring exponent $p \ge 0$.
        p: f64,
        /// Exponential taper radius $R_t > 0$ in $\mathrm{au}$.
        r_taper_au: f64,
        /// Exponential taper steepness $q > 0$.
        q: f64,
        /// Optional inner cavity radius $R_{\mathrm{cav}} \ge 0$ in $\mathrm{au}$.
        r_cavity_au: Option<f64>,
    },
    /// Non-parametric tabulated or spline surface $z(R)$.
    Tabulated(TabulatedSurface),
}

impl EmittingSurface {
    /// Constructs a flat midplane surface ($z = 0$).
    #[must_use]
    pub const fn flat() -> Self {
        Self::Flat
    }

    /// Constructs a conical surface $z(R) = R\tan\psi$ from `tan_psi` $= z/R$.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidSurface`] if `tan_psi` is non-finite.
    pub fn conical(tan_psi: f64) -> Result<Self, KinemaError> {
        if !tan_psi.is_finite() {
            return Err(KinemaError::InvalidSurface(
                "conical surface tan_psi must be finite",
            ));
        }
        Ok(Self::Conical { tan_psi })
    }

    /// Constructs a conical surface $z(R) = R\tan\psi$ from opening angle
    /// $\psi \in (-\pi/2, \pi/2)$.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidSurface`] if `psi` is non-finite or
    /// $\lvert \psi \rvert \ge \pi/2$.
    pub fn conical_from_angle(psi: Angle) -> Result<Self, KinemaError> {
        let psi_rad = psi.as_rad();
        if !psi_rad.is_finite() || psi_rad.abs() >= FRAC_PI_2 {
            return Err(KinemaError::InvalidSurface(
                "conical opening angle must be finite and strictly within (-90, 90) deg",
            ));
        }
        Ok(Self::Conical {
            tan_psi: psi_rad.tan(),
        })
    }

    /// Constructs a validated single power-law surface $z(R) = z_0 (\tilde{R}/R_0)^p$.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidSurface`] if `r0_au <= 0`, `p < 0`,
    /// `r_cavity_au < 0`, or any parameter is non-finite.
    pub fn power_law(
        z0_au: f64,
        r0_au: f64,
        p: f64,
        r_cavity_au: Option<f64>,
    ) -> Result<Self, KinemaError> {
        if !z0_au.is_finite() || !r0_au.is_finite() || r0_au <= 0.0 || !p.is_finite() || p < 0.0 {
            return Err(KinemaError::InvalidSurface(
                "power-law surface requires finite z0, r0 > 0, and p >= 0",
            ));
        }
        if let Some(rc) = r_cavity_au
            && (!rc.is_finite() || rc < 0.0)
        {
            return Err(KinemaError::InvalidSurface(
                "cavity radius must be nonnegative and finite",
            ));
        }
        Ok(Self::PowerLaw {
            z0_au,
            r0_au,
            p,
            r_cavity_au,
        })
    }

    /// Constructs a validated exponentially tapered power-law surface
    /// $z(R) = z_0 (\tilde{R}/R_0)^p \exp[-(\tilde{R}/R_t)^q]$.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidSurface`] if `r0_au <= 0`, `r_taper_au <= 0`,
    /// `p < 0`, `q <= 0`, `r_cavity_au < 0`, or any parameter is non-finite.
    pub fn tapered_power_law(
        z0_au: f64,
        r0_au: f64,
        p: f64,
        r_taper_au: f64,
        q: f64,
        r_cavity_au: Option<f64>,
    ) -> Result<Self, KinemaError> {
        if !z0_au.is_finite()
            || !r0_au.is_finite()
            || r0_au <= 0.0
            || !p.is_finite()
            || p < 0.0
            || !r_taper_au.is_finite()
            || r_taper_au <= 0.0
            || !q.is_finite()
            || q <= 0.0
        {
            return Err(KinemaError::InvalidSurface(
                "tapered power-law surface requires finite z0, r0 > 0, p >= 0, r_taper > 0, and q > 0",
            ));
        }
        if let Some(rc) = r_cavity_au
            && (!rc.is_finite() || rc < 0.0)
        {
            return Err(KinemaError::InvalidSurface(
                "cavity radius must be nonnegative and finite",
            ));
        }
        Ok(Self::TaperedPowerLaw {
            z0_au,
            r0_au,
            p,
            r_taper_au,
            q,
            r_cavity_au,
        })
    }

    /// For a [`Self::TaperedPowerLaw`] with $p > 0$ and $q > 0$, returns the
    /// exact turnover radius $R_{\mathrm{peak}} = R_{\mathrm{cav}} + R_t (p/q)^{1/q}$
    /// in $\mathrm{au}$ where $\mathrm{d}z/\mathrm{d}R = 0$.
    #[must_use]
    pub fn peak_radius_au(&self) -> Option<f64> {
        match *self {
            Self::TaperedPowerLaw {
                p,
                r_taper_au,
                q,
                r_cavity_au,
                ..
            } if p > 0.0 && q > 0.0 => {
                Some(r_cavity_au.unwrap_or(0.0) + r_taper_au * (p / q).powf(1.0 / q))
            }
            _ => None,
        }
    }
}

impl Surface for EmittingSurface {
    fn height_and_slope(&self, r_au: f64) -> (f64, f64) {
        match self {
            Self::Flat => (0.0, 0.0),
            Self::Conical { tan_psi } => {
                if r_au <= 0.0 {
                    (0.0, *tan_psi)
                } else {
                    (r_au * tan_psi, *tan_psi)
                }
            }
            Self::PowerLaw {
                z0_au,
                r0_au,
                p,
                r_cavity_au,
            } => eval_power_law(r_au, *z0_au, *r0_au, *p, r_cavity_au.unwrap_or(0.0)),
            Self::TaperedPowerLaw {
                z0_au,
                r0_au,
                p,
                r_taper_au,
                q,
                r_cavity_au,
            } => eval_tapered_power_law(
                r_au,
                *z0_au,
                *r0_au,
                *p,
                *r_taper_au,
                *q,
                r_cavity_au.unwrap_or(0.0),
            ),
            Self::Tabulated(tab) => tab.height_and_slope(r_au),
        }
    }
}

/// Paired upper ($+z$) and lower ($-z$) emitting surfaces of a disk.
///
/// Both `upper` and an optional independent `lower` store positive height
/// profiles $z(R) \ge 0$ in $\mathrm{au}$; requesting [`SurfaceSide::Lower`]
/// applies the negative midplane reflection automatically. When `lower` is
/// `None`, the lower surface mirrors `upper` symmetrically ($-z_{\mathrm{upper}}(R)$).
#[derive(Clone, Debug, PartialEq)]
pub struct SurfacePair<S = EmittingSurface> {
    upper: S,
    lower: Option<S>,
}

impl<S: Surface> SurfacePair<S> {
    /// Constructs a vertically symmetric disk whose lower emitting surface is
    /// $-z_{\mathrm{upper}}(R)$.
    #[must_use]
    pub const fn symmetric(upper: S) -> Self {
        Self { upper, lower: None }
    }

    /// Constructs a two-surface disk with independent upper ($+z_{\mathrm{upper}}(R)$)
    /// and lower ($-z_{\mathrm{lower}}(R)$) emitting profiles.
    #[must_use]
    pub const fn asymmetric(upper: S, lower: S) -> Self {
        Self {
            upper,
            lower: Some(lower),
        }
    }

    /// Returns a reference to the upper surface profile.
    #[must_use]
    pub const fn upper(&self) -> &S {
        &self.upper
    }

    /// Returns a reference to the independent lower surface profile, if set.
    #[must_use]
    pub const fn lower(&self) -> Option<&S> {
        self.lower.as_ref()
    }

    /// Returns `true` when the lower surface mirrors the upper surface.
    #[must_use]
    pub const fn is_symmetric(&self) -> bool {
        self.lower.is_none()
    }

    /// Evaluates the signed height $\pm z(R)$ in $\mathrm{au}$ on `side`.
    #[must_use]
    pub fn height_au(&self, r_au: f64, side: SurfaceSide) -> f64 {
        match side {
            SurfaceSide::Upper => self.upper.height_au(r_au),
            SurfaceSide::Lower => -self.lower.as_ref().unwrap_or(&self.upper).height_au(r_au),
        }
    }

    /// Evaluates the signed radial slope $\pm \mathrm{d}z/\mathrm{d}R$ on `side`.
    #[must_use]
    pub fn slope(&self, r_au: f64, side: SurfaceSide) -> f64 {
        match side {
            SurfaceSide::Upper => self.upper.slope(r_au),
            SurfaceSide::Lower => -self.lower.as_ref().unwrap_or(&self.upper).slope(r_au),
        }
    }

    /// Evaluates both signed height ($\mathrm{au}$) and signed radial slope on `side`.
    #[must_use]
    pub fn height_and_slope(&self, r_au: f64, side: SurfaceSide) -> (f64, f64) {
        match side {
            SurfaceSide::Upper => self.upper.height_and_slope(r_au),
            SurfaceSide::Lower => {
                let (z, dz) = self
                    .lower
                    .as_ref()
                    .unwrap_or(&self.upper)
                    .height_and_slope(r_au);
                (-z, -dz)
            }
        }
    }
}

fn eval_power_law(radius_au: f64, z0_au: f64, r0_au: f64, p: f64, r_cav_au: f64) -> (f64, f64) {
    let r_eff = radius_au - r_cav_au;
    if r_eff < 0.0 {
        return (0.0, 0.0);
    }
    if r_eff == 0.0 {
        return power_law_origin_limit(z0_au, r0_au, p);
    }
    if p == 0.0 {
        return (z0_au, 0.0);
    }
    let ratio = r_eff / r0_au;
    let height = z0_au * ratio.powf(p);
    let slope = (z0_au * p / r0_au) * ratio.powf(p - 1.0);
    (height, slope)
}

fn eval_tapered_power_law(
    radius_au: f64,
    z0_au: f64,
    r0_au: f64,
    p: f64,
    r_taper_au: f64,
    q: f64,
    r_cav_au: f64,
) -> (f64, f64) {
    let r_eff = radius_au - r_cav_au;
    if r_eff < 0.0 {
        return (0.0, 0.0);
    }
    if r_eff == 0.0 {
        if p == 0.0 {
            let slope = if q > 1.0 {
                0.0
            } else if (q - 1.0).abs() <= f64::EPSILON {
                -z0_au / r_taper_au
            } else if z0_au == 0.0 {
                0.0
            } else {
                -z0_au.signum() * f64::INFINITY
            };
            return (z0_au, slope);
        }
        return power_law_origin_limit(z0_au, r0_au, p);
    }

    let taper_arg = (r_eff / r_taper_au).powf(q);
    if !taper_arg.is_finite() || taper_arg > TAPER_EXP_UNDERFLOW {
        return (0.0, 0.0);
    }
    let exp_term = (-taper_arg).exp();
    let ratio = r_eff / r0_au;
    if p == 0.0 {
        let height = z0_au * exp_term;
        let slope = -height * q * taper_arg / r_eff;
        return (height, slope);
    }
    let ratio_pow_pm1 = ratio.powf(p - 1.0);
    let height = z0_au * (ratio * ratio_pow_pm1) * exp_term;
    let slope = (z0_au / r0_au) * ratio_pow_pm1 * exp_term * (p - q * taper_arg);
    (height, slope)
}

fn power_law_origin_limit(z0_au: f64, r0_au: f64, p: f64) -> (f64, f64) {
    if p == 0.0 {
        (z0_au, 0.0)
    } else if p > 1.0 {
        (0.0, 0.0)
    } else if (p - 1.0).abs() <= f64::EPSILON {
        (0.0, z0_au / r0_au)
    } else if z0_au == 0.0 {
        (0.0, 0.0)
    } else {
        (0.0, z0_au.signum() * f64::INFINITY)
    }
}

pub(crate) fn tabulated_coeffs(xs: &[f64], ys: &[f64], kind: TabulatedKind) -> Vec<f64> {
    match kind {
        TabulatedKind::Linear => Vec::new(),
        TabulatedKind::CubicSpline => natural_cubic_second_derivatives(xs, ys),
        TabulatedKind::Pchip => pchip_nodal_slopes(xs, ys),
    }
}

pub(crate) fn eval_tabulated_cell(
    xs: &[f64],
    ys: &[f64],
    coeffs: &[f64],
    kind: TabulatedKind,
    cell: usize,
    x: f64,
) -> (f64, f64) {
    let x0 = xs[cell];
    let x1 = xs[cell + 1];
    let y0 = ys[cell];
    let y1 = ys[cell + 1];
    let step = x1 - x0;

    match kind {
        TabulatedKind::Linear => {
            let slope = (y1 - y0) / step;
            (y0 + slope * (x - x0), slope)
        }
        TabulatedKind::CubicSpline => {
            let weight_lo = (x1 - x) / step;
            let weight_hi = (x - x0) / step;
            let y2_lo = coeffs[cell];
            let y2_hi = coeffs[cell + 1];
            let value = weight_lo * y0
                + weight_hi * y1
                + ((weight_lo * weight_lo * weight_lo - weight_lo) * y2_lo
                    + (weight_hi * weight_hi * weight_hi - weight_hi) * y2_hi)
                    * (step * step / 6.0);
            let slope = (y1 - y0) / step
                - ((3.0 * weight_lo * weight_lo - 1.0) * y2_lo
                    - (3.0 * weight_hi * weight_hi - 1.0) * y2_hi)
                    * (step / 6.0);
            (value, slope)
        }
        TabulatedKind::Pchip => {
            let frac = (x - x0) / step;
            let one_minus_frac = 1.0 - frac;
            let d0 = coeffs[cell];
            let d1 = coeffs[cell + 1];
            let h00 = (1.0 + 2.0 * frac) * one_minus_frac * one_minus_frac;
            let h10 = frac * one_minus_frac * one_minus_frac;
            let h01 = frac * frac * (3.0 - 2.0 * frac);
            let h11 = frac * frac * (frac - 1.0);
            let value = h00 * y0 + h10 * step * d0 + h01 * y1 + h11 * step * d1;
            let slope = (6.0 * frac * one_minus_frac / step) * (y1 - y0)
                + (3.0 * frac * frac - 4.0 * frac + 1.0) * d0
                + frac * (3.0 * frac - 2.0) * d1;
            (value, slope)
        }
    }
}

fn natural_cubic_second_derivatives(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let count = xs.len();
    let mut y2 = vec![0.0; count];
    let mut rhs = vec![0.0; count - 1];

    for i in 1..count - 1 {
        let sig = (xs[i] - xs[i - 1]) / (xs[i + 1] - xs[i - 1]);
        let pivot = sig * y2[i - 1] + 2.0;
        y2[i] = (sig - 1.0) / pivot;
        let slope_diff =
            (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) - (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1]);
        rhs[i] = (6.0 * slope_diff / (xs[i + 1] - xs[i - 1]) - sig * rhs[i - 1]) / pivot;
    }

    for i in (0..count - 1).rev() {
        y2[i] = y2[i] * y2[i + 1] + rhs[i];
    }
    y2
}

fn pchip_nodal_slopes(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let count = xs.len();
    let mut steps = Vec::with_capacity(count - 1);
    let mut delta = Vec::with_capacity(count - 1);
    for i in 0..count - 1 {
        let step = xs[i + 1] - xs[i];
        steps.push(step);
        delta.push((ys[i + 1] - ys[i]) / step);
    }

    if count == 2 {
        return vec![delta[0], delta[0]];
    }

    let mut slopes = vec![0.0; count];
    for k in 1..count - 1 {
        if delta[k - 1] * delta[k] > 0.0 {
            let w1 = 2.0 * steps[k] + steps[k - 1];
            let w2 = steps[k] + 2.0 * steps[k - 1];
            slopes[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
        }
    }
    slopes[0] = pchip_endpoint_slope(steps[0], steps[1], delta[0], delta[1]);
    slopes[count - 1] = pchip_endpoint_slope(
        steps[count - 2],
        steps[count - 3],
        delta[count - 2],
        delta[count - 3],
    );
    slopes
}

fn pchip_endpoint_slope(h0: f64, h1: f64, del0: f64, del1: f64) -> f64 {
    let d = ((2.0 * h0 + h1) * del0 - h0 * del1) / (h0 + h1);
    if d.signum() != del0.signum() {
        0.0
    } else if del0.signum() != del1.signum() && d.abs() > 3.0 * del0.abs() {
        3.0 * del0
    } else {
        d
    }
}

#[cfg(test)]
mod tests {
    use spectre::beam::Angle;

    use super::Surface;
    use super::{EmittingSurface, SurfaceExtrapolation, TabulatedKind};
    use super::{SurfacePair, TabulatedSurface};
    use crate::error::KinemaError;
    use crate::geometry::coords::SurfaceSide;

    const EPS: f64 = 1e-12;

    fn assert_matches_finite_diff(surface: &impl Surface, radii: &[f64], tol: f64) {
        for &r in radii {
            let h = 1e-6 * r.max(1.0);
            let num = (surface.height_au(r + h) - surface.height_au(r - h)) / (2.0 * h);
            let (z, dz) = surface.height_and_slope(r);
            assert!((z - surface.height_au(r)).abs() < EPS);
            assert!((dz - surface.slope(r)).abs() < EPS);
            assert!(
                (dz - num).abs() <= tol * num.abs().max(1.0),
                "slope mismatch at r={r}: analytic={dz}, numeric={num}"
            );
        }
    }

    #[test]
    fn flat_and_conical_surfaces_and_derivatives() {
        let flat = EmittingSurface::flat();
        assert_eq!(flat.height_and_slope(0.0), (0.0, 0.0));
        assert_eq!(flat.height_and_slope(120.0), (0.0, 0.0));

        let cone = EmittingSurface::conical_from_angle(Angle::from_deg(15.0)).unwrap();
        let expected_tan = Angle::from_deg(15.0).as_rad().tan();
        assert!((cone.height_au(100.0) - 100.0 * expected_tan).abs() < EPS);
        assert!((cone.slope(100.0) - expected_tan).abs() < EPS);
        assert_matches_finite_diff(&cone, &[1.0, 25.0, 150.0], 1e-8);
    }

    #[test]
    fn power_law_derivatives_and_origin_limits() {
        let flared = EmittingSurface::power_law(25.0, 100.0, 1.25, None).unwrap();
        assert!((flared.height_au(100.0) - 25.0).abs() < EPS);
        assert_eq!(flared.height_and_slope(0.0), (0.0, 0.0));
        assert_matches_finite_diff(&flared, &[0.5, 10.0, 100.0, 350.0], 1e-7);

        let linear = EmittingSurface::power_law(20.0, 100.0, 1.0, None).unwrap();
        assert!((linear.slope(0.0) - 0.2).abs() < EPS);

        let sublinear = EmittingSurface::power_law(20.0, 100.0, 0.5, None).unwrap();
        assert_eq!(sublinear.height_au(0.0), 0.0);
        assert!(sublinear.slope(0.0).is_infinite() && sublinear.slope(0.0).is_sign_positive());
        assert_matches_finite_diff(&sublinear, &[1.0, 50.0, 200.0], 1e-7);

        let constant = EmittingSurface::power_law(12.0, 100.0, 0.0, None).unwrap();
        assert_eq!(constant.height_and_slope(0.0), (12.0, 0.0));
        assert_eq!(constant.height_and_slope(50.0), (12.0, 0.0));

        let with_cav = EmittingSurface::power_law(30.0, 100.0, 1.4, Some(20.0)).unwrap();
        assert_eq!(with_cav.height_and_slope(0.0), (0.0, 0.0));
        assert_eq!(with_cav.height_and_slope(15.0), (0.0, 0.0));
        assert_eq!(with_cav.height_and_slope(20.0), (0.0, 0.0));
        assert!((with_cav.height_au(120.0) - 30.0).abs() < EPS);
        assert_matches_finite_diff(&with_cav, &[25.0, 80.0, 200.0], 1e-7);
    }

    #[test]
    fn tapered_power_law_monotone_non_monotone_and_limits() {
        // Non-monotone flared + tapered surface: rises to R_peak, then falls to 0.
        let tapered =
            EmittingSurface::tapered_power_law(30.0, 100.0, 1.3, 250.0, 2.5, Some(10.0)).unwrap();
        let r_peak = tapered.peak_radius_au().unwrap();
        let expected_peak = 10.0 + 250.0 * (1.3_f64 / 2.5).powf(1.0 / 2.5);
        assert!((r_peak - expected_peak).abs() < EPS);

        let (z_peak, dz_peak) = tapered.height_and_slope(r_peak);
        assert!(z_peak > 0.0);
        assert!(dz_peak.abs() < 1e-12);
        assert!(tapered.slope(r_peak - 20.0) > 0.0);
        assert!(tapered.slope(r_peak + 20.0) < 0.0);
        assert!(tapered.height_au(r_peak - 20.0) < z_peak);
        assert!(tapered.height_au(r_peak + 20.0) < z_peak);
        assert_matches_finite_diff(&tapered, &[15.0, 80.0, r_peak, 300.0, 500.0], 1e-7);

        // Far-field underflow guard (R >> R_t): must return exact 0.0, never NaN.
        assert_eq!(tapered.height_and_slope(1.0e9), (0.0, 0.0));
        assert_eq!(tapered.height_and_slope(5.0), (0.0, 0.0));

        // Monotone decreasing taper (p = 0, q > 0): no interior peak.
        let mono = EmittingSurface::tapered_power_law(20.0, 100.0, 0.0, 150.0, 1.0, None).unwrap();
        assert_eq!(mono.peak_radius_au(), None);
        assert!((mono.height_au(0.0) - 20.0).abs() < EPS);
        assert!((mono.slope(0.0) + 20.0 / 150.0).abs() < EPS);
        let mut prev = mono.height_au(0.0);
        for r in [10.0, 50.0, 150.0, 400.0, 1000.0] {
            let (z, dz) = mono.height_and_slope(r);
            assert!(z < prev);
            assert!(dz < 0.0);
            prev = z;
        }
        assert_matches_finite_diff(&mono, &[10.0, 80.0, 250.0], 1e-7);
    }

    #[test]
    fn tabulated_linear_cubic_and_pchip_surfaces() {
        let r_grid: Vec<f64> = (0..=10).map(|k| f64::from(k) * 30.0).collect();
        let ref_surf =
            EmittingSurface::tapered_power_law(30.0, 100.0, 1.2, 220.0, 2.0, None).unwrap();
        let z_grid: Vec<f64> = r_grid.iter().map(|&r| ref_surf.height_au(r)).collect();

        for kind in [
            TabulatedKind::Linear,
            TabulatedKind::CubicSpline,
            TabulatedKind::Pchip,
        ] {
            let tab = TabulatedSurface::new(
                r_grid.clone(),
                z_grid.clone(),
                kind,
                SurfaceExtrapolation::Clamp,
            )
            .unwrap();
            // Reproduces every tabulated knot exactly.
            for (&r, &z) in r_grid.iter().zip(&z_grid) {
                assert!((tab.height_au(r) - z).abs() < EPS);
            }
            // Exact analytical derivatives inside intervals.
            assert_matches_finite_diff(&tab, &[15.0, 75.0, 165.0, 255.0], 1e-7);
            // Clamping outside [r_min, r_max].
            assert_eq!(tab.height_and_slope(350.0), (z_grid[10], 0.0));
        }

        // Sharp step: PCHIP preserves monotonicity without overshoot, whereas a natural
        // cubic spline overshoots the plateau.
        let step_r = vec![0.0, 20.0, 40.0, 60.0, 80.0, 100.0];
        let step_z = vec![0.0, 0.0, 0.0, 25.0, 25.0, 25.0];
        let pchip = TabulatedSurface::new(
            step_r.clone(),
            step_z.clone(),
            TabulatedKind::Pchip,
            SurfaceExtrapolation::Zero,
        )
        .unwrap();
        let cubic = TabulatedSurface::new(
            step_r,
            step_z,
            TabulatedKind::CubicSpline,
            SurfaceExtrapolation::Linear,
        )
        .unwrap();

        for k in 0..=100 {
            let r = f64::from(k);
            let z = pchip.height_au(r);
            assert!(
                (0.0..=25.0 + EPS).contains(&z),
                "PCHIP overshot at r={r}: {z}"
            );
            assert!(pchip.slope(r) >= -EPS);
        }
        assert!(cubic.height_au(70.0) > 25.0);
        // Extrapolation modes: Zero vs Linear.
        assert_eq!(pchip.height_and_slope(150.0), (0.0, 0.0));
        let (z_end, s_end) = cubic.height_and_slope(100.0);
        let (z_ext, s_ext) = cubic.height_and_slope(120.0);
        assert!((z_ext - (z_end + s_end * 20.0)).abs() < EPS);
        assert!((s_ext - s_end).abs() < EPS);
    }

    #[test]
    fn surface_pair_handles_symmetric_and_asymmetric_layers() {
        let up = EmittingSurface::power_law(30.0, 100.0, 1.25, None).unwrap();
        let low = EmittingSurface::power_law(18.0, 100.0, 1.1, None).unwrap();

        let sym = SurfacePair::symmetric(up.clone());
        assert!(sym.is_symmetric());
        assert!((sym.height_au(100.0, SurfaceSide::Upper) - 30.0).abs() < EPS);
        assert!((sym.height_au(100.0, SurfaceSide::Lower) + 30.0).abs() < EPS);
        assert!(
            (sym.slope(100.0, SurfaceSide::Upper) + sym.slope(100.0, SurfaceSide::Lower)).abs()
                < EPS
        );

        let asym = SurfacePair::asymmetric(up, low);
        assert!(!asym.is_symmetric());
        assert!((asym.height_au(100.0, SurfaceSide::Upper) - 30.0).abs() < EPS);
        assert!((asym.height_au(100.0, SurfaceSide::Lower) + 18.0).abs() < EPS);
        assert!((asym.slope(100.0, SurfaceSide::Lower) + 18.0 * 1.1 / 100.0).abs() < EPS);
    }

    #[test]
    fn validation_rejects_invalid_surface_parameters() {
        assert!(matches!(
            EmittingSurface::conical(f64::NAN),
            Err(KinemaError::InvalidSurface(_))
        ));
        assert!(matches!(
            EmittingSurface::conical_from_angle(Angle::from_deg(90.0)),
            Err(KinemaError::InvalidSurface(_))
        ));
        assert!(matches!(
            EmittingSurface::power_law(10.0, 0.0, 1.0, None),
            Err(KinemaError::InvalidSurface(_))
        ));
        assert!(matches!(
            EmittingSurface::tapered_power_law(10.0, 100.0, 1.0, -50.0, 2.0, None),
            Err(KinemaError::InvalidSurface(_))
        ));
        assert!(matches!(
            TabulatedSurface::new(
                vec![10.0],
                vec![1.0],
                TabulatedKind::Linear,
                SurfaceExtrapolation::Clamp
            ),
            Err(KinemaError::InvalidSurface(_))
        ));
        assert!(matches!(
            TabulatedSurface::new(
                vec![10.0, 10.0],
                vec![1.0, 2.0],
                TabulatedKind::Pchip,
                SurfaceExtrapolation::Clamp
            ),
            Err(KinemaError::InvalidSurface(_))
        ));
    }
}
