//! Baseline protoplanetary disk velocity fields and line-of-sight projection.
//!
//! All velocities are in $\mathrm{m\thinspace s^{-1}}$, cylindrical coordinates
//! $(R, z)$ are in $\mathrm{au}$, stellar masses are in $M_\odot$, and
//! physical constants come from IAU 2015 nominal values in `codata`.
//!
//! In `kinema`'s canonical right-handed disk frame $(R, \phi, z)$ with signed
//! inclination $i \in [-\pi/2, \pi/2]$ and position angle $\mathrm{PA}$ pointing
//! East of North to the redshifted semi-major axis ($\phi = 0$), a cylindrical
//! velocity vector $(v_R, v_\phi, v_z)$ projects onto the line of sight
//! (positive away from the observer) as
//!
//! $$v_{\mathrm{los}}(R, \phi, z) = v_{\mathrm{sys}} + v_\phi \cos\phi \sin i + v_R \sin\phi \sin i - v_z \cos i.$$

use std::ops::{Add, Neg, Sub};

use codata::astro::iau2015::{AU_SI, GM_SUN_SI};
use spectre::beam::Angle;

use crate::error::KinemaError;
use crate::geometry::coords::CylindricalCoord;
use crate::geometry::coords::RotationSense;
use crate::geometry::projection::RayIntersection;

/// Solar gravitational parameter divided by one astronomical unit,
/// $(GM)_\odot / \mathrm{au}$ in $\mathrm{m^2\thinspace s^{-2}}$.
const GM_SUN_OVER_AU_MS2: f64 = GM_SUN_SI / AU_SI;

/// Disk-frame cylindrical velocity vector $(v_R, v_\phi, v_z)$ in
/// $\mathrm{m\thinspace s^{-1}}$.
///
/// Sign conventions in `kinema`'s canonical right-handed frame:
/// - $v_R > 0$: outward radial motion (infall has $v_R < 0$).
/// - $v_\phi > 0$: increasing disk azimuth $\phi$ (counterclockwise on sky,
///   matching $i > 0$ so $v_\phi \sin i > 0$ at $\phi = 0$).
/// - $v_z > 0$: upward motion along $+z$ (toward the observer when
///   $\lvert i \rvert < \pi/2$).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Velocity3D {
    /// Cylindrical radial velocity $v_R$ in $\mathrm{m\thinspace s^{-1}}$.
    pub v_r_ms: f64,
    /// Azimuthal velocity $v_\phi$ in $\mathrm{m\thinspace s^{-1}}$.
    pub v_phi_ms: f64,
    /// Vertical velocity $v_z$ in $\mathrm{m\thinspace s^{-1}}$.
    pub v_z_ms: f64,
}

impl Velocity3D {
    /// Zero velocity vector $(0, 0, 0)\thinspace\mathrm{m\thinspace s^{-1}}$.
    pub const ZERO: Self = Self {
        v_r_ms: 0.0,
        v_phi_ms: 0.0,
        v_z_ms: 0.0,
    };

    /// Constructs a cylindrical velocity vector $(v_R, v_\phi, v_z)$ in
    /// $\mathrm{m\thinspace s^{-1}}$.
    #[must_use]
    pub const fn new(radial_ms: f64, azimuthal_ms: f64, vertical_ms: f64) -> Self {
        Self {
            v_r_ms: radial_ms,
            v_phi_ms: azimuthal_ms,
            v_z_ms: vertical_ms,
        }
    }

    /// Constructs a purely azimuthal velocity vector $(0, v_\phi, 0)$ in
    /// $\mathrm{m\thinspace s^{-1}}$.
    #[must_use]
    pub const fn azimuthal(v_phi_ms: f64) -> Self {
        Self {
            v_r_ms: 0.0,
            v_phi_ms,
            v_z_ms: 0.0,
        }
    }

    /// Converts spherical velocity components $(v_r, v_\theta, v_\phi)$ in
    /// $\mathrm{m\thinspace s^{-1}}$ (polar angle $\theta \in [0, \pi]$
    /// measured from $+z$ toward the midplane) at cylindrical position
    /// $(R, z)$ in $\mathrm{au}$ into cylindrical $(v_R, v_\phi, v_z)$:
    ///
    /// $$v_R = v_r \sin\theta + v_\theta \cos\theta, \qquad v_z = v_r \cos\theta - v_\theta \sin\theta.$$
    #[must_use]
    pub fn from_spherical(
        r_au: f64,
        z_au: f64,
        v_r_sph_ms: f64,
        v_theta_ms: f64,
        v_phi_ms: f64,
    ) -> Self {
        let r_sph = r_au.hypot(z_au);
        if r_sph == 0.0 {
            return Self::ZERO;
        }
        let sin_theta = r_au / r_sph;
        let cos_theta = z_au / r_sph;
        Self {
            v_r_ms: v_r_sph_ms * sin_theta + v_theta_ms * cos_theta,
            v_phi_ms,
            v_z_ms: v_r_sph_ms * cos_theta - v_theta_ms * sin_theta,
        }
    }

    /// Euclidean speed $\sqrt{v_R^2 + v_\phi^2 + v_z^2}$ in
    /// $\mathrm{m\thinspace s^{-1}}$.
    #[must_use]
    pub fn speed_ms(self) -> f64 {
        self.v_r_ms.hypot(self.v_phi_ms).hypot(self.v_z_ms)
    }

    /// Projects this cylindrical velocity onto the observer line of sight
    /// (positive away from the observer) at azimuth `phi`, signed inclination
    /// `inc`, and systemic velocity `v_sys_ms` ($\mathrm{m\thinspace s^{-1}}$):
    ///
    /// $$v_{\mathrm{los}} = v_{\mathrm{sys}} + v_\phi \cos\phi \sin i + v_R \sin\phi \sin i - v_z \cos i.$$
    #[must_use]
    pub fn project_los(self, phi: Angle, inc: Angle, v_sys_ms: f64) -> f64 {
        let (sin_phi, cos_phi) = phi.as_rad().sin_cos();
        let (sin_i, cos_i) = inc.as_rad().sin_cos();
        v_sys_ms + (self.v_phi_ms * cos_phi + self.v_r_ms * sin_phi) * sin_i - self.v_z_ms * cos_i
    }

    /// Projects this cylindrical velocity onto the observer line of sight at
    /// a [`RayIntersection`], using its local azimuth $\phi$ and local
    /// inclination $i(R)$ (handling both axisymmetric and warped disks).
    #[must_use]
    pub fn project_los_at(self, hit: RayIntersection, v_sys_ms: f64) -> f64 {
        self.project_los(hit.coord.phi, hit.inc, v_sys_ms)
    }
}

impl Add for Velocity3D {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            v_r_ms: self.v_r_ms + rhs.v_r_ms,
            v_phi_ms: self.v_phi_ms + rhs.v_phi_ms,
            v_z_ms: self.v_z_ms + rhs.v_z_ms,
        }
    }
}

impl Sub for Velocity3D {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            v_r_ms: self.v_r_ms - rhs.v_r_ms,
            v_phi_ms: self.v_phi_ms - rhs.v_phi_ms,
            v_z_ms: self.v_z_ms - rhs.v_z_ms,
        }
    }
}

impl Neg for Velocity3D {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self {
            v_r_ms: -self.v_r_ms,
            v_phi_ms: -self.v_phi_ms,
            v_z_ms: -self.v_z_ms,
        }
    }
}

/// Three-dimensional disk-frame velocity field $(v_R, v_\phi, v_z)$ evaluated
/// at cylindrical coordinates $(R, \phi, z)$.
///
/// Implement this trait to couple analytical baseline fields, hydrodynamic
/// simulation snapshots, or composable kinematic perturbations into `kinema`'s
/// masking, profile extraction, and forward-modeling routines.
pub trait VelocityField {
    /// Evaluates the disk-frame cylindrical velocity in
    /// $\mathrm{m\thinspace s^{-1}}$ at `coord`.
    #[must_use]
    fn velocity_at(&self, coord: CylindricalCoord) -> Velocity3D;

    /// Evaluates the projected line-of-sight velocity $v_{\mathrm{los}}$ in
    /// $\mathrm{m\thinspace s^{-1}}$ at `hit` with systemic velocity
    /// `v_sys_ms` ($\mathrm{m\thinspace s^{-1}}$).
    #[must_use]
    fn los_velocity_at(&self, hit: RayIntersection, v_sys_ms: f64) -> f64 {
        self.velocity_at(hit.coord).project_los_at(hit, v_sys_ms)
    }
}

impl<V: VelocityField + ?Sized> VelocityField for &V {
    fn velocity_at(&self, coord: CylindricalCoord) -> Velocity3D {
        (**self).velocity_at(coord)
    }
}

/// Unsigned elevated Keplerian orbital speed in $\mathrm{m\thinspace s^{-1}}$:
///
/// $$v_K(R, z) = \sqrt{\frac{G M_\star R^2}{(R^2 + z^2)^{3/2}}},$$
///
/// with `m_star_msun` in $M_\odot$ and `(r_au, z_au)` in $\mathrm{au}$.
/// Returns `0.0` safely at $R \le 0$ or $M_\star \le 0$.
#[must_use]
pub fn keplerian_speed_ms(m_star_msun: f64, r_au: f64, z_au: f64) -> f64 {
    if !m_star_msun.is_finite()
        || !r_au.is_finite()
        || !z_au.is_finite()
        || m_star_msun <= 0.0
        || r_au <= 0.0
    {
        return 0.0;
    }
    let r_sph = r_au.hypot(z_au);
    let sin_theta = r_au / r_sph;
    ((GM_SUN_OVER_AU_MS2 * m_star_msun / r_sph) * sin_theta * sin_theta).sqrt()
}

/// Unsigned midplane Keplerian orbital speed $v_K(R, 0) = \sqrt{G M_\star / R}$
/// in $\mathrm{m\thinspace s^{-1}}$ for `m_star_msun` in $M_\odot$ and `r_au`
/// in $\mathrm{au}$. Returns `0.0` safely at $R \le 0$ or $M_\star \le 0$.
#[must_use]
pub fn midplane_keplerian_speed_ms(m_star_msun: f64, r_au: f64) -> f64 {
    if !m_star_msun.is_finite() || !r_au.is_finite() || m_star_msun <= 0.0 || r_au <= 0.0 {
        return 0.0;
    }
    (GM_SUN_OVER_AU_MS2 * m_star_msun / r_au).sqrt()
}

/// Solves the Ulrich (1976) / Cassen--Moosman (1981) ballistic infalling
/// streamline cubic for the initial polar-angle cosine $\mu_0 \in [0, 1]$:
///
/// $$\mu_0^3 + \left(\frac{r}{R_c} - 1\right)\mu_0 - \frac{r}{R_c}\lvert\mu\rvert = 0,$$
///
/// where `r_over_rc` $= r / R_c \ge 0$ is the dimensionless spherical radius
/// normalized by the centrifugal radius $R_c$, and `mu_abs` $= \lvert\cos\theta\rvert \in [0, 1]$.
#[must_use]
pub fn ulrich_mu0(r_over_rc: f64, mu_abs: f64) -> f64 {
    let r_dim = r_over_rc.max(0.0);
    let mu = mu_abs.clamp(0.0, 1.0);
    if mu >= 1.0 {
        return 1.0;
    }
    if mu == 0.0 {
        return if r_dim >= 1.0 {
            0.0
        } else {
            (1.0 - r_dim).sqrt()
        };
    }
    if r_dim == 0.0 {
        return 1.0;
    }

    let coeff_p = (r_dim - 1.0) / 3.0;
    let coeff_q = 0.5 * mu * r_dim;
    let disc = coeff_q * coeff_q + coeff_p * coeff_p * coeff_p;

    let mu0 = if disc >= 0.0 {
        // Exact Cardano identity with u = (q + sqrt(D))^(1/3) >= 0: since
        // (q + sqrt(D))^(1/3) * (q - sqrt(D))^(1/3) = -p, writing u - p / u
        // eliminates subtractive cancellation for both p >= 0 and p < 0.
        let u = (coeff_q + disc.sqrt()).cbrt();
        if u == 0.0 { 0.0 } else { u - coeff_p / u }
    } else {
        let scale = (-coeff_p).max(0.0).sqrt();
        let arg = (coeff_q / (scale * scale * scale)).clamp(-1.0, 1.0);
        2.0 * scale * (arg.acos() / 3.0).cos()
    };

    mu0.clamp(0.0, 1.0)
}

/// Whether a [`KeplerianField`] accounts for vertical elevation $z$ in the
/// stellar gravitational potential.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeplerianMode {
    /// Full elevated Keplerian rotation $v_K(R, z) = \sqrt{G M_\star R^2 / (R^2 + z^2)^{3/2}}$.
    #[default]
    Elevated,
    /// Cylindrical midplane Keplerian rotation $v_K(R, 0) = \sqrt{G M_\star / R}$.
    Midplane,
}

/// Pure Keplerian azimuthal velocity field $(0, \pm v_K, 0)$ around a central
/// star of mass $M_\star$ ($M_\odot$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeplerianField {
    m_star_msun: f64,
    sense: RotationSense,
    mode: KeplerianMode,
}

impl KeplerianField {
    /// Constructs a validated Keplerian velocity field.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidVelocity`] if `m_star_msun` is
    /// non-positive or non-finite.
    pub fn new(
        m_star_msun: f64,
        sense: RotationSense,
        mode: KeplerianMode,
    ) -> Result<Self, KinemaError> {
        validate_stellar_mass(m_star_msun)?;
        Ok(Self {
            m_star_msun,
            sense,
            mode,
        })
    }

    /// Constructs an elevated Keplerian field $v_K(R, z)$.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidVelocity`] if `m_star_msun` is
    /// non-positive or non-finite.
    pub fn elevated(m_star_msun: f64, sense: RotationSense) -> Result<Self, KinemaError> {
        Self::new(m_star_msun, sense, KeplerianMode::Elevated)
    }

    /// Constructs a midplane Keplerian field $v_K(R, 0)$.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidVelocity`] if `m_star_msun` is
    /// non-positive or non-finite.
    pub fn midplane(m_star_msun: f64, sense: RotationSense) -> Result<Self, KinemaError> {
        Self::new(m_star_msun, sense, KeplerianMode::Midplane)
    }

    /// Central stellar mass $M_\star$ in $M_\odot$.
    #[must_use]
    pub const fn m_star_msun(self) -> f64 {
        self.m_star_msun
    }

    /// Sky-plane rotation sense determining the sign of $v_\phi$.
    #[must_use]
    pub const fn sense(self) -> RotationSense {
        self.sense
    }

    /// Whether vertical elevation $z$ enters the gravitational potential.
    #[must_use]
    pub const fn mode(self) -> KeplerianMode {
        self.mode
    }
}

impl VelocityField for KeplerianField {
    fn velocity_at(&self, coord: CylindricalCoord) -> Velocity3D {
        let speed = match self.mode {
            KeplerianMode::Elevated => keplerian_speed_ms(self.m_star_msun, coord.r_au, coord.z_au),
            KeplerianMode::Midplane => midplane_keplerian_speed_ms(self.m_star_msun, coord.r_au),
        };
        Velocity3D::azimuthal(self.sense.sign() * speed)
    }
}

/// Radial gas-pressure acceleration term $\frac{R}{\rho}\frac{\partial P}{\partial R}$
/// in $\mathrm{m^2\thinspace s^{-2}}$ entering radial hydrostatic equilibrium:
///
/// $$v_\phi^2(R, z) = v_K^2(R, z) + \frac{R}{\rho}\frac{\partial P}{\partial R}.$$
///
/// Negative values correspond to outward-decreasing pressure (sub-Keplerian
/// rotation), while positive values correspond to locally rising pressure
/// (super-Keplerian rotation on the inner side of a pressure bump).
pub trait RadialPressureTerm {
    /// Evaluates $\frac{R}{\rho}\frac{\partial P}{\partial R}$ in
    /// $\mathrm{m^2\thinspace s^{-2}}$ at `coord`.
    #[must_use]
    fn pressure_term_ms2(&self, coord: CylindricalCoord) -> f64;
}

impl<P: RadialPressureTerm + ?Sized> RadialPressureTerm for &P {
    fn pressure_term_ms2(&self, coord: CylindricalCoord) -> f64 {
        (**self).pressure_term_ms2(coord)
    }
}

/// Vertically isothermal power-law disk in exact 3D hydrostatic equilibrium
/// (Nelson et al. 2013, Eq. 7) with surface density
/// $\Sigma(R) \propto (R / R_0)^{-p_\Sigma}$ and temperature
/// $T(R) \propto (R / R_0)^{-q_T}$ ($c_s^2(R) = c_{s,0}^2 (R / R_0)^{-q_T}$).
///
/// In the full 3D stellar potential $\Phi = -GM_\star / \sqrt{R^2 + z^2}$,
/// the radial pressure-gradient term is
///
/// $$\frac{R}{\rho}\frac{\partial P}{\partial R} = -c_s^2(R)\left(p_\Sigma + \frac{3 + q_T}{2}\right) + \frac{G M_\star}{R}\left[(1 - q_T) + \frac{q_T R}{\sqrt{R^2 + z^2}} - \frac{R^3}{(R^2 + z^2)^{3/2}}\right],$$
///
/// which satisfies the barotropic Taylor--Proudman theorem when $q_T = 0$ and
/// combines with $v_K^2(R, z)$ to yield
/// $v_\phi^2(R, z) = \frac{GM_\star}{R}\bigl[(1 - q_T) + q_T R / \sqrt{R^2 + z^2}\bigr] - c_s^2(R)\bigl(p_\Sigma + \frac{3 + q_T}{2}\bigr)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HydrostaticPowerLaw {
    m_star_msun: f64,
    cs0_ms: f64,
    r0_au: f64,
    q_temp: f64,
    p_sigma: f64,
}

impl HydrostaticPowerLaw {
    /// Constructs a validated vertically isothermal power-law pressure model.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidVelocity`] if `m_star_msun <= 0`,
    /// `cs0_ms < 0`, `r0_au <= 0`, or any parameter is non-finite.
    pub fn new(
        m_star_msun: f64,
        cs0_ms: f64,
        r0_au: f64,
        q_temp: f64,
        p_sigma: f64,
    ) -> Result<Self, KinemaError> {
        validate_stellar_mass(m_star_msun)?;
        if !cs0_ms.is_finite()
            || cs0_ms < 0.0
            || !r0_au.is_finite()
            || r0_au <= 0.0
            || !q_temp.is_finite()
            || !p_sigma.is_finite()
        {
            return Err(KinemaError::InvalidVelocity(
                "hydrostatic power-law requires finite cs0 >= 0, r0 > 0, q_temp, and p_sigma",
            ));
        }
        Ok(Self {
            m_star_msun,
            cs0_ms,
            r0_au,
            q_temp,
            p_sigma,
        })
    }

    /// Isothermal sound speed $c_s(R)$ in $\mathrm{m\thinspace s^{-1}}$ at
    /// cylindrical radius `r_au` ($\mathrm{au}$).
    #[must_use]
    pub fn sound_speed_ms(self, r_au: f64) -> f64 {
        if r_au <= 0.0 || !r_au.is_finite() {
            return 0.0;
        }
        self.cs0_ms * (r_au / self.r0_au).powf(-0.5 * self.q_temp)
    }

    /// Midplane logarithmic pressure gradient
    /// $\gamma_{P,\mathrm{mid}} = -(p_\Sigma + \frac{3 + q_T}{2})$.
    #[must_use]
    pub fn midplane_pressure_slope(self) -> f64 {
        -(self.p_sigma + f64::midpoint(3.0, self.q_temp))
    }

    /// Midplane pressure scale height $H(R) = c_s(R) / \Omega_K(R)$ in
    /// $\mathrm{au}$ at cylindrical radius `r_au` ($\mathrm{au}$).
    #[must_use]
    pub fn scale_height_au(self, r_au: f64) -> f64 {
        let vk = midplane_keplerian_speed_ms(self.m_star_msun, r_au);
        if vk <= 0.0 {
            return 0.0;
        }
        r_au * self.sound_speed_ms(r_au) / vk
    }
}

impl RadialPressureTerm for HydrostaticPowerLaw {
    fn pressure_term_ms2(&self, coord: CylindricalCoord) -> f64 {
        if coord.r_au <= 0.0 || !coord.r_au.is_finite() || !coord.z_au.is_finite() {
            return 0.0;
        }
        let cs_sq = self.cs0_ms * self.cs0_ms * (coord.r_au / self.r0_au).powf(-self.q_temp);
        let midplane_term = cs_sq * self.midplane_pressure_slope();
        if coord.z_au == 0.0 {
            return midplane_term;
        }
        let r_sph = coord.r_au.hypot(coord.z_au);
        let sin_theta = coord.r_au / r_sph;
        let vk_mid_sq = GM_SUN_OVER_AU_MS2 * self.m_star_msun / coord.r_au;
        let vertical_term =
            vk_mid_sq * ((1.0 - self.q_temp) + self.q_temp * sin_theta - sin_theta.powi(3));
        midplane_term + vertical_term
    }
}

/// Azimuthal rotation field combining elevated Keplerian gravity with an
/// arbitrary [`RadialPressureTerm`]:
///
/// $$v_\phi(R, z) = \operatorname{sgn}(\mathrm{sense}) \sqrt{\max\left(v_K^2(R, z) + \frac{R}{\rho}\frac{\partial P}{\partial R},\thinspace 0\right)}.$$
#[derive(Clone, Debug, PartialEq)]
pub struct PressureSupportedKeplerian<P> {
    m_star_msun: f64,
    sense: RotationSense,
    pressure: P,
}

impl<P: RadialPressureTerm> PressureSupportedKeplerian<P> {
    /// Constructs a validated pressure-supported Keplerian velocity field.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidVelocity`] if `m_star_msun` is
    /// non-positive or non-finite.
    pub fn new(m_star_msun: f64, sense: RotationSense, pressure: P) -> Result<Self, KinemaError> {
        validate_stellar_mass(m_star_msun)?;
        Ok(Self {
            m_star_msun,
            sense,
            pressure,
        })
    }

    /// Central stellar mass $M_\star$ in $M_\odot$.
    #[must_use]
    pub const fn m_star_msun(&self) -> f64 {
        self.m_star_msun
    }

    /// Sky-plane rotation sense determining the sign of $v_\phi$.
    #[must_use]
    pub const fn sense(&self) -> RotationSense {
        self.sense
    }

    /// Reference to the radial pressure-gradient term.
    #[must_use]
    pub const fn pressure(&self) -> &P {
        &self.pressure
    }
}

impl<P: RadialPressureTerm> VelocityField for PressureSupportedKeplerian<P> {
    fn velocity_at(&self, coord: CylindricalCoord) -> Velocity3D {
        if coord.r_au <= 0.0 || !coord.r_au.is_finite() || !coord.z_au.is_finite() {
            return Velocity3D::ZERO;
        }
        let vk = keplerian_speed_ms(self.m_star_msun, coord.r_au, coord.z_au);
        let v_phi_sq = (vk * vk + self.pressure.pressure_term_ms2(coord)).max(0.0);
        Velocity3D::azimuthal(self.sense.sign() * v_phi_sq.sqrt())
    }
}

/// Treatment of the inner region $R \le R_c$ in [`UlrichEnvelopeField`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EnvelopeInnerMode {
    /// Evaluate pure Ulrich (1976) / Cassen--Moosman (1981) ballistic
    /// streamlines at all radii.
    #[default]
    BallisticEverywhere,
    /// Transition to elevated Keplerian rotation inside the centrifugal radius
    /// ($R \le R_c$) while using ballistic infall for $R > R_c$.
    KeplerianInsideRc,
}

/// Axisymmetric Ulrich (1976) / Cassen--Moosman (1981) rotating, infalling
/// ballistic envelope velocity field, with optional transition to an inner
/// Keplerian disk inside the centrifugal radius $R_c$.
///
/// In spherical coordinates $(r, \theta, \phi)$ with $\mu = \cos\theta$ and
/// initial streamline cosine $\mu_0(r / R_c, \lvert\mu\rvert)$ solved by
/// [`ulrich_mu0`]:
///
/// $$v_r = -\sqrt{\frac{G M_\star}{r}}\sqrt{1 + \frac{\mu}{\mu_0}}, \qquad v_\theta = \operatorname{sgn}(\mu)\sqrt{\frac{G M_\star}{r}}\sqrt{1 + \frac{\mu}{\mu_0}}\frac{\mu_0 - \lvert\mu\rvert}{\sin\theta},$$
///
/// $$v_\phi = \operatorname{sgn}(\mathrm{sense})\sqrt{\frac{G M_\star}{r}}\sqrt{1 - \frac{\mu}{\mu_0}}\frac{\sin\theta_0}{\sin\theta},$$
///
/// which converts directly into disk-frame cylindrical $(v_R, v_\phi, v_z)$
/// via [`Velocity3D::from_spherical`]. In the midplane ($z = 0, R > R_c$),
/// this reduces identically to $v_\phi = \operatorname{sgn}(\mathrm{sense})\sqrt{G M_\star R_c} / R$
/// and $v_R = -\sqrt{G M_\star / R}\sqrt{2 - R_c / R}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UlrichEnvelopeField {
    m_star_msun: f64,
    r_centrifugal_au: f64,
    sense: RotationSense,
    inner_mode: EnvelopeInnerMode,
}

impl UlrichEnvelopeField {
    /// Constructs a validated Ulrich / Cassen--Moosman envelope velocity field.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidVelocity`] if `m_star_msun <= 0`,
    /// `r_centrifugal_au <= 0`, or either value is non-finite.
    pub fn new(
        m_star_msun: f64,
        r_centrifugal_au: f64,
        sense: RotationSense,
        inner_mode: EnvelopeInnerMode,
    ) -> Result<Self, KinemaError> {
        validate_stellar_mass(m_star_msun)?;
        if !r_centrifugal_au.is_finite() || r_centrifugal_au <= 0.0 {
            return Err(KinemaError::InvalidVelocity(
                "centrifugal radius r_centrifugal_au must be positive and finite",
            ));
        }
        Ok(Self {
            m_star_msun,
            r_centrifugal_au,
            sense,
            inner_mode,
        })
    }

    /// Central protostellar mass $M_\star$ in $M_\odot$.
    #[must_use]
    pub const fn m_star_msun(self) -> f64 {
        self.m_star_msun
    }

    /// Centrifugal radius $R_c$ in $\mathrm{au}$.
    #[must_use]
    pub const fn r_centrifugal_au(self) -> f64 {
        self.r_centrifugal_au
    }

    /// Sky-plane rotation sense determining the sign of $v_\phi$.
    #[must_use]
    pub const fn sense(self) -> RotationSense {
        self.sense
    }

    /// Treatment of the inner region $R \le R_c$.
    #[must_use]
    pub const fn inner_mode(self) -> EnvelopeInnerMode {
        self.inner_mode
    }
}

impl VelocityField for UlrichEnvelopeField {
    fn velocity_at(&self, coord: CylindricalCoord) -> Velocity3D {
        if !coord.r_au.is_finite() || !coord.z_au.is_finite() || coord.r_au < 0.0 {
            return Velocity3D::ZERO;
        }
        let r_sph = coord.r_au.hypot(coord.z_au);
        if r_sph == 0.0 {
            return Velocity3D::ZERO;
        }
        if self.inner_mode == EnvelopeInnerMode::KeplerianInsideRc
            && coord.r_au <= self.r_centrifugal_au
        {
            let speed = keplerian_speed_ms(self.m_star_msun, coord.r_au, coord.z_au);
            return Velocity3D::azimuthal(self.sense.sign() * speed);
        }

        let r_dim = r_sph / self.r_centrifugal_au;
        let sin_theta = coord.r_au / r_sph;
        let cos_theta = coord.z_au / r_sph;
        let v_unit = (GM_SUN_OVER_AU_MS2 * self.m_star_msun / r_sph).sqrt();

        if sin_theta <= 1e-15 {
            // Polar axis: pure radial free-fall toward the origin.
            let v_r_sph = -v_unit * std::f64::consts::SQRT_2;
            return Velocity3D::from_spherical(coord.r_au, coord.z_au, v_r_sph, 0.0, 0.0);
        }

        let mu_abs = cos_theta.abs();
        let sign_mu = if coord.z_au >= 0.0 { 1.0 } else { -1.0 };
        let mu0 = ulrich_mu0(r_dim, mu_abs);
        let sin_theta0 = (1.0 - mu0 * mu0).max(0.0).sqrt();

        // Streamline identity: 1 - mu / mu0 = sin^2(theta0) / (r / R_c),
        // avoiding 0 / 0 when mu = mu0 = 0 in the outer midplane.
        let one_minus_mm = (sin_theta0 * sin_theta0) / r_dim;
        let one_plus_mm = (2.0 - one_minus_mm).max(0.0);
        let sqrt_one_plus = one_plus_mm.sqrt();

        let v_r_sph = -v_unit * sqrt_one_plus;
        let v_theta = sign_mu * v_unit * sqrt_one_plus * (mu0 - mu_abs) / sin_theta;
        let v_phi =
            self.sense.sign() * v_unit * one_minus_mm.max(0.0).sqrt() * (sin_theta0 / sin_theta);

        Velocity3D::from_spherical(coord.r_au, coord.z_au, v_r_sph, v_theta, v_phi)
    }
}

fn validate_stellar_mass(m_star_msun: f64) -> Result<(), KinemaError> {
    if !m_star_msun.is_finite() || m_star_msun <= 0.0 {
        return Err(KinemaError::InvalidVelocity(
            "stellar mass m_star_msun must be positive and finite",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use codata::astro::iau2015::{AU_SI, GM_SUN_SI};
    use spectre::beam::Angle;

    use super::VelocityField;
    use super::{EnvelopeInnerMode, KeplerianMode};
    use super::{
        HydrostaticPowerLaw, KeplerianField, PressureSupportedKeplerian, UlrichEnvelopeField,
        Velocity3D,
    };
    use super::{keplerian_speed_ms, midplane_keplerian_speed_ms, ulrich_mu0};
    use crate::error::KinemaError;
    use crate::geometry::coords::{CylindricalCoord, DiskOrientation, SkyOffset};
    use crate::geometry::coords::{RotationSense, SurfaceSide};
    use crate::geometry::projection::DiskGeometry;
    use crate::geometry::surface::{EmittingSurface, SurfacePair};

    const EPS: f64 = 1e-10;

    #[test]
    fn keplerian_speeds_match_iau2015_and_origin_guards() {
        // Earth's circular speed at 1 au around 1 M_sun.
        let v_earth = midplane_keplerian_speed_ms(1.0, 1.0);
        let expected = (GM_SUN_SI / AU_SI).sqrt();
        assert!((v_earth - expected).abs() < 1e-11);
        assert!((v_earth - 29_784.691_8).abs() < 1e-3);

        // Elevated Keplerian at R = 100 au, z = 25 au around 1.5 M_sun.
        let r = 100.0;
        let z = 25.0;
        let v_elev = keplerian_speed_ms(1.5, r, z);
        let expected_elev = ((GM_SUN_SI * 1.5 / AU_SI) * r * r / (r * r + z * z).powf(1.5)).sqrt();
        assert!((v_elev - expected_elev).abs() < EPS);
        assert!(v_elev < midplane_keplerian_speed_ms(1.5, r));

        // Origin and invalid guards return 0 without NaN.
        assert_eq!(keplerian_speed_ms(1.0, 0.0, 10.0), 0.0);
        assert_eq!(keplerian_speed_ms(1.0, 0.0, 0.0), 0.0);
        assert_eq!(midplane_keplerian_speed_ms(1.0, 0.0), 0.0);
    }

    #[test]
    fn los_projection_signs_hold_across_quadrants_and_inclination_signs() {
        let v_sys = 5_000.0;
        let r = 100.0;
        let z = 15.0;

        for (sense, inc_deg) in [
            (RotationSense::CounterClockwise, 40.0),
            (RotationSense::Clockwise, -40.0),
        ] {
            let inc = Angle::from_deg(inc_deg);
            let kep = KeplerianField::elevated(1.0, sense).unwrap();

            // Redshifted major axis (phi = 0): v_los > v_sys for BOTH CCW (i>0) and CW (i<0).
            let c_red = CylindricalCoord::new(r, Angle::from_deg(0.0), z).unwrap();
            let v_red = kep.velocity_at(c_red).project_los(c_red.phi, inc, v_sys);
            assert!(v_red > v_sys);

            // Blueshifted major axis (phi = 180 deg): v_los < v_sys for both signs.
            let c_blue = CylindricalCoord::new(r, Angle::from_deg(180.0), z).unwrap();
            let v_blue = kep.velocity_at(c_blue).project_los(c_blue.phi, inc, v_sys);
            assert!(v_blue < v_sys);
            assert!(((v_red - v_sys) + (v_blue - v_sys)).abs() < EPS);

            // Minor axes (phi = +/-90 deg): pure rotation has zero LOS projection.
            for &phi_deg in &[-90.0, 90.0] {
                let c_min = CylindricalCoord::new(r, Angle::from_deg(phi_deg), z).unwrap();
                let v_min = kep.velocity_at(c_min).project_los(c_min.phi, inc, v_sys);
                assert!((v_min - v_sys).abs() < EPS);
            }

            // Pure inward radial flow (v_R < 0):
            // On the near side (phi = -90 for i>0; phi = +90 for i<0), gas moves
            // AWAY from the observer toward the star -> REDSHIFTED (v_los > v_sys).
            let infall = Velocity3D::new(-400.0, 0.0, 0.0);
            let phi_near = Angle::from_deg(-90.0 * sense.sign());
            let phi_far = Angle::from_deg(90.0 * sense.sign());
            assert!(infall.project_los(phi_near, inc, v_sys) > v_sys);
            assert!(infall.project_los(phi_far, inc, v_sys) < v_sys);

            // Upward vertical flow (v_z > 0) moves toward the observer for |i| < 90 deg -> BLUESHIFTED.
            let upward = Velocity3D::new(0.0, 0.0, 250.0);
            assert!(upward.project_los(Angle::from_deg(0.0), inc, v_sys) < v_sys);
        }

        // Vector algebra sanity.
        let a = Velocity3D::new(10.0, 20.0, 30.0);
        let b = Velocity3D::new(-4.0, 5.0, -6.0);
        assert_eq!(a + b, Velocity3D::new(6.0, 25.0, 24.0));
        assert_eq!(a - b, Velocity3D::new(14.0, 15.0, 36.0));
        assert_eq!(-a, Velocity3D::new(-10.0, -20.0, -30.0));
    }

    #[test]
    fn pressure_supported_keplerian_matches_hydrostatic_equilibrium_and_barotropy() {
        let m_star = 1.2;
        let r_au = 100.0;
        let z_au = 25.0;

        // Globally isothermal (q_T = 0): exact barotropic disk must have v_phi independent of z.
        let barotropic = HydrostaticPowerLaw::new(m_star, 350.0, 100.0, 0.0, 1.0).unwrap();
        let field_baro =
            PressureSupportedKeplerian::new(m_star, RotationSense::CounterClockwise, barotropic)
                .unwrap();
        let v_mid = field_baro
            .velocity_at(CylindricalCoord::new(r_au, Angle::from_deg(0.0), 0.0).unwrap())
            .v_phi_ms;
        let v_elev = field_baro
            .velocity_at(CylindricalCoord::new(r_au, Angle::from_deg(0.0), z_au).unwrap())
            .v_phi_ms;
        assert!((v_mid - v_elev).abs() < 1e-10);
        // Sub-Keplerian at the midplane since gamma_P = -2.5 < 0.
        assert!(v_mid < midplane_keplerian_speed_ms(m_star, r_au));

        // Radially decreasing temperature (q_T = 0.5): matches Nelson+2013 Eq. 7 identically.
        let flared_t = HydrostaticPowerLaw::new(m_star, 350.0, 100.0, 0.5, 1.0).unwrap();
        let field_t =
            PressureSupportedKeplerian::new(m_star, RotationSense::Clockwise, flared_t).unwrap();
        let coord = CylindricalCoord::new(r_au, Angle::from_deg(30.0), z_au).unwrap();
        let v_phi = field_t.velocity_at(coord).v_phi_ms;
        assert!(v_phi < 0.0);
        let r_sph = r_au.hypot(z_au);
        let expected_sq = (GM_SUN_SI * m_star / (r_au * AU_SI)) * (0.5 + 0.5 * r_au / r_sph)
            - 350.0 * 350.0 * (1.0 + 0.5 * 3.5);
        assert!((v_phi * v_phi - expected_sq).abs() < 1e-7);
        assert!(flared_t.scale_height_au(r_au) > 0.0);
    }

    #[test]
    fn ulrich_cubic_and_streamlines_conserve_energy_and_angular_momentum() {
        let m_star = 0.8;
        let rc_au = 120.0;
        let env = UlrichEnvelopeField::new(
            m_star,
            rc_au,
            RotationSense::CounterClockwise,
            EnvelopeInnerMode::BallisticEverywhere,
        )
        .unwrap();

        // Check cubic residual across all three discriminant regimes (r < Rc, r = Rc, r > Rc).
        for &r_dim in &[0.15, 0.5, 0.99, 1.0, 1.01, 2.5, 10.0] {
            for &mu in &[0.0, 0.05, 0.35, 0.7, 0.99, 1.0] {
                let mu0 = ulrich_mu0(r_dim, mu);
                let cubic = mu0 * mu0 * mu0 + (r_dim - 1.0) * mu0 - r_dim * mu;
                assert!(
                    cubic.abs() < 1e-12,
                    "cubic residual {cubic} at r/Rc={r_dim}, mu={mu}"
                );
            }
        }

        // Exact free-fall energy conservation v^2 = 2 G M_star / r_sph and
        // specific angular momentum L_z = sqrt(G M_star R_c) sin^2(theta_0).
        for &r_au in &[20.0, 80.0, 120.0, 220.0, 400.0] {
            for &z_au in &[-90.0, -20.0, 0.0, 20.0, 90.0] {
                let coord = CylindricalCoord::new(r_au, Angle::from_deg(25.0), z_au).unwrap();
                let vel = env.velocity_at(coord);
                let r_sph = coord.spherical_radius_au();
                let v_ff_sq = 2.0 * (GM_SUN_SI / AU_SI) * m_star / r_sph;
                let speed_sq = vel.speed_ms().powi(2);
                assert!(
                    (speed_sq - v_ff_sq).abs() / v_ff_sq < 1e-12,
                    "energy error at R={r_au}, z={z_au}: {speed_sq} vs {v_ff_sq}"
                );

                let mu0 = ulrich_mu0(r_sph / rc_au, (z_au / r_sph).abs());
                let sin2_theta0 = 1.0 - mu0 * mu0;
                let expected_lz = ((GM_SUN_SI / AU_SI) * m_star * rc_au).sqrt() * sin2_theta0;
                let actual_lz = r_au * vel.v_phi_ms.abs();
                assert!(
                    (actual_lz - expected_lz).abs() <= 1e-9 * expected_lz.max(1.0),
                    "angular momentum error at R={r_au}, z={z_au}"
                );

                // Infall always moves toward the midplane vertically (z * v_z <= 0).
                if z_au != 0.0 {
                    assert!(z_au * vel.v_z_ms <= 0.0);
                }
            }
        }

        // Midplane limit outside R_c matches analytical ballistic infall exactly.
        let r_out = 250.0;
        let vel_mid =
            env.velocity_at(CylindricalCoord::new(r_out, Angle::from_deg(0.0), 0.0).unwrap());
        let expected_vphi = ((GM_SUN_SI / AU_SI) * m_star * rc_au).sqrt() / r_out;
        let expected_vr =
            -((GM_SUN_SI / AU_SI) * m_star / r_out).sqrt() * (2.0 - rc_au / r_out).sqrt();
        assert!((vel_mid.v_phi_ms - expected_vphi).abs() < 1e-10);
        assert!((vel_mid.v_r_ms - expected_vr).abs() < 1e-10);
        assert!(vel_mid.v_z_ms.abs() < 1e-12);

        // KeplerianInsideRc transitions smoothly to elevated Keplerian inside R_c.
        let hybrid = UlrichEnvelopeField::new(
            m_star,
            rc_au,
            RotationSense::CounterClockwise,
            EnvelopeInnerMode::KeplerianInsideRc,
        )
        .unwrap();
        let inner =
            hybrid.velocity_at(CylindricalCoord::new(60.0, Angle::from_deg(0.0), 10.0).unwrap());
        assert_eq!(inner.v_r_ms, 0.0);
        assert_eq!(inner.v_z_ms, 0.0);
        assert!((inner.v_phi_ms - keplerian_speed_ms(m_star, 60.0, 10.0)).abs() < EPS);

        // Polar axis guard (R = 0, z != 0): pure radial free-fall without NaN.
        let pole = env.velocity_at(CylindricalCoord::new(0.0, Angle::from_deg(0.0), 80.0).unwrap());
        let expected_pole_vz = -(2.0 * (GM_SUN_SI / AU_SI) * m_star / 80.0).sqrt();
        assert_eq!(pole.v_r_ms, 0.0);
        assert_eq!(pole.v_phi_ms, 0.0);
        assert!((pole.v_z_ms - expected_pole_vz).abs() < 1e-10);
    }

    #[test]
    fn velocity_field_integrates_directly_with_ray_intersection() {
        let orient = DiskOrientation::new(
            Angle::from_deg(45.0),
            Angle::from_deg(120.0),
            SkyOffset::ZERO,
        )
        .unwrap();
        let surf = EmittingSurface::conical(0.2).unwrap();
        let disk = DiskGeometry::new(orient, SurfacePair::symmetric(surf), 250.0).unwrap();
        let kep = KeplerianField::new(
            1.0,
            RotationSense::CounterClockwise,
            KeplerianMode::Elevated,
        )
        .unwrap();

        let sky = disk.project_sky(100.0, Angle::from_deg(30.0), SurfaceSide::Upper);
        let hit = disk.deproject_sky(sky, SurfaceSide::Upper).unwrap();
        let v_los = kep.los_velocity_at(hit, 3_500.0);
        let expected = 3_500.0
            + keplerian_speed_ms(1.0, 100.0, 20.0)
                * Angle::from_deg(30.0).cos()
                * Angle::from_deg(45.0).sin();
        assert!((v_los - expected).abs() < 1e-6);
    }

    #[test]
    fn validation_rejects_invalid_velocity_parameters() {
        assert!(matches!(
            KeplerianField::elevated(0.0, RotationSense::CounterClockwise),
            Err(KinemaError::InvalidVelocity(_))
        ));
        assert!(matches!(
            HydrostaticPowerLaw::new(1.0, -10.0, 100.0, 0.5, 1.0),
            Err(KinemaError::InvalidVelocity(_))
        ));
        assert!(matches!(
            UlrichEnvelopeField::new(
                1.0,
                0.0,
                RotationSense::CounterClockwise,
                EnvelopeInnerMode::BallisticEverywhere
            ),
            Err(KinemaError::InvalidVelocity(_))
        ));
    }
}
