//! Canonical coordinate systems, sign conventions, and disk orientation.
//!
//! # Canonical frame
//!
//! Every module in `kinema` uses one right-handed coordinate convention:
//!
//! - **Sky plane:** Celestial offsets $(\Delta\alpha, \Delta\delta)$ relative
//!   to the phase center, with $+\Delta\alpha$ East (left on sky) and
//!   $+\Delta\delta$ North (up on sky). In standard `(ny, nx)` FITS images
//!   loaded by `spectre`, row $y$ increases North ($\mathrm{CDELT2} > 0$) and
//!   column $x$ increases West ($\mathrm{CDELT1} < 0$).
//! - **Position angle:** $\mathrm{PA} \in [0, 2\pi)$ measured East of North
//!   (counterclockwise on sky from $+\Delta\delta$ toward $+\Delta\alpha$) to
//!   the **redshifted** semi-major axis.
//! - **Rotated sky frame $(x^{\prime}, y^{\prime})$:** Involutory sky-to-major/minor rotation
//!   placing $+x^{\prime}$ along $\mathrm{PA}$ and $+y^{\prime}$ at $\mathrm{PA} + 90^\circ$
//!   (counterclockwise on sky):
//!
//!   $$x^{\prime} = \Delta\alpha \sin\mathrm{PA} + \Delta\delta \cos\mathrm{PA}, \qquad y^{\prime} = \Delta\alpha \cos\mathrm{PA} - \Delta\delta \sin\mathrm{PA},$$
//!
//!   $$\Delta\alpha = x^{\prime} \sin\mathrm{PA} + y^{\prime} \cos\mathrm{PA}, \qquad \Delta\delta = x^{\prime} \cos\mathrm{PA} - y^{\prime} \sin\mathrm{PA}.$$
//! - **Disk cylindrical frame $(R, \phi, z)$ and signed inclination
//!   $i \in [-\pi/2, \pi/2]$:** Right-handed disk basis
//!   $(\hat{x}\_d, \hat{y}\_d, \hat{z}\_d)$ with $\hat{x}\_d = \hat{x}^{\prime}$,
//!   $\hat{y}\_d = \cos i\thinspace\hat{y}^{\prime} + \sin i\thinspace\hat{n}\_{\mathrm{away}}$, and
//!   $\hat{z}\_d = \sin i\thinspace\hat{y}^{\prime} - \cos i\thinspace\hat{n}\_{\mathrm{away}}$
//!   (so $+z$ faces the observer when $\lvert i \rvert < \pi/2$):
//!
//!   $$x^{\prime} = R\cos\phi, \qquad y^{\prime} = R\sin\phi \cos i + z\sin i, \qquad z_{\mathrm{away}} = R\sin\phi \sin i - z\cos i.$$
//! - **Line-of-sight velocity (positive away from observer):**
//!
//!   $$v_{\mathrm{los}}(R, \phi, z) = v_{\mathrm{sys}} + v_\phi \cos\phi \sin i + v_R \sin\phi \sin i - v_z \cos i.$$
//!
//!   For $i > 0$, the near side lies at $-y^{\prime}$ ($\mathrm{PA} - 90^\circ$), the
//!   far side lies at $+y^{\prime}$ ($\mathrm{PA} + 90^\circ$), an elevated upper
//!   surface ($z > 0$) projects toward $+y^{\prime}$, and redshifted emission at
//!   $\phi = 0$ corresponds to $v_\phi > 0$ (counterclockwise on sky). For
//!   $i < 0$, the near side lies at $+y^{\prime}$ ($\mathrm{PA} + 90^\circ$), an
//!   elevated upper surface projects toward $-y^{\prime}$, and redshifted emission at
//!   $\phi = 0$ corresponds to $v_\phi < 0$ (clockwise on sky), preserving
//!   $v_\phi \sin i > 0$ at $\phi = 0$.
//!
//! # Conversions to upstream tools
//!
//! Denoting `kinema`'s canonical parameters by
//! $(\mathrm{PA}\_K, i_K, \phi_K, z_K, v_{\phi,K}, v_{R,K}, v_{z,K})$:
//!
//! | Tool | $\mathrm{PA}$ | Inclination | Disk coordinates and velocities |
//! | :--- | :--- | :--- | :--- |
//! | `ConeRot` | $\mathrm{PA}\_{\mathrm{CR}} = \mathrm{PA}\_K$ | $i_{\mathrm{CR}} = i_K$ ($\lvert i_{\mathrm{CR}} \rvert \le \pi/2$); $i_K = \pi - i_{\mathrm{CR}}$ ($i_{\mathrm{CR}} > \pi/2$) | $(y_{\mathrm{rot}}, x_{\mathrm{rot}}) = (x^{\prime}\_K, y^{\prime}\_K)$; exact 1:1 for $\lvert i_{\mathrm{CR}} \rvert \le \pi/2$. For $i_{\mathrm{CR}} > \pi/2$: $\phi_K = -\theta$, $v_{\phi,K} = v_\phi$, $v_{R,K} = -v_R$, $v_{z,K} = -v_z$. |
//! | `onion` | $\mathrm{PA}\_{\mathrm{on}} = \mathrm{PA}\_K$ | $i_{\mathrm{on}} = \lvert i_K \rvert$, `hdir` $= \operatorname{sgn}(i_K)$ | Rotated sky axes match $(+x^{\prime}\_K, +y^{\prime}\_K)$; height stored as $\lvert z_K \rvert$. |
//! | `eddy` / `gofish` | $\mathrm{PA} = \mathrm{PA}\_K$ | $i = -i_K$ | $\theta = \phi_K$, $z = z_K$, $v_{\phi,K} = \operatorname{sgn}(i_K)\thinspace v_\phi$, $v_{R,K} = v_r$, $v_{z,K} = v_z$. |
//! | `disksurf` | $\mathrm{PA}\_{\mathrm{ds}} = \mathrm{PA}\_K$ | $i_{\mathrm{ds}} = -i_K$ | Rotated frame $(x_{\mathrm{ds}}, y_{\mathrm{ds}}) = (+x^{\prime}\_K, -y^{\prime}\_K)$, $z_{\mathrm{ds}} = z_K$, $v_{\mathrm{int}} = \lvert v_{\phi,K} \rvert$. |
//! | `alfahor` | $\mathrm{pa}\_{\mathrm{af}} = -\operatorname{sgn}(i_K)\thinspace\mathrm{PA}\_K$ ($\mathrm{PA}\_K > 0$) | $i_{\mathrm{af}} = \lvert i_K \rvert$ | Rotated axes equal $\operatorname{sgn}(i_K)(x^{\prime}\_K, y^{\prime}\_K)$; $h = z_K \ge 0$. |
//! | `dynamite` | $\mathrm{PA}\_{\mathrm{dy}} = \mathrm{PA}\_K$ | $\mathrm{inc}\_{\mathrm{dy}} = \lvert i_K \rvert$, `inc_sign` $= -\operatorname{sgn}(i_K)$ | Rotated axes equal $\operatorname{sgn}(i_K)(x^{\prime}\_K, y^{\prime}\_K)$; $h = z_K \ge 0$. |
//! | `discminer` | $\mathrm{PA}\_{\mathrm{DM}} = \mathrm{PA}\_K + \pi/2$ (if $s_v \operatorname{sgn}(i_{\mathrm{DM}}) > 0$) or $\mathrm{PA}\_K - \pi/2$ (if $s_v \operatorname{sgn}(i_{\mathrm{DM}}) < 0$) | $i_{\mathrm{DM}} = -i_K$ (first branch) or $+i_K$ (second branch) | Sky $(x_{\mathrm{sky}}, y_{\mathrm{sky}}) = (-\Delta\alpha, +\Delta\delta)$; $\phi_{\mathrm{DM}} = \phi_K$ (first) or $\phi_K + \pi$ (second); $z_{\mathrm{DM}} = z_K$, $v_{\phi,K} = -v_{\phi,\mathrm{DM}}$, $v_{R,K} = v_{R,\mathrm{DM}}$, $v_{z,K} = v_{z,\mathrm{DM}}$. |
//! | `warpfitter` | $\delta\mathrm{PA} = \delta\mathrm{PA}\_K$ | $\delta i = \delta i_K$ | Direct match for $(\delta i, \delta\mathrm{PA})$ under the same $(i_0, \phi)$. |
//! | `SLAM` | $\mathrm{PA}\_K = \mathrm{PA}\_{\mathrm{PV}}$ (`'13'`) or $+180^\circ$ (`'24'`); EoN in `channelfit` / `velgrad` | Unsigned $i \in [0, \pi/2]$ (`pvfitting`: $i \in [0, \pi]$) | `utils.rot` yields $(s, t) = (y^{\prime}\_K, x^{\prime}\_K)$; `channelfit` has $\mathrm{sign}\_{\mathrm{maj}} = +1$, $\mathrm{sign}\_{\mathrm{min}} = \operatorname{sgn}(i_K)$. |
//! | `keplerian_mask` / `wrinkleology` / `csalt` | $\mathrm{PA} = \mathrm{PA}\_K$ | $i = -i_K$ | $y_{\mathrm{rot}} = R\sin t\cos i - z\sin i$; $v_{\phi,K} = -\operatorname{sgn}(i)\thinspace v_\theta$. |
//! | `wakeflow` / `spiralmoments` | $\mathrm{PA}\_{\mathrm{sm}} = \mathrm{PA}\_K + \pi/2$ | $i_{\mathrm{sm}} = -i_K$ | Sky $(x_{\mathrm{sm}}, y_{\mathrm{sm}}) = (-\Delta\alpha, +\Delta\delta)$, $\phi + \phi_{\mathrm{off}} = \phi_K$, $z_{\mathrm{away}} = -z_{\mathrm{inc}}$. |

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use spectre::beam::Angle;

use crate::error::KinemaError;

/// Sky-plane rotation sense of a protoplanetary disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationSense {
    /// Counterclockwise rotation on the sky (increasing disk azimuth $\phi$,
    /// corresponding to $i > 0$ and $v_\phi > 0$ when $\mathrm{PA}$ points to
    /// the redshifted major axis).
    CounterClockwise,
    /// Clockwise rotation on the sky (decreasing disk azimuth $\phi$,
    /// corresponding to $i < 0$ and $v_\phi < 0$ when $\mathrm{PA}$ points to
    /// the redshifted major axis).
    Clockwise,
}

impl RotationSense {
    /// Returns $+1$ for [`Self::CounterClockwise`] and $-1$ for [`Self::Clockwise`].
    #[must_use]
    pub const fn sign(self) -> f64 {
        match self {
            Self::CounterClockwise => 1.0,
            Self::Clockwise => -1.0,
        }
    }
}

/// Which side of the disk midplane an emitting surface lies on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceSide {
    /// Observer-facing upper surface ($z > 0$ for $|i| < \pi/2$).
    Upper,
    /// Back-facing lower surface ($z < 0$ for $|i| < \pi/2$).
    Lower,
}

impl SurfaceSide {
    /// Returns $+1$ for [`Self::Upper`] and $-1$ for [`Self::Lower`].
    #[must_use]
    pub const fn sign(self) -> f64 {
        match self {
            Self::Upper => 1.0,
            Self::Lower => -1.0,
        }
    }
}

/// Wraps an angle into $[0, 2\pi)$.
#[must_use]
pub fn wrap_angle_2pi(angle: Angle) -> Angle {
    let wrapped = angle.as_rad().rem_euclid(TAU);
    // Avoid returning TAU due to negative sub-ULP inputs rounding up in rem_euclid.
    Angle::from_rad(if wrapped >= TAU { 0.0 } else { wrapped })
}

/// Wraps an angle into $(-\pi, \pi]$.
#[must_use]
pub fn wrap_angle_pi(angle: Angle) -> Angle {
    let shifted = (angle.as_rad() + PI).rem_euclid(TAU) - PI;
    Angle::from_rad(if shifted <= -PI { PI } else { shifted })
}

/// Angular sky-plane offset $(\Delta\alpha, \Delta\delta)$ with $+\Delta\alpha$
/// East (left on sky) and $+\Delta\delta$ North (up on sky).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkyOffset {
    /// Right-ascension offset $\Delta\alpha$ (positive East / left).
    pub dra: Angle,
    /// Declination offset $\Delta\delta$ (positive North / up).
    pub ddec: Angle,
}

impl SkyOffset {
    /// Zero angular offset at the phase center.
    pub const ZERO: Self = Self {
        dra: Angle::from_rad(0.0),
        ddec: Angle::from_rad(0.0),
    };

    /// Constructs a sky offset from right-ascension and declination [`Angle`] offsets.
    #[must_use]
    pub const fn new(dra: Angle, ddec: Angle) -> Self {
        Self { dra, ddec }
    }

    /// Constructs a sky offset from arcsecond offsets $(\Delta\alpha, \Delta\delta)$.
    #[must_use]
    pub const fn from_arcsec(dra_arcsec: f64, ddec_arcsec: f64) -> Self {
        Self {
            dra: Angle::from_arcsec(dra_arcsec),
            ddec: Angle::from_arcsec(ddec_arcsec),
        }
    }

    /// Returns the angular offset of `self` relative to `center`.
    #[must_use]
    pub fn relative_to(self, center: Self) -> Self {
        Self {
            dra: self.dra - center.dra,
            ddec: self.ddec - center.ddec,
        }
    }

    /// Radial angular separation $\sqrt{\Delta\alpha^2 + \Delta\delta^2}$.
    #[must_use]
    pub fn separation(self) -> Angle {
        Angle::from_rad(self.dra.as_rad().hypot(self.ddec.as_rad()))
    }

    /// Position angle East of North in $[0, 2\pi)$.
    #[must_use]
    pub fn position_angle(self) -> Angle {
        wrap_angle_2pi(Angle::from_rad(self.dra.as_rad().atan2(self.ddec.as_rad())))
    }

    /// Converts angular offsets to physical sky-plane offsets in $\mathrm{au}$
    /// via $x\thinspace[\mathrm{au}] = \theta\thinspace[\mathrm{arcsec}] \cdot d\thinspace[\mathrm{pc}]$.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidDistance`] if `distance_pc` is non-positive
    /// or non-finite.
    pub fn to_physical_au(self, distance_pc: f64) -> Result<SkyPlaneAu, KinemaError> {
        validate_distance_pc(distance_pc)?;
        Ok(SkyPlaneAu {
            east_au: self.dra.as_arcsec() * distance_pc,
            north_au: self.ddec.as_arcsec() * distance_pc,
        })
    }

    /// Converts physical sky-plane offsets in $\mathrm{au}$ to angular offsets
    /// via $\theta\thinspace[\mathrm{arcsec}] = x\thinspace[\mathrm{au}] / d\thinspace[\mathrm{pc}]$.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidDistance`] if `distance_pc` is non-positive
    /// or non-finite.
    pub fn from_physical_au(pos: SkyPlaneAu, distance_pc: f64) -> Result<Self, KinemaError> {
        validate_distance_pc(distance_pc)?;
        Ok(Self::from_arcsec(
            pos.east_au / distance_pc,
            pos.north_au / distance_pc,
        ))
    }
}

/// Physical sky-plane coordinates in $\mathrm{au}$ relative to the disk center,
/// with $+\mathrm{east}$ left on sky and $+\mathrm{north}$ up on sky.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkyPlaneAu {
    /// Offset toward East (left on sky) in $\mathrm{au}$.
    pub east_au: f64,
    /// Offset toward North (up on sky) in $\mathrm{au}$.
    pub north_au: f64,
}

impl SkyPlaneAu {
    /// Origin $(0, 0)$ in $\mathrm{au}$.
    pub const ZERO: Self = Self {
        east_au: 0.0,
        north_au: 0.0,
    };

    /// Constructs physical sky-plane coordinates in $\mathrm{au}$.
    #[must_use]
    pub const fn new(east_au: f64, north_au: f64) -> Self {
        Self { east_au, north_au }
    }

    /// Rotates sky-plane coordinates into the disk major/minor sky frame
    /// $(x^{\prime}, y^{\prime})$ aligned with position angle `pa` (East of North to the
    /// redshifted major axis):
    /// $x^{\prime} = \Delta x_{\mathrm{E}}\sin\mathrm{PA} + \Delta y_{\mathrm{N}}\cos\mathrm{PA}$,
    /// $y^{\prime} = \Delta x_{\mathrm{E}}\cos\mathrm{PA} - \Delta y_{\mathrm{N}}\sin\mathrm{PA}$.
    #[must_use]
    pub fn rotate_to_major_axis(self, pa: Angle) -> RotatedSkyAu {
        let (sin_pa, cos_pa) = pa.as_rad().sin_cos();
        RotatedSkyAu {
            major_au: self.east_au * sin_pa + self.north_au * cos_pa,
            minor_au: self.east_au * cos_pa - self.north_au * sin_pa,
        }
    }

    /// Inverse rotation from disk-aligned sky coordinates $(x^{\prime}, y^{\prime})$ back to
    /// celestial East/North offsets in $\mathrm{au}$.
    #[must_use]
    pub fn from_major_axis(rotated: RotatedSkyAu, pa: Angle) -> Self {
        let (sin_pa, cos_pa) = pa.as_rad().sin_cos();
        Self {
            east_au: rotated.major_au * sin_pa + rotated.minor_au * cos_pa,
            north_au: rotated.major_au * cos_pa - rotated.minor_au * sin_pa,
        }
    }

    /// Sky-plane radial distance $\sqrt{\Delta x_{\mathrm{E}}^2 + \Delta y_{\mathrm{N}}^2}$
    /// in $\mathrm{au}$.
    #[must_use]
    pub fn radius_au(self) -> f64 {
        self.east_au.hypot(self.north_au)
    }

    /// Position angle East of North in $[0, 2\pi)$.
    #[must_use]
    pub fn position_angle(self) -> Angle {
        wrap_angle_2pi(Angle::from_rad(self.east_au.atan2(self.north_au)))
    }
}

/// Physical sky-plane coordinates $(x^{\prime}, y^{\prime})$ in $\mathrm{au}$ aligned with the
/// disk major and minor axes.
///
/// $+x^{\prime}$ (`major_au`) points along $\mathrm{PA}$ (East of North to the
/// redshifted major axis), and $+y^{\prime}$ (`minor_au`) points $90^\circ$
/// counterclockwise on the sky ($\mathrm{PA} + 90^\circ$).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RotatedSkyAu {
    /// Coordinate $x^{\prime}$ along the redshifted semi-major axis ($\mathrm{PA}$) in $\mathrm{au}$.
    pub major_au: f64,
    /// Coordinate $y^{\prime}$ along $\mathrm{PA} + 90^\circ$ (CCW on sky) in $\mathrm{au}$.
    pub minor_au: f64,
}

impl RotatedSkyAu {
    /// Constructs rotated sky-plane coordinates in $\mathrm{au}$.
    #[must_use]
    pub const fn new(major_au: f64, minor_au: f64) -> Self {
        Self { major_au, minor_au }
    }

    /// Rotates back into celestial East/North sky coordinates in $\mathrm{au}$.
    #[must_use]
    pub fn to_sky_plane(self, pa: Angle) -> SkyPlaneAu {
        SkyPlaneAu::from_major_axis(self, pa)
    }
}

/// Disk-frame cylindrical coordinates $(R, \phi, z)$ in $\mathrm{au}$ and
/// [`Angle`].
///
/// $\phi = 0$ lies on the redshifted semi-major axis ($+x^{\prime}$) and increases
/// toward $+y^{\prime}$ ($\mathrm{PA} + 90^\circ$). $z > 0$ lies on the upper
/// (observer-facing) side of the midplane when $\lvert i \rvert < \pi/2$.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CylindricalCoord {
    /// Cylindrical midplane radius $R \ge 0$ in $\mathrm{au}$.
    pub r_au: f64,
    /// Disk azimuth $\phi$ measured from $+x^{\prime}$ toward $+y^{\prime}$.
    pub phi: Angle,
    /// Height $z$ above the disk midplane in $\mathrm{au}$.
    pub z_au: f64,
}

impl CylindricalCoord {
    /// Constructs validated disk-frame cylindrical coordinates.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidRadius`] if `r_au` is negative or non-finite.
    pub fn new(r_au: f64, phi: Angle, z_au: f64) -> Result<Self, KinemaError> {
        if !r_au.is_finite() || r_au < 0.0 {
            return Err(KinemaError::InvalidRadius { r_au });
        }
        Ok(Self { r_au, phi, z_au })
    }

    /// Spherical distance $r_{\mathrm{sph}} = \sqrt{R^2 + z^2}$ in $\mathrm{au}$.
    #[must_use]
    pub fn spherical_radius_au(self) -> f64 {
        self.r_au.hypot(self.z_au)
    }

    /// Converts $(R, \phi, z)$ to right-handed disk Cartesian coordinates
    /// $(x_d, y_d, z_d) = (R\cos\phi, R\sin\phi, z)$ in $\mathrm{au}$.
    #[must_use]
    pub fn to_cartesian_au(self) -> (f64, f64, f64) {
        let (sin_phi, cos_phi) = self.phi.as_rad().sin_cos();
        (self.r_au * cos_phi, self.r_au * sin_phi, self.z_au)
    }

    /// Converts disk Cartesian coordinates $(x_d, y_d, z_d)$ in $\mathrm{au}$
    /// to cylindrical coordinates with $\phi \in (-\pi, \pi]$.
    #[must_use]
    pub fn from_cartesian_au(x_au: f64, y_au: f64, z_au: f64) -> Self {
        Self {
            r_au: x_au.hypot(y_au),
            phi: wrap_angle_pi(Angle::from_rad(y_au.atan2(x_au))),
            z_au,
        }
    }
}

/// Validated geometric orientation of an inclined protoplanetary disk on the sky.
///
/// Position angle $\mathrm{PA} \in [0, 2\pi)$ points East of North to the
/// redshifted major axis. Signed inclination $i \in [-\pi/2, \pi/2]$ encodes
/// both tilt and the near side: $i > 0$ puts the near side at
/// $\mathrm{PA} - 90^\circ$ (counterclockwise sky rotation), while $i < 0$ puts
/// the near side at $\mathrm{PA} + 90^\circ$ (clockwise sky rotation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiskOrientation {
    center: SkyOffset,
    pa: Angle,
    inc: Angle,
}

impl DiskOrientation {
    /// Constructs a validated disk orientation from signed inclination
    /// $i \in [-\pi/2, \pi/2]$, position angle `pa` (wrapped to $[0, 2\pi)$),
    /// and angular sky `center`.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidInclination`] if `inc` is non-finite or
    /// outside $[-\pi/2, \pi/2]$, [`KinemaError::InvalidPositionAngle`] if `pa`
    /// is non-finite, or [`KinemaError::InvalidCenter`] if `center` has a
    /// non-finite coordinate.
    pub fn new(inc: Angle, pa: Angle, center: SkyOffset) -> Result<Self, KinemaError> {
        let inc_rad = inc.as_rad();
        if !inc_rad.is_finite() || inc_rad.abs() > FRAC_PI_2 {
            return Err(KinemaError::InvalidInclination {
                inc_deg: inc.as_deg(),
            });
        }
        if !pa.is_finite() {
            return Err(KinemaError::InvalidPositionAngle {
                pa_deg: pa.as_deg(),
            });
        }
        if !center.dra.is_finite() || !center.ddec.is_finite() {
            return Err(KinemaError::InvalidCenter {
                dra_arcsec: center.dra.as_arcsec(),
                ddec_arcsec: center.ddec.as_arcsec(),
            });
        }
        Ok(Self {
            center,
            pa: wrap_angle_2pi(pa),
            inc,
        })
    }

    /// Constructs a validated disk orientation from an unsigned inclination
    /// $|i| \in [0, \pi/2]$ and explicit sky [`RotationSense`].
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidInclination`] if `inc_abs` is negative,
    /// exceeds $\pi/2$, or is non-finite, or propagates position-angle/center
    /// validation errors from [`Self::new`].
    pub fn from_abs_inc(
        inc_abs: Angle,
        sense: RotationSense,
        pa: Angle,
        center: SkyOffset,
    ) -> Result<Self, KinemaError> {
        let abs_rad = inc_abs.as_rad();
        if !abs_rad.is_finite() || abs_rad < 0.0 || abs_rad > FRAC_PI_2 {
            return Err(KinemaError::InvalidInclination {
                inc_deg: inc_abs.as_deg(),
            });
        }
        let signed = Angle::from_rad(sense.sign() * abs_rad);
        Self::new(signed, pa, center)
    }

    /// Angular offset of the disk center on the sky.
    #[must_use]
    pub const fn center(self) -> SkyOffset {
        self.center
    }

    /// Position angle $\mathrm{PA} \in [0, 2\pi)$ East of North to the
    /// redshifted major axis.
    #[must_use]
    pub const fn pa(self) -> Angle {
        self.pa
    }

    /// Signed inclination $i \in [-\pi/2, \pi/2]$.
    #[must_use]
    pub const fn inc(self) -> Angle {
        self.inc
    }

    /// Unsigned inclination $|i| \in [0, \pi/2]$.
    #[must_use]
    pub const fn inc_abs(self) -> Angle {
        self.inc.abs()
    }

    /// Sky-plane rotation sense implied by $\operatorname{sgn}(i)$, or `None`
    /// when the disk is exactly face-on ($i = 0$).
    #[must_use]
    pub fn rotation_sense(self) -> Option<RotationSense> {
        let inc_rad = self.inc.as_rad();
        if inc_rad > 0.0 {
            Some(RotationSense::CounterClockwise)
        } else if inc_rad < 0.0 {
            Some(RotationSense::Clockwise)
        } else {
            None
        }
    }

    /// Rotation sign $+1$ for $i > 0$, $-1$ for $i < 0$, and $0$ for $i = 0$.
    #[must_use]
    pub fn rotation_sign(self) -> f64 {
        self.rotation_sense().map_or(0.0, RotationSense::sign)
    }

    /// Position angle East of North in $[0, 2\pi)$ of the near minor axis, or
    /// `None` when face-on ($i = 0$).
    #[must_use]
    pub fn near_side_pa(self) -> Option<Angle> {
        let sign = self.rotation_sense()?.sign();
        Some(wrap_angle_2pi(Angle::from_rad(
            self.pa.as_rad() - sign * FRAC_PI_2,
        )))
    }

    /// Position angle East of North in $[0, 2\pi)$ of the far minor axis, or
    /// `None` when face-on ($i = 0$).
    #[must_use]
    pub fn far_side_pa(self) -> Option<Angle> {
        let sign = self.rotation_sense()?.sign();
        Some(wrap_angle_2pi(Angle::from_rad(
            self.pa.as_rad() + sign * FRAC_PI_2,
        )))
    }

    /// Converts an angular sky offset into disk-aligned physical sky
    /// coordinates $(x^{\prime}, y^{\prime})$ in $\mathrm{au}$ after subtracting
    /// [`Self::center`].
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidDistance`] if `distance_pc` is non-positive
    /// or non-finite.
    pub fn sky_offset_to_rotated_au(
        self,
        offset: SkyOffset,
        distance_pc: f64,
    ) -> Result<RotatedSkyAu, KinemaError> {
        let sky = offset
            .relative_to(self.center)
            .to_physical_au(distance_pc)?;
        Ok(sky.rotate_to_major_axis(self.pa))
    }

    /// Converts disk-aligned physical sky coordinates $(x^{\prime}, y^{\prime})$ in $\mathrm{au}$
    /// back into an angular sky offset including [`Self::center`].
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidDistance`] if `distance_pc` is non-positive
    /// or non-finite.
    pub fn rotated_au_to_sky_offset(
        self,
        rotated: RotatedSkyAu,
        distance_pc: f64,
    ) -> Result<SkyOffset, KinemaError> {
        let rel = SkyOffset::from_physical_au(rotated.to_sky_plane(self.pa), distance_pc)?;
        Ok(SkyOffset::new(
            rel.dra + self.center.dra,
            rel.ddec + self.center.ddec,
        ))
    }

    /// Rotates already-centered physical sky coordinates in $\mathrm{au}$
    /// (for example from a `scorpia` physical-`AU` cube) into $(x^{\prime}, y^{\prime})$.
    #[must_use]
    pub fn sky_plane_to_rotated(self, sky: SkyPlaneAu) -> RotatedSkyAu {
        sky.rotate_to_major_axis(self.pa)
    }

    /// Rotates disk-aligned $(x^{\prime}, y^{\prime})$ back to centered physical sky
    /// coordinates in $\mathrm{au}$.
    #[must_use]
    pub fn rotated_to_sky_plane(self, rotated: RotatedSkyAu) -> SkyPlaneAu {
        rotated.to_sky_plane(self.pa)
    }

    /// Projects a disk-frame cylindrical point $(R, \phi, z)$ onto the rotated
    /// sky plane: $x^{\prime} = R\cos\phi$, $y^{\prime} = R\sin\phi\cos i + z\sin i$.
    #[must_use]
    pub fn project_disk_point(self, coord: CylindricalCoord) -> RotatedSkyAu {
        let (sin_phi, cos_phi) = coord.phi.as_rad().sin_cos();
        let (sin_i, cos_i) = self.inc.as_rad().sin_cos();
        RotatedSkyAu {
            major_au: coord.r_au * cos_phi,
            minor_au: coord.r_au * sin_phi * cos_i + coord.z_au * sin_i,
        }
    }

    /// Line-of-sight coordinate $z_{\mathrm{away}} = R\sin\phi\sin i - z\cos i$
    /// in $\mathrm{au}$ (negative on the near side, positive on the far side).
    #[must_use]
    pub fn line_of_sight_depth_au(self, coord: CylindricalCoord) -> f64 {
        let (sin_i, cos_i) = self.inc.as_rad().sin_cos();
        coord.r_au * coord.phi.sin() * sin_i - coord.z_au * cos_i
    }
}

fn validate_distance_pc(distance_pc: f64) -> Result<(), KinemaError> {
    if !distance_pc.is_finite() || distance_pc <= 0.0 {
        return Err(KinemaError::InvalidDistance { distance_pc });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use spectre::beam::Angle;

    use super::{CylindricalCoord, DiskOrientation, RotatedSkyAu, SkyOffset, SkyPlaneAu};
    use super::{RotationSense, SurfaceSide};
    use super::{wrap_angle_2pi, wrap_angle_pi};
    use crate::error::KinemaError;

    const EPS: f64 = 1e-12;

    #[test]
    fn angle_wrapping_boundaries() {
        assert!((wrap_angle_2pi(Angle::from_deg(-30.0)).as_deg() - 330.0).abs() < EPS);
        assert!((wrap_angle_2pi(Angle::from_deg(360.0)).as_deg()).abs() < EPS);
        assert!((wrap_angle_2pi(Angle::from_rad(-1e-18)).as_rad()).abs() < EPS);

        assert!((wrap_angle_pi(Angle::from_rad(PI)).as_rad() - PI).abs() < EPS);
        assert!((wrap_angle_pi(Angle::from_rad(-PI)).as_rad() - PI).abs() < EPS);
        assert!((wrap_angle_pi(Angle::from_deg(270.0)).as_deg() + 90.0).abs() < EPS);
    }

    #[test]
    fn cardinal_position_angles_east_of_north() {
        let north = SkyOffset::from_arcsec(0.0, 1.0);
        let east = SkyOffset::from_arcsec(1.0, 0.0);
        let south = SkyOffset::from_arcsec(0.0, -1.0);
        let west = SkyOffset::from_arcsec(-1.0, 0.0);

        assert!((north.position_angle().as_deg() - 0.0).abs() < EPS);
        assert!((east.position_angle().as_deg() - 90.0).abs() < EPS);
        assert!((south.position_angle().as_deg() - 180.0).abs() < EPS);
        assert!((west.position_angle().as_deg() - 270.0).abs() < EPS);
    }

    #[test]
    fn sky_rotation_is_involutory_across_all_quadrants() {
        let pas_deg = [0.0, 37.5, 90.0, 142.0, 180.0, 235.0, 270.0, 318.25];
        let points = [
            SkyPlaneAu::new(12.3, 45.6),
            SkyPlaneAu::new(-20.0, 15.0),
            SkyPlaneAu::new(-8.5, -31.2),
            SkyPlaneAu::new(40.0, -11.0),
        ];

        for pa_deg in pas_deg {
            let pa = Angle::from_deg(pa_deg);
            for p in points {
                let rot = p.rotate_to_major_axis(pa);
                let back = rot.to_sky_plane(pa);
                assert!((back.east_au - p.east_au).abs() < EPS);
                assert!((back.north_au - p.north_au).abs() < EPS);
                assert!((rot.major_au.hypot(rot.minor_au) - p.radius_au()).abs() < EPS);
            }
        }
    }

    #[test]
    fn major_and_minor_axes_align_with_pa_and_pa_plus_90() {
        let pa = Angle::from_deg(35.0);
        let major_unit = RotatedSkyAu::new(10.0, 0.0).to_sky_plane(pa);
        let minor_unit = RotatedSkyAu::new(0.0, 10.0).to_sky_plane(pa);

        assert!((major_unit.position_angle().as_deg() - 35.0).abs() < EPS);
        assert!((minor_unit.position_angle().as_deg() - 125.0).abs() < EPS);
    }

    #[test]
    fn signed_inclination_encodes_near_far_sides_and_elevation_shift() {
        let pa = Angle::from_deg(0.0); // Redshifted major axis points North.
        let ccw = DiskOrientation::from_abs_inc(
            Angle::from_deg(45.0),
            RotationSense::CounterClockwise,
            pa,
            SkyOffset::ZERO,
        )
        .unwrap();
        let cw = DiskOrientation::from_abs_inc(
            Angle::from_deg(45.0),
            RotationSense::Clockwise,
            pa,
            SkyOffset::ZERO,
        )
        .unwrap();

        assert_eq!(ccw.rotation_sense(), Some(RotationSense::CounterClockwise));
        assert_eq!(cw.rotation_sense(), Some(RotationSense::Clockwise));
        assert!((ccw.near_side_pa().unwrap().as_deg() - 270.0).abs() < EPS);
        assert!((ccw.far_side_pa().unwrap().as_deg() - 90.0).abs() < EPS);
        assert!((cw.near_side_pa().unwrap().as_deg() - 90.0).abs() < EPS);
        assert!((cw.far_side_pa().unwrap().as_deg() - 270.0).abs() < EPS);

        // Point at phi = +90 deg (+y' = East for PA = 0) on the midplane:
        // far side for CCW (i > 0), near side for CW (i < 0).
        let plus_y = CylindricalCoord::new(100.0, Angle::from_deg(90.0), 0.0).unwrap();
        assert!(ccw.line_of_sight_depth_au(plus_y) > 0.0);
        assert!(cw.line_of_sight_depth_au(plus_y) < 0.0);

        // Elevated upper surface (z > 0) at phi = 0 shifts toward the far side
        // (+y' for i > 0, -y' for i < 0) and sits closer to the observer (z_away < 0).
        let upper = CylindricalCoord::new(100.0, Angle::from_deg(0.0), 20.0).unwrap();
        let proj_pos = ccw.project_disk_point(upper);
        let proj_neg = cw.project_disk_point(upper);
        assert!((proj_pos.major_au - 100.0).abs() < EPS);
        assert!(proj_pos.minor_au > 0.0);
        assert!(proj_neg.minor_au < 0.0);
        assert!((proj_pos.minor_au + proj_neg.minor_au).abs() < EPS);
        assert!(ccw.line_of_sight_depth_au(upper) < 0.0);
        assert!(cw.line_of_sight_depth_au(upper) < 0.0);

        // Lower surface (z < 0) shifts in the opposite direction and sits farther away.
        let lower = CylindricalCoord::new(100.0, Angle::from_deg(0.0), -20.0).unwrap();
        assert!((ccw.project_disk_point(lower).minor_au + proj_pos.minor_au).abs() < EPS);
        assert!(ccw.line_of_sight_depth_au(lower) > 0.0);
        assert!((SurfaceSide::Upper.sign() - 1.0).abs() < EPS);
        assert!((SurfaceSide::Lower.sign() + 1.0).abs() < EPS);
    }

    #[test]
    fn face_on_orientation_has_no_rotation_sense_or_near_far_side() {
        let face_on =
            DiskOrientation::new(Angle::from_deg(0.0), Angle::from_deg(40.0), SkyOffset::ZERO)
                .unwrap();
        assert_eq!(face_on.rotation_sense(), None);
        assert!((face_on.rotation_sign()).abs() < EPS);
        assert_eq!(face_on.near_side_pa(), None);
        assert_eq!(face_on.far_side_pa(), None);
    }

    #[test]
    fn angular_and_physical_sky_round_trip() {
        let center = SkyOffset::from_arcsec(0.15, -0.25);
        let orient =
            DiskOrientation::new(Angle::from_deg(-38.0), Angle::from_deg(127.0), center).unwrap();
        let target = SkyOffset::from_arcsec(-0.6, 0.8);
        let dist_pc = 140.0;

        let rot = orient.sky_offset_to_rotated_au(target, dist_pc).unwrap();
        let back = orient.rotated_au_to_sky_offset(rot, dist_pc).unwrap();
        assert!((back.dra.as_arcsec() - target.dra.as_arcsec()).abs() < EPS);
        assert!((back.ddec.as_arcsec() - target.ddec.as_arcsec()).abs() < EPS);
    }

    #[test]
    fn cylindrical_cartesian_round_trip() {
        let c = CylindricalCoord::new(75.0, Angle::from_deg(-135.0), 12.5).unwrap();
        let (x, y, z) = c.to_cartesian_au();
        let back = CylindricalCoord::from_cartesian_au(x, y, z);
        assert!((back.r_au - c.r_au).abs() < EPS);
        assert!((back.phi.as_rad() - c.phi.as_rad()).abs() < EPS);
        assert!((back.z_au - c.z_au).abs() < EPS);
        assert!((c.spherical_radius_au() - 75.0_f64.hypot(12.5)).abs() < EPS);
    }

    #[test]
    fn alternate_convention_identities_hold() {
        let r = 80.0;
        let z = 14.0;
        let phi_k = Angle::from_deg(53.0);
        let pa_k = Angle::from_deg(140.0);
        let inc_k = Angle::from_deg(42.0);
        let orient = DiskOrientation::new(inc_k, pa_k, SkyOffset::ZERO).unwrap();

        let coord = CylindricalCoord::new(r, phi_k, z).unwrap();
        let rot_k = orient.project_disk_point(coord);
        let sky_k = orient.rotated_to_sky_plane(rot_k);

        // Negated inclination sign: y_rot = R sin(phi) cos(i') - z sin(i').
        let i_neg = -inc_k.as_rad();
        let y_neg = r * phi_k.sin() * i_neg.cos() - z * i_neg.sin();
        assert!((y_neg - rot_k.minor_au).abs() < EPS);

        // West-positive x_sky with PA' = PA + pi/2, i' = -i, phi' = phi.
        let pa_west_a = pa_k.as_rad() + FRAC_PI_2;
        let i_west_a = -inc_k.as_rad();
        let x_pro_a = r * phi_k.cos();
        let y_pro_a = r * phi_k.sin() * i_west_a.cos() - z * i_west_a.sin();
        let x_sky_a = x_pro_a * pa_west_a.cos() - y_pro_a * pa_west_a.sin();
        let y_sky_a = x_pro_a * pa_west_a.sin() + y_pro_a * pa_west_a.cos();
        assert!((x_sky_a + sky_k.east_au).abs() < EPS);
        assert!((y_sky_a - sky_k.north_au).abs() < EPS);

        // West-positive x_sky with PA' = PA - pi/2, i' = +i, phi' = phi + pi.
        let pa_west_b = pa_k.as_rad() - FRAC_PI_2;
        let i_west_b = inc_k.as_rad();
        let phi_west_b = phi_k.as_rad() + PI;
        let x_pro_b = r * phi_west_b.cos();
        let y_pro_b = r * phi_west_b.sin() * i_west_b.cos() - z * i_west_b.sin();
        let x_sky_b = x_pro_b * pa_west_b.cos() - y_pro_b * pa_west_b.sin();
        let y_sky_b = x_pro_b * pa_west_b.sin() + y_pro_b * pa_west_b.cos();
        assert!((x_sky_b + sky_k.east_au).abs() < EPS);
        assert!((y_sky_b - sky_k.north_au).abs() < EPS);

        // Extended inclination i' in (pi/2, pi): i' = pi - i, phi' = -phi.
        let i_ext = PI - inc_k.as_rad();
        let phi_ext = -phi_k.as_rad();
        let y_ext = r * phi_ext.cos();
        let x_ext = r * phi_ext.sin() * i_ext.cos() + z * i_ext.sin();
        assert!((y_ext - rot_k.major_au).abs() < EPS);
        assert!((x_ext - rot_k.minor_au).abs() < EPS);
        assert!((TAU - 2.0 * PI).abs() < EPS);
    }

    #[test]
    fn validation_rejects_out_of_range_and_non_finite_inputs() {
        assert!(matches!(
            DiskOrientation::new(Angle::from_deg(91.0), Angle::from_deg(0.0), SkyOffset::ZERO),
            Err(KinemaError::InvalidInclination { .. })
        ));
        assert!(matches!(
            DiskOrientation::new(
                Angle::from_deg(f64::NAN),
                Angle::from_deg(0.0),
                SkyOffset::ZERO
            ),
            Err(KinemaError::InvalidInclination { .. })
        ));
        assert!(matches!(
            DiskOrientation::from_abs_inc(
                Angle::from_deg(-10.0),
                RotationSense::CounterClockwise,
                Angle::from_deg(0.0),
                SkyOffset::ZERO,
            ),
            Err(KinemaError::InvalidInclination { .. })
        ));
        assert!(matches!(
            DiskOrientation::new(
                Angle::from_deg(30.0),
                Angle::from_deg(f64::INFINITY),
                SkyOffset::ZERO
            ),
            Err(KinemaError::InvalidPositionAngle { .. })
        ));
        assert!(matches!(
            SkyOffset::ZERO.to_physical_au(0.0),
            Err(KinemaError::InvalidDistance { .. })
        ));
        assert!(matches!(
            CylindricalCoord::new(-1.0, Angle::from_deg(0.0), 0.0),
            Err(KinemaError::InvalidRadius { .. })
        ));
    }
}
