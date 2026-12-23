//! Forward sky projection and inverse ray--surface intersection for elevated
//! and radially warped protoplanetary disks.
//!
//! # Axisymmetric ray intersection
//!
//! For an axisymmetric disk with signed inclination $i \in [-\pi/2, \pi/2]$,
//! position angle $\mathrm{PA}$, and emitting surface $z_{\mathrm{side}}(R)$,
//! parameterizing the observer line of sight by line-of-sight depth
//! $s \equiv z_{\mathrm{away}}$ gives
//!
//! $$x_d(s) = x^{\prime}, \qquad y_d(s) = y^{\prime}\cos i + s\sin i, \qquad z_d(s) = y^{\prime}\sin i - s\cos i,$$
//!
//! with cylindrical radius $R(s) = \sqrt{(x^{\prime})^2 + y_d(s)^2}$. Every
//! intersection with the surface solves the scalar equation
//!
//! $$F(s) = \left(y^{\prime}\sin i - s\cos i\right) - z_{\mathrm{side}}\bigl(R(s)\bigr) = 0$$
//!
//! over the compact interval $R(s) \le R_{\max}$, remaining non-singular all
//! the way to exact edge-on inclination ($\lvert i \rvert = \pi/2$). Roots are
//! ordered by ascending `depth_au` ($s$), so the first root is always the
//! observer-facing intersection closest to the telescope.
//!
//! # Radially warped ray intersection
//!
//! For a radially warped disk with orientation $(i(R), \mathrm{PA}(R))$ and
//! emitting surface $z_{\mathrm{side}}(R)$, eliminating the azimuth $\phi$
//! yields the exact radial equation
//!
//! $$H(R) = \left[x^{\prime}(R)^2 - R^2\right]\cos^2 i(R) + \left[y^{\prime}(R) - z_{\mathrm{side}}(R)\sin i(R)\right]^2 = 0$$
//!
//! over $R \in [0, R_{\max}]$, where $(x^{\prime}(R), y^{\prime}(R))$ is the
//! centered sky position rotated by $\mathrm{PA}(R)$. All roots (including
//! folded-warp multiple crossings and grazing tangencies) are converted back to
//! $(R, \phi, z)$ and sorted front-to-back by `depth_au`.

use std::f64::consts::FRAC_PI_2;

use spectre::beam::Angle;

use crate::error::KinemaError;
use crate::geometry::coords::SurfaceSide;
use crate::geometry::coords::{
    CylindricalCoord, DiskOrientation, RotatedSkyAu, SkyOffset, SkyPlaneAu,
};
use crate::geometry::coords::{wrap_angle_2pi, wrap_angle_pi};
use crate::geometry::surface::Surface;
use crate::geometry::surface::SurfacePair;
use crate::geometry::surface::{EmittingSurface, TabulatedKind};
use crate::geometry::surface::{eval_tabulated_cell, tabulated_coeffs};

/// Threshold below which $|\sin i|$ is treated as exactly face-on.
const FACE_ON_SIN_TOL: f64 = 1e-14;

/// Threshold below which $\cos i$ is treated as exactly edge-on.
const EDGE_ON_COS_TOL: f64 = 1e-12;

/// Number of sub-intervals per half-chord for axisymmetric ray bracketing.
const AXISYMMETRIC_HALF_PANELS: usize = 48;

/// Number of radial sub-intervals for warped disk root bracketing.
const WARPED_RADIAL_PANELS: usize = 128;

/// Golden-section contraction ratio $(3 - \sqrt{5}) / 2$ for Brent minimization.
const GOLDEN_RATIO_COMPLEMENT: f64 = 0.381_966_011_250_105_1;

/// Maximum iterations for scalar root polishing and minimization.
const MAX_SOLVER_ITERS: usize = 80;

/// Single intersection of an observer line of sight with a disk emitting surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayIntersection {
    /// Disk-frame cylindrical coordinates $(R, \phi, z)$ in $\mathrm{au}$ and
    /// [`Angle`] with $\phi \in (-\pi, \pi]$.
    pub coord: CylindricalCoord,
    /// Line-of-sight coordinate $z_{\mathrm{away}}$ in $\mathrm{au}$ (smaller
    /// or more negative values lie closer to the observer).
    pub depth_au: f64,
    /// Which emitting surface (`Upper` or `Lower`) the ray intersected.
    pub side: SurfaceSide,
    /// Local signed inclination $i(R) \in [-\pi/2, \pi/2]$ at the intersection
    /// radius.
    pub inc: Angle,
    /// Local position angle $\mathrm{PA}(R) \in [0, 2\pi)$ East of North at the
    /// intersection radius.
    pub pa: Angle,
}

/// Any 3D disk geometry that maps centered sky-plane coordinates onto
/// emitting-surface intersections.
///
/// Implemented for axisymmetric [`DiskGeometry`], radially warped
/// [`WarpedDiskGeometry`], and references to any implementor so downstream
/// grid deprojection, masking, profile extraction, and forward-modeling
/// routines remain geometry-agnostic.
pub trait SkyDeprojection {
    /// Angular sky center of the disk.
    #[must_use]
    fn center(&self) -> SkyOffset;

    /// Outer radial bound $R_{\max}$ in $\mathrm{au}$.
    #[must_use]
    fn r_max_au(&self) -> f64;

    /// Front-most (observer-visible) intersection on `side` for centered
    /// physical sky position `sky`, or `None` if the line of sight misses the
    /// disk.
    #[must_use]
    fn deproject_sky(&self, sky: SkyPlaneAu, side: SurfaceSide) -> Option<RayIntersection>;

    /// Front-most intersection across both upper and lower emitting surfaces
    /// at centered physical sky position `sky`.
    #[must_use]
    fn visible_intersection_sky(&self, sky: SkyPlaneAu) -> Option<RayIntersection>;
}

impl<G: SkyDeprojection + ?Sized> SkyDeprojection for &G {
    fn center(&self) -> SkyOffset {
        (**self).center()
    }

    fn r_max_au(&self) -> f64 {
        (**self).r_max_au()
    }

    fn deproject_sky(&self, sky: SkyPlaneAu, side: SurfaceSide) -> Option<RayIntersection> {
        (**self).deproject_sky(sky, side)
    }

    fn visible_intersection_sky(&self, sky: SkyPlaneAu) -> Option<RayIntersection> {
        (**self).visible_intersection_sky(sky)
    }
}

/// Radial orientation profile $(i(R), \mathrm{PA}(R))$ of a warped disk.
///
/// Implement this trait to couple parametric warps, hydrodynamic warp profiles,
/// or spline warps into [`WarpedDiskGeometry`].
pub trait WarpProfile {
    /// Evaluates the local signed inclination $i(R) \in [-\pi/2, \pi/2]$ and
    /// position angle $\mathrm{PA}(R)$ East of North at cylindrical radius
    /// `r_au` ($\mathrm{au}$).
    #[must_use]
    fn inc_and_pa(&self, r_au: f64) -> (Angle, Angle);

    /// Evaluates the local signed inclination $i(R)$ at `r_au` ($\mathrm{au}$).
    #[must_use]
    fn inclination(&self, r_au: f64) -> Angle {
        self.inc_and_pa(r_au).0
    }

    /// Evaluates the local position angle $\mathrm{PA}(R)$ at `r_au` ($\mathrm{au}$).
    #[must_use]
    fn position_angle(&self, r_au: f64) -> Angle {
        self.inc_and_pa(r_au).1
    }
}

impl<W: WarpProfile + ?Sized> WarpProfile for &W {
    fn inc_and_pa(&self, r_au: f64) -> (Angle, Angle) {
        (**self).inc_and_pa(r_au)
    }
}

impl WarpProfile for DiskOrientation {
    fn inc_and_pa(&self, _r_au: f64) -> (Angle, Angle) {
        (self.inc(), self.pa())
    }
}

/// Non-parametric radial warp profile $(i(R), \mathrm{PA}(R))$ interpolated
/// from strictly ascending radial knots in $\mathrm{au}$.
///
/// Position angles are continuously unwrapped across the $0 / 2\pi$ branch cut
/// before building the interpolation coefficients so warps crossing North
/// interpolate smoothly. Radii outside $[r_{\min}, r_{\max}]$ clamp to the
/// nearest endpoint orientation.
#[derive(Clone, Debug, PartialEq)]
pub struct TabulatedWarp {
    r_au: Vec<f64>,
    inc_rad: Vec<f64>,
    pa_unwrapped_rad: Vec<f64>,
    inc_coeffs: Vec<f64>,
    pa_coeffs: Vec<f64>,
    kind: TabulatedKind,
}

impl TabulatedWarp {
    /// Constructs a validated tabulated radial warp profile.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidGeometry`] if fewer than two knots are
    /// provided, if the knot slices differ in length, if radii are negative or
    /// not strictly ascending, or if any value is non-finite. Returns
    /// [`KinemaError::InvalidInclination`] if any inclination lies outside
    /// $[-\pi/2, \pi/2]$ or is non-finite, and
    /// [`KinemaError::InvalidPositionAngle`] if any position angle is
    /// non-finite.
    pub fn new(
        r_au: Vec<f64>,
        inc: &[Angle],
        pa: &[Angle],
        kind: TabulatedKind,
    ) -> Result<Self, KinemaError> {
        let count = r_au.len();
        if count < 2 {
            return Err(KinemaError::InvalidGeometry(
                "tabulated warp requires at least two radial knots",
            ));
        }
        if count != inc.len() || count != pa.len() {
            return Err(KinemaError::InvalidGeometry(
                "tabulated warp r_au, inc, and pa must have equal length",
            ));
        }
        if !r_au[0].is_finite() || r_au[0] < 0.0 {
            return Err(KinemaError::InvalidGeometry(
                "tabulated warp radii must be nonnegative and finite",
            ));
        }
        for k in 1..count {
            if !r_au[k].is_finite() || r_au[k] <= r_au[k - 1] {
                return Err(KinemaError::InvalidGeometry(
                    "tabulated warp radii must be finite and strictly ascending",
                ));
            }
        }

        let mut inc_rad = Vec::with_capacity(count);
        for &angle in inc {
            let rad = angle.as_rad();
            if !rad.is_finite() || rad.abs() > FRAC_PI_2 {
                return Err(KinemaError::InvalidInclination {
                    inc_deg: angle.as_deg(),
                });
            }
            inc_rad.push(rad);
        }

        let mut pa_unwrapped_rad = Vec::with_capacity(count);
        for (k, &angle) in pa.iter().enumerate() {
            if !angle.is_finite() {
                return Err(KinemaError::InvalidPositionAngle {
                    pa_deg: angle.as_deg(),
                });
            }
            if k == 0 {
                pa_unwrapped_rad.push(wrap_angle_2pi(angle).as_rad());
            } else {
                let prev = pa_unwrapped_rad[k - 1];
                let delta = wrap_angle_pi(Angle::from_rad(angle.as_rad() - prev)).as_rad();
                pa_unwrapped_rad.push(prev + delta);
            }
        }

        let inc_coeffs = tabulated_coeffs(&r_au, &inc_rad, kind);
        let pa_coeffs = tabulated_coeffs(&r_au, &pa_unwrapped_rad, kind);

        Ok(Self {
            r_au,
            inc_rad,
            pa_unwrapped_rad,
            inc_coeffs,
            pa_coeffs,
            kind,
        })
    }

    /// Radial knots in $\mathrm{au}$.
    #[must_use]
    pub fn r_au(&self) -> &[f64] {
        &self.r_au
    }

    /// Interpolation kernel used for both $i(R)$ and $\mathrm{PA}(R)$.
    #[must_use]
    pub const fn kind(&self) -> TabulatedKind {
        self.kind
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
}

impl WarpProfile for TabulatedWarp {
    fn inc_and_pa(&self, r_au: f64) -> (Angle, Angle) {
        let last = self.r_au.len() - 1;
        if r_au <= self.r_au[0] {
            return (
                Angle::from_rad(self.inc_rad[0]),
                wrap_angle_2pi(Angle::from_rad(self.pa_unwrapped_rad[0])),
            );
        }
        if r_au >= self.r_au[last] {
            return (
                Angle::from_rad(self.inc_rad[last]),
                wrap_angle_2pi(Angle::from_rad(self.pa_unwrapped_rad[last])),
            );
        }
        let cell = self
            .r_au
            .partition_point(|&rk| rk <= r_au)
            .saturating_sub(1)
            .min(last - 1);
        let (inc_val, _) = eval_tabulated_cell(
            &self.r_au,
            &self.inc_rad,
            &self.inc_coeffs,
            self.kind,
            cell,
            r_au,
        );
        let (pa_val, _) = eval_tabulated_cell(
            &self.r_au,
            &self.pa_unwrapped_rad,
            &self.pa_coeffs,
            self.kind,
            cell,
            r_au,
        );
        (
            Angle::from_rad(inc_val.clamp(-FRAC_PI_2, FRAC_PI_2)),
            wrap_angle_2pi(Angle::from_rad(pa_val)),
        )
    }
}

/// Axisymmetric protoplanetary disk geometry pairing a [`DiskOrientation`],
/// upper/lower emitting surfaces [`SurfacePair`], and an outer disk radius
/// bound $R_{\max}$ in $\mathrm{au}$.
#[derive(Clone, Debug, PartialEq)]
pub struct DiskGeometry<S = EmittingSurface> {
    orientation: DiskOrientation,
    surfaces: SurfacePair<S>,
    r_max_au: f64,
}

impl DiskGeometry<EmittingSurface> {
    /// Constructs a flat midplane disk ($z = 0$) bounded at `r_max_au` ($\mathrm{au}$).
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidGeometry`] if `r_max_au` is non-positive
    /// or non-finite.
    pub fn flat(orientation: DiskOrientation, r_max_au: f64) -> Result<Self, KinemaError> {
        Self::new(
            orientation,
            SurfacePair::symmetric(EmittingSurface::flat()),
            r_max_au,
        )
    }
}

impl<S: Surface> DiskGeometry<S> {
    /// Constructs a validated axisymmetric disk geometry.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidGeometry`] if `r_max_au` is non-positive
    /// or non-finite.
    pub fn new(
        orientation: DiskOrientation,
        surfaces: SurfacePair<S>,
        r_max_au: f64,
    ) -> Result<Self, KinemaError> {
        validate_r_max_au(r_max_au)?;
        Ok(Self {
            orientation,
            surfaces,
            r_max_au,
        })
    }

    /// Disk orientation on the sky.
    #[must_use]
    pub const fn orientation(&self) -> DiskOrientation {
        self.orientation
    }

    /// Paired upper and lower emitting surfaces.
    #[must_use]
    pub const fn surfaces(&self) -> &SurfacePair<S> {
        &self.surfaces
    }

    /// Outer radial bound $R_{\max}$ in $\mathrm{au}$.
    #[must_use]
    pub const fn r_max_au(&self) -> f64 {
        self.r_max_au
    }

    /// Builds the disk-frame cylindrical coordinate $(R, \phi, z_{\mathrm{side}}(R))$
    /// on `side`.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidRadius`] if `r_au` is negative or non-finite.
    pub fn surface_coord(
        &self,
        r_au: f64,
        phi: Angle,
        side: SurfaceSide,
    ) -> Result<CylindricalCoord, KinemaError> {
        CylindricalCoord::new(
            r_au,
            wrap_angle_pi(phi),
            self.surfaces.height_au(r_au, side),
        )
    }

    /// Forward-projects a surface point $(R, \phi)$ on `side` into centered
    /// physical sky coordinates $(\Delta x_{\mathrm{E}}, \Delta y_{\mathrm{N}})$
    /// in $\mathrm{au}$.
    #[must_use]
    pub fn project_sky(&self, r_au: f64, phi: Angle, side: SurfaceSide) -> SkyPlaneAu {
        let coord = CylindricalCoord {
            r_au,
            phi,
            z_au: self.surfaces.height_au(r_au, side),
        };
        let rotated = self.orientation.project_disk_point(coord);
        self.orientation.rotated_to_sky_plane(rotated)
    }

    /// Forward-projects a surface point $(R, \phi)$ on `side` into an angular
    /// sky offset $(\Delta\alpha, \Delta\delta)$ including the disk center.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidDistance`] if `distance_pc` is
    /// non-positive or non-finite.
    pub fn project_offset(
        &self,
        r_au: f64,
        phi: Angle,
        side: SurfaceSide,
        distance_pc: f64,
    ) -> Result<SkyOffset, KinemaError> {
        let coord = CylindricalCoord {
            r_au,
            phi,
            z_au: self.surfaces.height_au(r_au, side),
        };
        let rotated = self.orientation.project_disk_point(coord);
        self.orientation
            .rotated_au_to_sky_offset(rotated, distance_pc)
    }

    /// Computes all intersections with `side` along the observer line of sight
    /// at centered physical sky position `sky`, bounded to $R \le R_{\max}$ and
    /// sorted front-to-back (ascending `depth_au`).
    #[must_use]
    pub fn intersections_sky(&self, sky: SkyPlaneAu, side: SurfaceSide) -> Vec<RayIntersection> {
        let rotated = self.orientation.sky_plane_to_rotated(sky);
        self.intersections_rotated(rotated, side)
    }

    /// Returns the front-most (observer-visible) intersection on `side` for
    /// centered physical sky position `sky`, or `None` if the line of sight
    /// misses the disk ($R > R_{\max}$).
    #[must_use]
    pub fn deproject_sky(&self, sky: SkyPlaneAu, side: SurfaceSide) -> Option<RayIntersection> {
        self.intersections_sky(sky, side).into_iter().next()
    }

    /// Returns the front-most (observer-visible) intersection on `side` for
    /// angular sky offset `offset` at distance `distance_pc` ($\mathrm{pc}$).
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidDistance`] if `distance_pc` is
    /// non-positive or non-finite.
    pub fn deproject_offset(
        &self,
        offset: SkyOffset,
        distance_pc: f64,
        side: SurfaceSide,
    ) -> Result<Option<RayIntersection>, KinemaError> {
        let rotated = self
            .orientation
            .sky_offset_to_rotated_au(offset, distance_pc)?;
        Ok(self.intersections_rotated(rotated, side).into_iter().next())
    }

    /// Compares upper and lower emitting surfaces at centered sky position `sky`
    /// and returns whichever intersection sits closest to the observer
    /// (smallest `depth_au`).
    #[must_use]
    pub fn visible_intersection_sky(&self, sky: SkyPlaneAu) -> Option<RayIntersection> {
        let rotated = self.orientation.sky_plane_to_rotated(sky);
        let upper = self
            .intersections_rotated(rotated, SurfaceSide::Upper)
            .into_iter()
            .next();
        let lower = self
            .intersections_rotated(rotated, SurfaceSide::Lower)
            .into_iter()
            .next();
        pick_frontmost(upper, lower)
    }

    /// Compares upper and lower emitting surfaces at angular sky offset `offset`
    /// and returns whichever intersection sits closest to the observer.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidDistance`] if `distance_pc` is
    /// non-positive or non-finite.
    pub fn visible_intersection_offset(
        &self,
        offset: SkyOffset,
        distance_pc: f64,
    ) -> Result<Option<RayIntersection>, KinemaError> {
        let rotated = self
            .orientation
            .sky_offset_to_rotated_au(offset, distance_pc)?;
        let upper = self
            .intersections_rotated(rotated, SurfaceSide::Upper)
            .into_iter()
            .next();
        let lower = self
            .intersections_rotated(rotated, SurfaceSide::Lower)
            .into_iter()
            .next();
        Ok(pick_frontmost(upper, lower))
    }

    fn intersections_rotated(
        &self,
        rotated: RotatedSkyAu,
        side: SurfaceSide,
    ) -> Vec<RayIntersection> {
        let x_maj = rotated.major_au;
        let y_min = rotated.minor_au;
        if !x_maj.is_finite() || !y_min.is_finite() {
            return Vec::new();
        }

        let inc = self.orientation.inc();
        let pa = self.orientation.pa();
        let (sin_i, cos_i) = inc.as_rad().sin_cos();

        if sin_i.abs() <= FACE_ON_SIN_TOL {
            let radius = x_maj.hypot(y_min);
            if radius > self.r_max_au * (1.0 + 1e-12) {
                return Vec::new();
            }
            let r_clamped = radius.min(self.r_max_au);
            let z_au = self.surfaces.height_au(r_clamped, side);
            let phi = if r_clamped == 0.0 {
                Angle::from_rad(0.0)
            } else {
                wrap_angle_pi(Angle::from_rad(y_min.atan2(x_maj)))
            };
            return vec![RayIntersection {
                coord: CylindricalCoord {
                    r_au: r_clamped,
                    phi,
                    z_au,
                },
                depth_au: -z_au,
                side,
                inc,
                pa,
            }];
        }

        let r_max_sq = self.r_max_au * self.r_max_au;
        let x_sq = x_maj * x_maj;
        let scale = self.r_max_au.max(1.0);
        if x_sq > r_max_sq * (1.0 + 1e-12) {
            return Vec::new();
        }
        let y_max = (r_max_sq - x_sq).max(0.0).sqrt();
        let s_center = -(y_min * cos_i) / sin_i;
        let half_span = y_max / sin_i.abs();
        let s_lo = s_center - half_span;
        let s_hi = s_center + half_span;

        let eval = |s: f64| self.eval_ray_surface(rotated, s, sin_i, cos_i, side);

        let root_tol = 1e-12 * scale;
        let grazing_tol = 1e-9 * scale;
        let dedup_tol = 1e-7 * scale;

        if half_span <= root_tol {
            let (f_val, _) = eval(s_center);
            if f_val.abs() <= grazing_tol {
                return vec![self.build_axisymmetric_hit(rotated, s_center, sin_i, cos_i, side)];
            }
            return Vec::new();
        }

        // Handle rays lying completely inside an edge-on flat midplane.
        let (f_lo, _) = eval(s_lo);
        let (f_center, _) = eval(s_center);
        let (f_hi, _) = eval(s_hi);
        if f_lo.abs() <= root_tol && f_center.abs() <= root_tol && f_hi.abs() <= root_tol {
            return vec![self.build_axisymmetric_hit(rotated, s_lo, sin_i, cos_i, side)];
        }

        let knots = build_symmetric_knots(s_lo, s_center, s_hi, AXISYMMETRIC_HALF_PANELS);
        let candidate_s = collect_axisymmetric_candidates(&knots, root_tol, grazing_tol, &eval);

        // Filter, sort front-to-back, and deduplicate roots.
        let mut verified: Vec<(f64, f64)> = candidate_s
            .into_iter()
            .filter_map(|s| {
                let s_clamped = s.clamp(s_lo, s_hi);
                let residual = eval(s_clamped).0.abs();
                (residual <= 1e-8 * scale).then_some((s_clamped, residual))
            })
            .collect();

        verified.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut merged: Vec<(f64, f64)> = Vec::with_capacity(verified.len());
        for (s_val, res) in verified {
            if let Some(last) = merged.last_mut()
                && (s_val - last.0).abs() <= dedup_tol
            {
                if res < last.1 {
                    *last = (s_val, res);
                }
                continue;
            }
            merged.push((s_val, res));
        }

        merged
            .into_iter()
            .map(|(s_val, _)| self.build_axisymmetric_hit(rotated, s_val, sin_i, cos_i, side))
            .collect()
    }

    fn eval_ray_surface(
        &self,
        rotated: RotatedSkyAu,
        s_au: f64,
        sin_i: f64,
        cos_i: f64,
        side: SurfaceSide,
    ) -> (f64, f64) {
        let y_disk = rotated.minor_au * cos_i + s_au * sin_i;
        let z_disk = rotated.minor_au * sin_i - s_au * cos_i;
        let radius = rotated.major_au.hypot(y_disk);
        let (z_surf, dz_dr) = self.surfaces.height_and_slope(radius, side);
        let f_val = z_disk - z_surf;
        let df_ds = if radius > 1e-15 && dz_dr.is_finite() {
            -cos_i - dz_dr * (y_disk * sin_i / radius)
        } else {
            f64::NAN
        };
        (f_val, df_ds)
    }

    fn build_axisymmetric_hit(
        &self,
        rotated: RotatedSkyAu,
        s_au: f64,
        sin_i: f64,
        cos_i: f64,
        side: SurfaceSide,
    ) -> RayIntersection {
        let x_disk = rotated.major_au;
        let y_disk = rotated.minor_au * cos_i + s_au * sin_i;
        let r_au = x_disk.hypot(y_disk).min(self.r_max_au);
        let phi = if r_au == 0.0 {
            Angle::from_rad(0.0)
        } else {
            wrap_angle_pi(Angle::from_rad(y_disk.atan2(x_disk)))
        };
        let z_au = self.surfaces.height_au(r_au, side);
        RayIntersection {
            coord: CylindricalCoord { r_au, phi, z_au },
            depth_au: s_au,
            side,
            inc: self.orientation.inc(),
            pa: self.orientation.pa(),
        }
    }
}

impl<S: Surface> SkyDeprojection for DiskGeometry<S> {
    fn center(&self) -> SkyOffset {
        self.orientation.center()
    }

    fn r_max_au(&self) -> f64 {
        self.r_max_au
    }

    fn deproject_sky(&self, sky: SkyPlaneAu, side: SurfaceSide) -> Option<RayIntersection> {
        Self::deproject_sky(self, sky, side)
    }

    fn visible_intersection_sky(&self, sky: SkyPlaneAu) -> Option<RayIntersection> {
        Self::visible_intersection_sky(self, sky)
    }
}

/// Radially warped protoplanetary disk geometry pairing a sky center, a
/// [`WarpProfile`] $(i(R), \mathrm{PA}(R))$, upper/lower emitting surfaces
/// [`SurfacePair`], and an outer disk radius bound $R_{\max}$ in $\mathrm{au}$.
#[derive(Clone, Debug, PartialEq)]
pub struct WarpedDiskGeometry<W, S = EmittingSurface> {
    center: SkyOffset,
    warp: W,
    surfaces: SurfacePair<S>,
    r_max_au: f64,
}

impl<W: WarpProfile, S: Surface> WarpedDiskGeometry<W, S> {
    /// Constructs a validated radially warped disk geometry.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidCenter`] if `center` has a non-finite
    /// coordinate, or [`KinemaError::InvalidGeometry`] if `r_max_au` is
    /// non-positive or non-finite.
    pub fn new(
        center: SkyOffset,
        warp: W,
        surfaces: SurfacePair<S>,
        r_max_au: f64,
    ) -> Result<Self, KinemaError> {
        if !center.dra.is_finite() || !center.ddec.is_finite() {
            return Err(KinemaError::InvalidCenter {
                dra_arcsec: center.dra.as_arcsec(),
                ddec_arcsec: center.ddec.as_arcsec(),
            });
        }
        validate_r_max_au(r_max_au)?;
        Ok(Self {
            center,
            warp,
            surfaces,
            r_max_au,
        })
    }

    /// Angular sky center of the warped disk.
    #[must_use]
    pub const fn center(&self) -> SkyOffset {
        self.center
    }

    /// Radial warp profile $(i(R), \mathrm{PA}(R))$.
    #[must_use]
    pub const fn warp(&self) -> &W {
        &self.warp
    }

    /// Paired upper and lower emitting surfaces.
    #[must_use]
    pub const fn surfaces(&self) -> &SurfacePair<S> {
        &self.surfaces
    }

    /// Outer radial bound $R_{\max}$ in $\mathrm{au}$.
    #[must_use]
    pub const fn r_max_au(&self) -> f64 {
        self.r_max_au
    }

    /// Builds the disk-frame cylindrical coordinate $(R, \phi, z_{\mathrm{side}}(R))$
    /// on `side`.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidRadius`] if `r_au` is negative or non-finite.
    pub fn surface_coord(
        &self,
        r_au: f64,
        phi: Angle,
        side: SurfaceSide,
    ) -> Result<CylindricalCoord, KinemaError> {
        CylindricalCoord::new(
            r_au,
            wrap_angle_pi(phi),
            self.surfaces.height_au(r_au, side),
        )
    }

    /// Forward-projects a surface point $(R, \phi)$ on `side` into centered
    /// physical sky coordinates $(\Delta x_{\mathrm{E}}, \Delta y_{\mathrm{N}})$
    /// in $\mathrm{au}$.
    #[must_use]
    pub fn project_sky(&self, r_au: f64, phi: Angle, side: SurfaceSide) -> SkyPlaneAu {
        let (inc, pa) = self.warp.inc_and_pa(r_au);
        let z_au = self.surfaces.height_au(r_au, side);
        project_point_with_orientation(r_au, phi, z_au, inc, pa)
    }

    /// Forward-projects a surface point $(R, \phi)$ on `side` into an angular
    /// sky offset $(\Delta\alpha, \Delta\delta)$ including [`Self::center`].
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidDistance`] if `distance_pc` is
    /// non-positive or non-finite.
    pub fn project_offset(
        &self,
        r_au: f64,
        phi: Angle,
        side: SurfaceSide,
        distance_pc: f64,
    ) -> Result<SkyOffset, KinemaError> {
        let sky = self.project_sky(r_au, phi, side);
        let rel = SkyOffset::from_physical_au(sky, distance_pc)?;
        Ok(SkyOffset::new(
            rel.dra + self.center.dra,
            rel.ddec + self.center.ddec,
        ))
    }

    /// Computes all intersections with `side` along the observer line of sight
    /// at centered physical sky position `sky`, bounded to $R \le R_{\max}$ and
    /// sorted front-to-back (ascending `depth_au`).
    #[must_use]
    pub fn intersections_sky(&self, sky: SkyPlaneAu, side: SurfaceSide) -> Vec<RayIntersection> {
        if !sky.east_au.is_finite() || !sky.north_au.is_finite() {
            return Vec::new();
        }

        let scale = self.r_max_au.max(1.0);
        let r_tol = 1e-12 * scale;
        let h_tol = 1e-14 * scale * scale;
        let sky_tol = 1e-7 * scale;
        let radius_merge_tol = 1e-6 * scale;
        let depth_merge_tol = 1e-6 * scale;

        let eval_h = |r_au: f64| self.eval_warped_radial_residual(sky, r_au, side);

        let mut knots = Vec::with_capacity(WARPED_RADIAL_PANELS + 1);
        let panels_f64 = f64::from(u32::try_from(WARPED_RADIAL_PANELS).unwrap_or(u32::MAX));
        for k in 0..=WARPED_RADIAL_PANELS {
            let frac = f64::from(u32::try_from(k).unwrap_or(u32::MAX)) / panels_f64;
            knots.push(self.r_max_au * frac);
        }
        let values: Vec<f64> = knots.iter().map(|&r| eval_h(r)).collect();

        let mut candidate_r = Vec::new();

        // 1. Sign-change brackets across radial panels.
        for k in 0..WARPED_RADIAL_PANELS {
            let a = knots[k];
            let b = knots[k + 1];
            let ha = values[k];
            let hb = values[k + 1];
            if ha * hb < 0.0 {
                candidate_r.push(solve_bracket_brent(a, b, ha, hb, r_tol, &eval_h));
            }
        }

        // 2. Three-point local extrema directed toward zero (grazing tangencies,
        //    folded warps, and edge-on quadratic touches).
        for k in 1..WARPED_RADIAL_PANELS {
            let ha = values[k - 1];
            let hm = values[k];
            let hb = values[k + 1];
            if ha != 0.0
                && hm != 0.0
                && hb != 0.0
                && ha.signum() == hm.signum()
                && hm.signum() == hb.signum()
            {
                let sign = hm.signum();
                if sign * hm <= sign * ha && sign * hm <= sign * hb {
                    let (r_min, g_min) =
                        brent_minimize(knots[k - 1], knots[k + 1], r_tol, |r| sign * eval_h(r));
                    if g_min < 0.0 {
                        let h_min = sign * g_min;
                        candidate_r.push(solve_bracket_brent(
                            knots[k - 1],
                            r_min,
                            ha,
                            h_min,
                            r_tol,
                            &eval_h,
                        ));
                        candidate_r.push(solve_bracket_brent(
                            r_min,
                            knots[k + 1],
                            h_min,
                            hb,
                            r_tol,
                            &eval_h,
                        ));
                    } else if g_min <= h_tol.max(1e-12 * scale * scale) {
                        candidate_r.push(r_min);
                    }
                }
            }
        }

        // 3. Direct knot checks (including R = 0 and R = R_max).
        for (k, &r_knot) in knots.iter().enumerate() {
            if values[k].abs() <= 1e-12 * scale * scale {
                candidate_r.push(r_knot);
            }
        }

        let mut hits: Vec<(RayIntersection, f64)> = Vec::new();
        for r_raw in candidate_r {
            let r_au = r_raw.clamp(0.0, self.r_max_au);
            self.append_warped_hits_at_radius(sky, r_au, side, sky_tol, &mut hits);
        }

        // Sort front-to-back (ascending depth_au) and deduplicate nearby hits.
        hits.sort_by(|a, b| a.0.depth_au.total_cmp(&b.0.depth_au));

        let mut merged: Vec<(RayIntersection, f64)> = Vec::with_capacity(hits.len());
        for (hit, residual) in hits {
            let duplicate = merged.iter_mut().find(|(prev, _)| {
                (hit.depth_au - prev.depth_au).abs() <= depth_merge_tol
                    && (hit.coord.r_au - prev.coord.r_au).abs() <= radius_merge_tol
            });
            if let Some(existing) = duplicate {
                if residual < existing.1 {
                    *existing = (hit, residual);
                }
            } else {
                merged.push((hit, residual));
            }
        }

        merged.sort_by(|a, b| a.0.depth_au.total_cmp(&b.0.depth_au));
        merged.into_iter().map(|(hit, _)| hit).collect()
    }

    /// Returns the front-most (observer-visible) intersection on `side` for
    /// centered physical sky position `sky`, or `None` if the line of sight
    /// misses the disk ($R > R_{\max}$).
    #[must_use]
    pub fn deproject_sky(&self, sky: SkyPlaneAu, side: SurfaceSide) -> Option<RayIntersection> {
        self.intersections_sky(sky, side).into_iter().next()
    }

    /// Returns the front-most (observer-visible) intersection on `side` for
    /// angular sky offset `offset` at distance `distance_pc` ($\mathrm{pc}$).
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidDistance`] if `distance_pc` is
    /// non-positive or non-finite.
    pub fn deproject_offset(
        &self,
        offset: SkyOffset,
        distance_pc: f64,
        side: SurfaceSide,
    ) -> Result<Option<RayIntersection>, KinemaError> {
        let sky = offset
            .relative_to(self.center)
            .to_physical_au(distance_pc)?;
        Ok(self.deproject_sky(sky, side))
    }

    /// Compares upper and lower emitting surfaces at centered sky position `sky`
    /// and returns whichever intersection sits closest to the observer
    /// (smallest `depth_au`).
    #[must_use]
    pub fn visible_intersection_sky(&self, sky: SkyPlaneAu) -> Option<RayIntersection> {
        let upper = self.deproject_sky(sky, SurfaceSide::Upper);
        let lower = self.deproject_sky(sky, SurfaceSide::Lower);
        pick_frontmost(upper, lower)
    }

    /// Compares upper and lower emitting surfaces at angular sky offset `offset`
    /// and returns whichever intersection sits closest to the observer.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidDistance`] if `distance_pc` is
    /// non-positive or non-finite.
    pub fn visible_intersection_offset(
        &self,
        offset: SkyOffset,
        distance_pc: f64,
    ) -> Result<Option<RayIntersection>, KinemaError> {
        let sky = offset
            .relative_to(self.center)
            .to_physical_au(distance_pc)?;
        Ok(self.visible_intersection_sky(sky))
    }

    fn eval_warped_radial_residual(&self, sky: SkyPlaneAu, r_au: f64, side: SurfaceSide) -> f64 {
        let (inc, pa) = self.warp.inc_and_pa(r_au);
        let (sin_i, cos_i) = inc.as_rad().sin_cos();
        let rotated = sky.rotate_to_major_axis(pa);
        let z_au = self.surfaces.height_au(r_au, side);
        let dy = rotated.minor_au - z_au * sin_i;
        (rotated.major_au * rotated.major_au - r_au * r_au) * (cos_i * cos_i) + dy * dy
    }

    fn push_warped_hit_if_valid(
        sky: SkyPlaneAu,
        hit: RayIntersection,
        sky_tol: f64,
        out: &mut Vec<(RayIntersection, f64)>,
    ) {
        let proj = project_point_with_orientation(
            hit.coord.r_au,
            hit.coord.phi,
            hit.coord.z_au,
            hit.inc,
            hit.pa,
        );
        let residual = (proj.east_au - sky.east_au).hypot(proj.north_au - sky.north_au);
        if residual <= sky_tol {
            out.push((hit, residual));
        }
    }

    fn append_warped_hits_at_radius(
        &self,
        sky: SkyPlaneAu,
        r_au: f64,
        side: SurfaceSide,
        sky_tol: f64,
        out: &mut Vec<(RayIntersection, f64)>,
    ) {
        let (inc, pa_raw) = self.warp.inc_and_pa(r_au);
        let pa = wrap_angle_2pi(pa_raw);
        let (sin_i, cos_i) = inc.as_rad().sin_cos();
        let rotated = sky.rotate_to_major_axis(pa);
        let z_au = self.surfaces.height_au(r_au, side);

        let build_hit = |phi: Angle| {
            let wrapped = wrap_angle_pi(phi);
            RayIntersection {
                coord: CylindricalCoord {
                    r_au,
                    phi: wrapped,
                    z_au,
                },
                depth_au: r_au * wrapped.sin() * sin_i - z_au * cos_i,
                side,
                inc,
                pa,
            }
        };

        if r_au == 0.0 {
            Self::push_warped_hit_if_valid(sky, build_hit(Angle::from_rad(0.0)), sky_tol, out);
            return;
        }

        if cos_i.abs() > EDGE_ON_COS_TOL {
            let sin_num = rotated.minor_au - z_au * sin_i;
            let cos_num = rotated.major_au * cos_i;
            let phi = Angle::from_rad(sin_num.atan2(cos_num));
            Self::push_warped_hit_if_valid(sky, build_hit(phi), sky_tol, out);
        } else if rotated.major_au.abs() <= r_au * (1.0 + 1e-10) {
            let cos_phi = (rotated.major_au / r_au).clamp(-1.0, 1.0);
            let sin_mag = (1.0 - cos_phi * cos_phi).max(0.0).sqrt();
            Self::push_warped_hit_if_valid(
                sky,
                build_hit(Angle::from_rad(sin_mag.atan2(cos_phi))),
                sky_tol,
                out,
            );
            if sin_mag > 1e-12 {
                Self::push_warped_hit_if_valid(
                    sky,
                    build_hit(Angle::from_rad((-sin_mag).atan2(cos_phi))),
                    sky_tol,
                    out,
                );
            }
        }
    }
}

impl<W: WarpProfile, S: Surface> SkyDeprojection for WarpedDiskGeometry<W, S> {
    fn center(&self) -> SkyOffset {
        self.center
    }

    fn r_max_au(&self) -> f64 {
        self.r_max_au
    }

    fn deproject_sky(&self, sky: SkyPlaneAu, side: SurfaceSide) -> Option<RayIntersection> {
        Self::deproject_sky(self, sky, side)
    }

    fn visible_intersection_sky(&self, sky: SkyPlaneAu) -> Option<RayIntersection> {
        Self::visible_intersection_sky(self, sky)
    }
}

fn validate_r_max_au(r_max_au: f64) -> Result<(), KinemaError> {
    if !r_max_au.is_finite() || r_max_au <= 0.0 {
        return Err(KinemaError::InvalidGeometry(
            "outer disk radius r_max_au must be positive and finite",
        ));
    }
    Ok(())
}

fn pick_frontmost(
    upper: Option<RayIntersection>,
    lower: Option<RayIntersection>,
) -> Option<RayIntersection> {
    match (upper, lower) {
        (Some(u), Some(l)) => {
            if u.depth_au <= l.depth_au {
                Some(u)
            } else {
                Some(l)
            }
        }
        (Some(u), None) => Some(u),
        (None, Some(l)) => Some(l),
        (None, None) => None,
    }
}

fn project_point_with_orientation(
    r_au: f64,
    phi: Angle,
    z_au: f64,
    inc: Angle,
    pa: Angle,
) -> SkyPlaneAu {
    let (sin_phi, cos_phi) = phi.as_rad().sin_cos();
    let (sin_i, cos_i) = inc.as_rad().sin_cos();
    let rotated = RotatedSkyAu {
        major_au: r_au * cos_phi,
        minor_au: r_au * sin_phi * cos_i + z_au * sin_i,
    };
    rotated.to_sky_plane(pa)
}

fn collect_axisymmetric_candidates<F>(
    knots: &[f64],
    root_tol: f64,
    grazing_tol: f64,
    eval: &F,
) -> Vec<f64>
where
    F: Fn(f64) -> (f64, f64),
{
    let samples: Vec<(f64, f64)> = knots.iter().map(|&s| eval(s)).collect();
    let mut candidates = Vec::new();

    // 1. Exact opposite-sign brackets and within-panel turning points.
    for idx in 0..knots.len() - 1 {
        let a = knots[idx];
        let b = knots[idx + 1];
        let (fa, dfa) = samples[idx];
        let (fb, dfb) = samples[idx + 1];

        if fa * fb < 0.0 {
            candidates.push(solve_bracket_newton_brent(a, b, fa, fb, root_tol, eval));
        } else if fa != 0.0 && fb != 0.0 {
            let sign = fa.signum();
            let slopes_turn =
                !dfa.is_finite() || !dfb.is_finite() || (sign * dfa < 0.0 && sign * dfb > 0.0);
            if slopes_turn {
                let (s_min, g_min) = brent_minimize(a, b, root_tol, |s| sign * eval(s).0);
                if g_min < 0.0 {
                    let f_min = sign * g_min;
                    candidates.push(solve_bracket_newton_brent(
                        a, s_min, fa, f_min, root_tol, eval,
                    ));
                    candidates.push(solve_bracket_newton_brent(
                        s_min, b, f_min, fb, root_tol, eval,
                    ));
                } else if g_min <= grazing_tol {
                    candidates.push(s_min);
                }
            }
        }
    }

    // 2. Direct knot checks (cone apex at s_center, outer rim hits).
    for (idx, &s_knot) in knots.iter().enumerate() {
        if samples[idx].0.abs() <= grazing_tol {
            candidates.push(s_knot);
        }
    }

    // 3. Three-point local extrema spanning a knot boundary.
    for idx in 1..knots.len() - 1 {
        let fa = samples[idx - 1].0;
        let fm = samples[idx].0;
        let fb = samples[idx + 1].0;
        if fa != 0.0
            && fm != 0.0
            && fb != 0.0
            && fa.signum() == fm.signum()
            && fm.signum() == fb.signum()
        {
            let sign = fm.signum();
            if sign * fm <= sign * fa && sign * fm <= sign * fb {
                let (s_min, g_min) =
                    brent_minimize(knots[idx - 1], knots[idx + 1], root_tol, |s| {
                        sign * eval(s).0
                    });
                if g_min < 0.0 {
                    let f_min = sign * g_min;
                    candidates.push(solve_bracket_newton_brent(
                        knots[idx - 1],
                        s_min,
                        fa,
                        f_min,
                        root_tol,
                        eval,
                    ));
                    candidates.push(solve_bracket_newton_brent(
                        s_min,
                        knots[idx + 1],
                        f_min,
                        fb,
                        root_tol,
                        eval,
                    ));
                } else if g_min <= grazing_tol {
                    candidates.push(s_min);
                }
            }
        }
    }

    candidates
}

fn build_symmetric_knots(s_lo: f64, s_center: f64, s_hi: f64, half_panels: usize) -> Vec<f64> {
    let total = 2 * half_panels;
    let mut knots = Vec::with_capacity(total + 1);
    let half_f64 = f64::from(u32::try_from(half_panels).unwrap_or(u32::MAX));
    for idx in 0..half_panels {
        let frac = f64::from(u32::try_from(idx).unwrap_or(u32::MAX)) / half_f64;
        knots.push(s_lo + (s_center - s_lo) * frac);
    }
    knots.push(s_center);
    for idx in 1..=half_panels {
        let frac = f64::from(u32::try_from(idx).unwrap_or(u32::MAX)) / half_f64;
        knots.push(s_center + (s_hi - s_center) * frac);
    }
    knots
}

/// Safeguarded Newton--Raphson solver with bisection fallback on an opposite-sign
/// bracket $[a, b]$.
fn solve_bracket_newton_brent<F>(
    mut lo: f64,
    mut hi: f64,
    mut f_lo: f64,
    mut f_hi: f64,
    tol: f64,
    eval: &F,
) -> f64
where
    F: Fn(f64) -> (f64, f64),
{
    if f_lo.abs() <= tol * 1e-3 {
        return lo;
    }
    if f_hi.abs() <= tol * 1e-3 {
        return hi;
    }
    if f_lo > 0.0 {
        std::mem::swap(&mut lo, &mut hi);
        std::mem::swap(&mut f_lo, &mut f_hi);
    }

    let mut x = f64::midpoint(lo, hi);
    let mut prev_step = (hi - lo).abs();
    let mut step = prev_step;
    let (mut fx, mut dfx) = eval(x);

    for _ in 0..MAX_SOLVER_ITERS {
        let out_of_range =
            !dfx.is_finite() || dfx == 0.0 || ((x - hi) * dfx - fx) * ((x - lo) * dfx - fx) >= 0.0;
        let slow_newton = (2.0 * fx).abs() > (prev_step * dfx).abs();

        if out_of_range || slow_newton {
            prev_step = step;
            step = 0.5 * (hi - lo);
            x = lo + step;
        } else {
            prev_step = step;
            step = fx / dfx;
            x -= step;
        }

        if step.abs() <= tol || (hi - lo).abs() <= tol {
            return x;
        }

        let (val, deriv) = eval(x);
        fx = val;
        dfx = deriv;
        if fx.abs() <= tol * 1e-3 {
            return x;
        }
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
    }

    f64::midpoint(lo, hi)
}

/// Derivative-free Brent root solver on an opposite-sign bracket $[a, b]$.
fn solve_bracket_brent<F>(
    mut lo: f64,
    mut hi: f64,
    mut f_lo: f64,
    mut f_hi: f64,
    tol: f64,
    eval: &F,
) -> f64
where
    F: Fn(f64) -> f64,
{
    let mut opp = hi;
    let mut f_opp = f_hi;
    let mut step = hi - lo;
    let mut prev_step = step;

    for _ in 0..MAX_SOLVER_ITERS {
        if (f_hi > 0.0 && f_opp > 0.0) || (f_hi < 0.0 && f_opp < 0.0) {
            opp = lo;
            f_opp = f_lo;
            step = hi - lo;
            prev_step = step;
        }
        if f_opp.abs() < f_hi.abs() {
            lo = hi;
            hi = opp;
            opp = lo;
            f_lo = f_hi;
            f_hi = f_opp;
            f_opp = f_lo;
        }
        let tol1 = 2.0 * f64::EPSILON * hi.abs() + 0.5 * tol;
        let half_width = 0.5 * (opp - hi);
        if half_width.abs() <= tol1 || f_hi == 0.0 {
            return hi;
        }
        if prev_step.abs() >= tol1 && f_lo.abs() > f_hi.abs() {
            let ratio = f_hi / f_lo;
            let (num, den) = if (lo - opp).abs() <= f64::EPSILON {
                (2.0 * half_width * ratio, 1.0 - ratio)
            } else {
                let q_ratio = f_lo / f_opp;
                let r_ratio = f_hi / f_opp;
                (
                    ratio
                        * (2.0 * half_width * q_ratio * (q_ratio - r_ratio)
                            - (hi - lo) * (r_ratio - 1.0)),
                    (q_ratio - 1.0) * (r_ratio - 1.0) * (ratio - 1.0),
                )
            };
            let (num_adj, den_adj) = if num > 0.0 { (num, -den) } else { (-num, den) };
            let min1 = 3.0 * half_width * den_adj - (tol1 * den_adj).abs();
            let min2 = (prev_step * den_adj).abs();
            if 2.0 * num_adj < min1.min(min2) {
                prev_step = step;
                step = num_adj / den_adj;
            } else {
                step = half_width;
                prev_step = step;
            }
        } else {
            step = half_width;
            prev_step = step;
        }
        lo = hi;
        f_lo = f_hi;
        if step.abs() > tol1 {
            hi += step;
        } else {
            hi += tol1.copysign(half_width);
        }
        f_hi = eval(hi);
    }

    hi
}

/// Derivative-free Brent minimization of a scalar function on $[a, b]$.
fn brent_minimize<F>(mut left: f64, mut right: f64, tol: f64, eval: F) -> (f64, f64)
where
    F: Fn(f64) -> f64,
{
    let mut best = left + GOLDEN_RATIO_COMPLEMENT * (right - left);
    let mut second = best;
    let mut third = best;
    let mut f_best = eval(best);
    let mut f_second = f_best;
    let mut f_third = f_best;
    let mut step = 0.0_f64;
    let mut prev_step = 0.0_f64;

    for _ in 0..MAX_SOLVER_ITERS {
        let midpoint = f64::midpoint(left, right);
        let tol1 = 1e-7 * best.abs() + tol;
        let tol2 = 2.0 * tol1;
        if (best - midpoint).abs() <= tol2 - 0.5 * (right - left) {
            return (best, f_best);
        }

        let use_parabolic = prev_step.abs() > tol1;
        let mut step_accepted = false;
        if use_parabolic {
            let term_r = (best - second) * (f_best - f_third);
            let mut denom = (best - third) * (f_best - f_second);
            let mut numer = (best - third) * denom - (best - second) * term_r;
            denom = 2.0 * (denom - term_r);
            if denom > 0.0 {
                numer = -numer;
            } else {
                denom = -denom;
            }
            let old_prev = prev_step;
            prev_step = step;
            if numer.abs() < (0.5 * denom * old_prev).abs()
                && numer > denom * (left - best)
                && numer < denom * (right - best)
            {
                step = numer / denom;
                let trial = best + step;
                if (trial - left) < tol2 || (right - trial) < tol2 {
                    step = tol1.copysign(midpoint - best);
                }
                step_accepted = true;
            }
        }
        if !step_accepted {
            prev_step = if best >= midpoint {
                left - best
            } else {
                right - best
            };
            step = GOLDEN_RATIO_COMPLEMENT * prev_step;
        }

        let probe = if step.abs() >= tol1 {
            best + step
        } else {
            best + tol1.copysign(step)
        };
        let f_probe = eval(probe);

        if f_probe <= f_best {
            if probe >= best {
                left = best;
            } else {
                right = best;
            }
            third = second;
            f_third = f_second;
            second = best;
            f_second = f_best;
            best = probe;
            f_best = f_probe;
        } else {
            if probe < best {
                left = probe;
            } else {
                right = probe;
            }
            if f_probe <= f_second || (second - best).abs() <= f64::EPSILON {
                third = second;
                f_third = f_second;
                second = probe;
                f_second = f_probe;
            } else if f_probe <= f_third
                || (third - best).abs() <= f64::EPSILON
                || (third - second).abs() <= f64::EPSILON
            {
                third = probe;
                f_third = f_probe;
            }
        }
    }

    (best, f_best)
}

#[cfg(test)]
mod tests {
    use spectre::beam::Angle;

    use super::WarpProfile;
    use super::{DiskGeometry, TabulatedWarp, WarpedDiskGeometry};
    use crate::error::KinemaError;
    use crate::geometry::coords::SurfaceSide;
    use crate::geometry::coords::{DiskOrientation, SkyOffset, SkyPlaneAu};
    use crate::geometry::surface::{EmittingSurface, SurfaceExtrapolation, TabulatedKind};
    use crate::geometry::surface::{SurfacePair, TabulatedSurface};

    const EPS: f64 = 1e-8;

    #[test]
    fn round_trip_flat_and_flared_across_inclinations_and_signs() {
        let surfaces = [
            EmittingSurface::flat(),
            EmittingSurface::conical_from_angle(Angle::from_deg(14.0)).unwrap(),
            EmittingSurface::power_law(24.0, 100.0, 1.25, None).unwrap(),
            EmittingSurface::tapered_power_law(30.0, 100.0, 1.3, 220.0, 2.5, Some(15.0)).unwrap(),
        ];
        let incs_deg = [0.0, 10.0, 38.0, 65.0, -25.0, -55.0];
        let phis_deg = [-160.0, -90.0, -35.0, 0.0, 42.0, 90.0, 135.0];
        let radii_au = [25.0, 90.0, 180.0];

        for surf in &surfaces {
            for &inc_deg in &incs_deg {
                let orient = DiskOrientation::new(
                    Angle::from_deg(inc_deg),
                    Angle::from_deg(137.0),
                    SkyOffset::from_arcsec(0.12, -0.08),
                )
                .unwrap();
                let disk =
                    DiskGeometry::new(orient, SurfacePair::symmetric(surf.clone()), 300.0).unwrap();

                for &side in &[SurfaceSide::Upper, SurfaceSide::Lower] {
                    for &r_au in &radii_au {
                        for &phi_deg in &phis_deg {
                            let phi = Angle::from_deg(phi_deg);
                            let sky = disk.project_sky(r_au, phi, side);
                            let hits = disk.intersections_sky(sky, side);
                            assert!(
                                !hits.is_empty(),
                                "no hit for inc={inc_deg}, r={r_au}, phi={phi_deg}, side={side:?}"
                            );
                            let matched = hits.iter().any(|hit| {
                                (hit.coord.r_au - r_au).abs() < EPS
                                    && (hit.coord.phi.as_rad() - phi.as_rad()).abs() < EPS
                            });
                            assert!(
                                matched,
                                "missing round-trip root for inc={inc_deg}, r={r_au}, phi={phi_deg}, side={side:?}; hits={hits:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn angular_offset_round_trip_matches_physical_sky() {
        let orient = DiskOrientation::new(
            Angle::from_deg(-42.0),
            Angle::from_deg(58.0),
            SkyOffset::from_arcsec(-0.2, 0.35),
        )
        .unwrap();
        let surf = EmittingSurface::tapered_power_law(25.0, 100.0, 1.2, 200.0, 2.0, None).unwrap();
        let disk = DiskGeometry::new(orient, SurfacePair::symmetric(surf), 300.0).unwrap();
        let dist_pc = 140.0;

        let offset = disk
            .project_offset(110.0, Angle::from_deg(65.0), SurfaceSide::Upper, dist_pc)
            .unwrap();
        let hit = disk
            .deproject_offset(offset, dist_pc, SurfaceSide::Upper)
            .unwrap()
            .unwrap();
        assert!((hit.coord.r_au - 110.0).abs() < EPS);
        assert!((hit.coord.phi.as_deg() - 65.0).abs() < EPS);
    }

    #[test]
    fn edge_on_disk_has_front_and_back_intersections_without_singularity() {
        let orient =
            DiskOrientation::new(Angle::from_deg(90.0), Angle::from_deg(0.0), SkyOffset::ZERO)
                .unwrap();
        let surf = EmittingSurface::conical(0.25).unwrap();
        let disk = DiskGeometry::new(orient, SurfacePair::symmetric(surf), 200.0).unwrap();

        // At PA = 0, i = +90 deg: +major = North, +minor = East, z_d = +y', y_d = +s.
        // A ray at x' = 0, y' = +25 au intersects z = 0.25 R at R = 100 au, s = -100 (front) and +100 (back).
        let sky_upper = SkyPlaneAu::new(25.0, 0.0);
        let hits = disk.intersections_sky(sky_upper, SurfaceSide::Upper);
        assert_eq!(hits.len(), 2);
        assert!((hits[0].depth_au + 100.0).abs() < EPS);
        assert!((hits[1].depth_au - 100.0).abs() < EPS);
        assert!((hits[0].coord.r_au - 100.0).abs() < EPS);
        assert!((hits[0].coord.z_au - 25.0).abs() < EPS);

        // Lower surface has no hit at y' = +25 au, and visible_intersection picks Upper.
        assert_eq!(
            disk.intersections_sky(sky_upper, SurfaceSide::Lower),
            Vec::new()
        );
        let vis_upper = disk.visible_intersection_sky(sky_upper).unwrap();
        assert_eq!(vis_upper.side, SurfaceSide::Upper);

        // At y' = -25 au, visible_intersection picks Lower.
        let vis_lower = disk
            .visible_intersection_sky(SkyPlaneAu::new(-25.0, 0.0))
            .unwrap();
        assert_eq!(vis_lower.side, SurfaceSide::Lower);
        assert!((vis_lower.coord.z_au + 25.0).abs() < EPS);
    }

    #[test]
    fn strongly_flared_high_inclination_handles_self_shadowing_and_grazing() {
        // Steep cone (tan psi = 0.4, psi ~ 21.8 deg) at i = 75 deg (tan i ~ 3.73 > 1/0.4 = 2.5):
        // near-side rays intersect the upper cone twice (front and back).
        let orient =
            DiskOrientation::new(Angle::from_deg(75.0), Angle::from_deg(0.0), SkyOffset::ZERO)
                .unwrap();
        let cone = EmittingSurface::conical(0.4).unwrap();
        let disk = DiskGeometry::new(orient, SurfacePair::symmetric(cone), 250.0).unwrap();

        // Point on the near minor axis (phi = -90 deg) at R = 100 au projects to y' > 0
        // because z sin i = 40 sin 75 = 38.64 > R cos 75 = 25.88!
        let sky = disk.project_sky(100.0, Angle::from_deg(-90.0), SurfaceSide::Upper);
        let hits = disk.intersections_sky(sky, SurfaceSide::Upper);
        assert_eq!(hits.len(), 2);
        assert!(hits[0].depth_au < hits[1].depth_au);
        assert!((hits[0].coord.r_au - 100.0).abs() < EPS);
        assert!((hits[0].coord.phi.as_deg() + 90.0).abs() < EPS);

        // Ray through the cone apex (0, 0) touches F(s) = 0 tangentially at s = 0 without sign change.
        let apex_hits = disk.intersections_sky(SkyPlaneAu::ZERO, SurfaceSide::Upper);
        assert_eq!(apex_hits.len(), 1);
        assert!(apex_hits[0].coord.r_au < 1e-6);

        // Tapered power-law surface at i = 72 deg: self-shadowed near-side rays and upper vs lower visibility.
        let tapered =
            EmittingSurface::tapered_power_law(45.0, 100.0, 1.5, 180.0, 2.0, None).unwrap();
        let flared_disk = DiskGeometry::new(
            DiskOrientation::new(
                Angle::from_deg(72.0),
                Angle::from_deg(30.0),
                SkyOffset::ZERO,
            )
            .unwrap(),
            SurfacePair::symmetric(tapered),
            300.0,
        )
        .unwrap();
        let sky_near = flared_disk.project_sky(120.0, Angle::from_deg(-90.0), SurfaceSide::Upper);
        let front = flared_disk
            .deproject_sky(sky_near, SurfaceSide::Upper)
            .unwrap();
        let vis = flared_disk.visible_intersection_sky(sky_near).unwrap();
        assert!(vis.depth_au <= front.depth_au + 1e-12);
    }

    #[test]
    fn visible_intersection_prefers_lower_surface_where_upper_is_behind() {
        // Inclined disk with a high flared surface: on the far-most near-side
        // skirt where the upper surface doesn't reach (negative y' beyond upper rim),
        // the lower surface is directly visible.
        let orient =
            DiskOrientation::new(Angle::from_deg(60.0), Angle::from_deg(0.0), SkyOffset::ZERO)
                .unwrap();
        let surf = EmittingSurface::conical(0.3).unwrap();
        let disk = DiskGeometry::new(orient, SurfacePair::symmetric(surf), 200.0).unwrap();

        let sky_lower_skirt = disk.project_sky(180.0, Angle::from_deg(-90.0), SurfaceSide::Lower);
        let vis = disk.visible_intersection_sky(sky_lower_skirt).unwrap();
        assert_eq!(vis.side, SurfaceSide::Lower);
        assert!((vis.coord.r_au - 180.0).abs() < EPS);
    }

    #[test]
    fn tabulated_surface_deprojection_round_trips() {
        let radii: Vec<f64> = (0..=40).map(|k| f64::from(k) * 5.0).collect();
        let heights: Vec<f64> = radii
            .iter()
            .map(|&r| 22.0 * (r / 100.0).powf(1.2) * (-(r / 170.0).powi(2)).exp())
            .collect();
        let tab = TabulatedSurface::new(
            radii,
            heights,
            TabulatedKind::Pchip,
            SurfaceExtrapolation::Clamp,
        )
        .unwrap();
        let orient = DiskOrientation::new(
            Angle::from_deg(48.0),
            Angle::from_deg(215.0),
            SkyOffset::ZERO,
        )
        .unwrap();
        let disk = DiskGeometry::new(orient, SurfacePair::symmetric(tab), 200.0).unwrap();

        let sky = disk.project_sky(115.0, Angle::from_deg(32.0), SurfaceSide::Upper);
        let hit = disk.deproject_sky(sky, SurfaceSide::Upper).unwrap();
        assert!((hit.coord.r_au - 115.0).abs() < EPS);
        assert!((hit.coord.phi.as_deg() - 32.0).abs() < EPS);
    }

    #[test]
    fn warped_geometry_matches_axisymmetric_for_constant_orientation() {
        let orient = DiskOrientation::new(
            Angle::from_deg(52.0),
            Angle::from_deg(125.0),
            SkyOffset::ZERO,
        )
        .unwrap();
        let surf = EmittingSurface::tapered_power_law(28.0, 100.0, 1.3, 210.0, 2.2, None).unwrap();
        let axi = DiskGeometry::new(orient, SurfacePair::symmetric(surf.clone()), 260.0).unwrap();
        let warped =
            WarpedDiskGeometry::new(SkyOffset::ZERO, orient, SurfacePair::symmetric(surf), 260.0)
                .unwrap();

        let test_points = [
            SkyPlaneAu::new(40.0, 65.0),
            SkyPlaneAu::new(-80.0, 20.0),
            SkyPlaneAu::new(15.0, -90.0),
            SkyPlaneAu::new(-30.0, -50.0),
            SkyPlaneAu::new(220.0, 220.0),
        ];

        for sky in test_points {
            for &side in &[SurfaceSide::Upper, SurfaceSide::Lower] {
                let axi_hits = axi.intersections_sky(sky, side);
                let warp_hits = warped.intersections_sky(sky, side);
                assert_eq!(axi_hits.len(), warp_hits.len(), "count mismatch at {sky:?}");
                for (a, w) in axi_hits.iter().zip(&warp_hits) {
                    assert!((a.coord.r_au - w.coord.r_au).abs() < 1e-6);
                    assert!((a.coord.phi.as_rad() - w.coord.phi.as_rad()).abs() < 1e-6);
                    assert!((a.coord.z_au - w.coord.z_au).abs() < 1e-6);
                    assert!((a.depth_au - w.depth_au).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn tabulated_warp_unwraps_pa_across_north_and_round_trips() {
        let r_knots = vec![0.0, 60.0, 120.0, 200.0];
        let inc_knots = [
            Angle::from_deg(25.0),
            Angle::from_deg(35.0),
            Angle::from_deg(50.0),
            Angle::from_deg(62.0),
        ];
        let pa_knots = [
            Angle::from_deg(345.0),
            Angle::from_deg(355.0),
            Angle::from_deg(10.0),
            Angle::from_deg(30.0),
        ];
        let warp =
            TabulatedWarp::new(r_knots, &inc_knots, &pa_knots, TabulatedKind::Pchip).unwrap();

        // Midpoint between 355 deg (at 60 au) and 10 deg (at 120 au) must cross
        // North near 2.5 deg rather than jumping through 180 deg.
        let (_, pa_mid) = warp.inc_and_pa(90.0);
        let deg_from_north = if pa_mid.as_deg() > 180.0 {
            pa_mid.as_deg() - 360.0
        } else {
            pa_mid.as_deg()
        };
        assert!(
            deg_from_north.abs() < 8.0,
            "unexpected PA jump: {}",
            pa_mid.as_deg()
        );

        let surf = EmittingSurface::power_law(18.0, 100.0, 1.15, None).unwrap();
        let disk = WarpedDiskGeometry::new(
            SkyOffset::from_arcsec(0.05, -0.04),
            warp,
            SurfacePair::symmetric(surf),
            220.0,
        )
        .unwrap();

        for &r_au in &[30.0, 90.0, 160.0] {
            for &phi_deg in &[-130.0, -40.0, 25.0, 110.0] {
                let phi = Angle::from_deg(phi_deg);
                let sky = disk.project_sky(r_au, phi, SurfaceSide::Upper);
                let hits = disk.intersections_sky(sky, SurfaceSide::Upper);
                assert!(
                    hits.iter().any(|h| {
                        (h.coord.r_au - r_au).abs() < 1e-6
                            && (h.coord.phi.as_rad() - phi.as_rad()).abs() < 1e-6
                    }),
                    "warped round-trip failed at r={r_au}, phi={phi_deg}; hits={hits:?}"
                );
            }
        }
    }

    #[test]
    fn strongly_warped_disk_resolves_multiple_folded_crossings_front_to_back() {
        // Disk twisting strongly in inclination from +20 deg inside to -50 deg
        // outside creates folded lines of sight that intersect the same surface
        // at two distinct radii.
        let warp = TabulatedWarp::new(
            vec![0.0, 70.0, 150.0, 250.0],
            &[
                Angle::from_deg(25.0),
                Angle::from_deg(55.0),
                Angle::from_deg(15.0),
                Angle::from_deg(-45.0),
            ],
            &[
                Angle::from_deg(10.0),
                Angle::from_deg(30.0),
                Angle::from_deg(60.0),
                Angle::from_deg(95.0),
            ],
            TabulatedKind::CubicSpline,
        )
        .unwrap();
        let surf = EmittingSurface::power_law(20.0, 100.0, 1.2, None).unwrap();
        let disk =
            WarpedDiskGeometry::new(SkyOffset::ZERO, warp, SurfacePair::symmetric(surf), 250.0)
                .unwrap();

        // Project a point in the warped outer region and check that all returned
        // intersections are sorted strictly front-to-back and re-project to sky.
        let sky = disk.project_sky(200.0, Angle::from_deg(-70.0), SurfaceSide::Upper);
        let hits = disk.intersections_sky(sky, SurfaceSide::Upper);
        assert_ne!(hits.len(), 0);
        for pair in hits.windows(2) {
            assert!(pair[0].depth_au <= pair[1].depth_au);
        }
        for hit in &hits {
            let re = disk.project_sky(hit.coord.r_au, hit.coord.phi, hit.side);
            assert!((re.east_au - sky.east_au).hypot(re.north_au - sky.north_au) < 1e-6);
        }
    }

    #[test]
    fn validation_rejects_invalid_geometry_and_warp_inputs() {
        let orient =
            DiskOrientation::new(Angle::from_deg(30.0), Angle::from_deg(0.0), SkyOffset::ZERO)
                .unwrap();
        assert!(matches!(
            DiskGeometry::flat(orient, 0.0),
            Err(KinemaError::InvalidGeometry(_))
        ));
        assert!(matches!(
            DiskGeometry::flat(orient, f64::NAN),
            Err(KinemaError::InvalidGeometry(_))
        ));
        assert!(matches!(
            TabulatedWarp::new(
                vec![10.0],
                &[Angle::from_deg(30.0)],
                &[Angle::from_deg(0.0)],
                TabulatedKind::Linear,
            ),
            Err(KinemaError::InvalidGeometry(_))
        ));
        assert!(matches!(
            TabulatedWarp::new(
                vec![0.0, 100.0],
                &[Angle::from_deg(30.0), Angle::from_deg(95.0)],
                &[Angle::from_deg(0.0), Angle::from_deg(10.0)],
                TabulatedKind::Linear,
            ),
            Err(KinemaError::InvalidInclination { .. })
        ));
    }
}
