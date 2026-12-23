//! Deprojected 2D disk profiles, geometric masks, annular spectrum extraction,
//! and velocity-aligned Keplerian shift-and-stack.
//!
//! All routines operate on a pre-computed [`DeprojectedGrid`] constructed from
//! any [`spectre::cube::SpatialWcs`] and any [`SkyDeprojection`] (flat, flared,
//! tapered, tabulated, or radially warped), ensuring consistent East-left /
//! North-up sky coordinates across both celestial (`Deg`, `Arcsec`) and
//! physical (`Au`) cubes.

use std::f64::consts::PI;

use planetes_ext::types::{BMatrix, BVector, RMatrix, RVector};
use spectre::beam::FitsBeam;
use spectre::beam::{Angle, Beam};
use spectre::cube::SpatialAxisUnit;
use spectre::cube::{Map2D, SpatialWcs, SpectralCube};
use spectre::spectrum::{FluxUnit, SpectralUnit};
use spectre::spectrum::{SpectralAxis, Spectrum};

use crate::error::KinemaError;
use crate::geometry::coords::SurfaceSide;
use crate::geometry::coords::{CylindricalCoord, SkyOffset, SkyPlaneAu};
use crate::geometry::coords::{wrap_angle_2pi, wrap_angle_pi};
use crate::geometry::projection::RayIntersection;
use crate::geometry::projection::SkyDeprojection;
use crate::geometry::velocity::VelocityField;

/// Which emitting surface layer to sample when building a [`DeprojectedGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SurfaceSelection {
    /// Intersect the specified side ([`SurfaceSide::Upper`] or [`SurfaceSide::Lower`]).
    Side(SurfaceSide),
    /// Select whichever of the upper or lower surface lies closest to the observer
    /// (smallest `depth_au`) at each pixel.
    #[default]
    FrontMost,
}

/// Pre-computed `(ny, nx)` deprojection of a [`SpatialWcs`] onto a 3D emitting
/// surface via any [`SkyDeprojection`].
///
/// Invalid or out-of-disk pixels have `valid[[iy, ix]] == false` and `NaN` in
/// the disk-frame coordinate arrays, while `sky_r_au` and `sky_pa_rad` remain
/// populated everywhere for sky-frame masking.
#[derive(Clone, Debug, PartialEq)]
pub struct DeprojectedGrid {
    r_au: RMatrix,
    phi_rad: RMatrix,
    z_au: RMatrix,
    depth_au: RMatrix,
    inc_rad: RMatrix,
    pa_rad: RMatrix,
    side_upper: BMatrix,
    sky_r_au: RMatrix,
    sky_pa_rad: RMatrix,
    valid: BMatrix,
    distance_pc: Option<f64>,
}

impl DeprojectedGrid {
    /// Deprojects every pixel `(iy, ix)` of a `(ny, nx)` [`SpatialWcs`] grid
    /// through `geometry` using standard East-left, North-up sky orientation.
    ///
    /// For celestial WCS units ([`SpatialAxisUnit::Deg`] and
    /// [`SpatialAxisUnit::Arcsec`]), `distance_pc` is required to convert sky
    /// offsets to $\mathrm{au}$. For [`SpatialAxisUnit::Au`], `distance_pc` is
    /// optional unless `geometry.center()` is nonzero; positive `cdelt1` is
    /// mapped to West-increasing Cartesian $+x$ so `east_au = -x_coord`, while
    /// negative `cdelt1` uses `east_au = +x_coord`.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidProfile`] if `ny == 0` or `nx == 0`,
    /// [`KinemaError::InvalidDistance`] if `distance_pc` is missing for an
    /// angular WCS or non-positive/non-finite, or propagates
    /// [`spectre::cube::CubeError::InvalidWcs`] from `wcs.validate()`.
    pub fn from_wcs(
        wcs: &SpatialWcs,
        ny: usize,
        nx: usize,
        distance_pc: Option<f64>,
        geometry: &impl SkyDeprojection,
        selection: SurfaceSelection,
    ) -> Result<Self, KinemaError> {
        if ny == 0 || nx == 0 {
            return Err(KinemaError::InvalidProfile(
                "deprojected grid dimensions must be nonzero",
            ));
        }
        wcs.validate()?;
        if let Some(dist) = distance_pc
            && (!dist.is_finite() || dist <= 0.0)
        {
            return Err(KinemaError::InvalidDistance { distance_pc: dist });
        }

        let center = geometry.center();
        let center_au = match wcs.unit {
            SpatialAxisUnit::Deg | SpatialAxisUnit::Arcsec => {
                let dist = distance_pc.ok_or(KinemaError::InvalidDistance {
                    distance_pc: f64::NAN,
                })?;
                center.to_physical_au(dist)?
            }
            SpatialAxisUnit::Au => {
                if center == SkyOffset::ZERO {
                    SkyPlaneAu::ZERO
                } else {
                    let dist = distance_pc.ok_or(KinemaError::InvalidDistance {
                        distance_pc: f64::NAN,
                    })?;
                    center.to_physical_au(dist)?
                }
            }
        };

        let mut r_au = RMatrix::from_elem((ny, nx), f64::NAN);
        let mut phi_rad = RMatrix::from_elem((ny, nx), f64::NAN);
        let mut z_au = RMatrix::from_elem((ny, nx), f64::NAN);
        let mut depth_au = RMatrix::from_elem((ny, nx), f64::NAN);
        let mut inc_rad = RMatrix::from_elem((ny, nx), f64::NAN);
        let mut pa_rad = RMatrix::from_elem((ny, nx), f64::NAN);
        let mut side_upper = BMatrix::from_elem((ny, nx), true);
        let mut sky_r_au = RMatrix::zeros((ny, nx));
        let mut sky_pa_rad = RMatrix::zeros((ny, nx));
        let mut valid = BMatrix::from_elem((ny, nx), false);

        for iy in 0..ny {
            for ix in 0..nx {
                let sky = pixel_sky_plane_au(wcs, iy, ix, distance_pc, center_au)?;
                sky_r_au[[iy, ix]] = sky.radius_au();
                sky_pa_rad[[iy, ix]] = sky.position_angle().as_rad();

                let hit = match selection {
                    SurfaceSelection::Side(side) => geometry.deproject_sky(sky, side),
                    SurfaceSelection::FrontMost => geometry.visible_intersection_sky(sky),
                };
                if let Some(hit) = hit {
                    r_au[[iy, ix]] = hit.coord.r_au;
                    phi_rad[[iy, ix]] = hit.coord.phi.as_rad();
                    z_au[[iy, ix]] = hit.coord.z_au;
                    depth_au[[iy, ix]] = hit.depth_au;
                    inc_rad[[iy, ix]] = hit.inc.as_rad();
                    pa_rad[[iy, ix]] = hit.pa.as_rad();
                    side_upper[[iy, ix]] = hit.side == SurfaceSide::Upper;
                    valid[[iy, ix]] = true;
                }
            }
        }

        Ok(Self {
            r_au,
            phi_rad,
            z_au,
            depth_au,
            inc_rad,
            pa_rad,
            side_upper,
            sky_r_au,
            sky_pa_rad,
            valid,
            distance_pc,
        })
    }

    /// Spatial shape `(ny, nx)`.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        self.r_au.dim()
    }

    /// Deprojected cylindrical radii $R$ in $\mathrm{au}$ (`NaN` where invalid).
    #[must_use]
    pub const fn r_au(&self) -> &RMatrix {
        &self.r_au
    }

    /// Deprojected disk azimuths $\phi \in (-\pi, \pi]$ in $\mathrm{rad}$ (`NaN` where invalid).
    #[must_use]
    pub const fn phi_rad(&self) -> &RMatrix {
        &self.phi_rad
    }

    /// Emitting surface heights $z$ in $\mathrm{au}$ (`NaN` where invalid).
    #[must_use]
    pub const fn z_au(&self) -> &RMatrix {
        &self.z_au
    }

    /// Line-of-sight coordinates $z_{\mathrm{away}}$ in $\mathrm{au}$ (`NaN` where invalid).
    #[must_use]
    pub const fn depth_au(&self) -> &RMatrix {
        &self.depth_au
    }

    /// Local signed inclination $i(R)$ in $\mathrm{rad}$ (`NaN` where invalid).
    #[must_use]
    pub const fn inc_rad(&self) -> &RMatrix {
        &self.inc_rad
    }

    /// Local position angle $\mathrm{PA}(R)$ in $\mathrm{rad}$ (`NaN` where invalid).
    #[must_use]
    pub const fn pa_rad(&self) -> &RMatrix {
        &self.pa_rad
    }

    /// Centered sky-plane radial distance $r_{\mathrm{sky}}$ in $\mathrm{au}$.
    #[must_use]
    pub const fn sky_r_au(&self) -> &RMatrix {
        &self.sky_r_au
    }

    /// Centered sky-plane position angle $\mathrm{PA}_{\mathrm{sky}} \in [0, 2\pi)$ in $\mathrm{rad}$.
    #[must_use]
    pub const fn sky_pa_rad(&self) -> &RMatrix {
        &self.sky_pa_rad
    }

    /// Boolean validity mask (`true` = pixel intersected the emitting surface within $R_{\max}$).
    #[must_use]
    pub const fn valid(&self) -> &BMatrix {
        &self.valid
    }

    /// Source distance in $\mathrm{pc}$ used to build this grid, if provided.
    #[must_use]
    pub const fn distance_pc(&self) -> Option<f64> {
        self.distance_pc
    }

    /// Reconstructs the [`RayIntersection`] at pixel `(iy, ix)`, or `None` if
    /// invalid.
    #[must_use]
    pub fn hit_at(&self, iy: usize, ix: usize) -> Option<RayIntersection> {
        if !self.valid[[iy, ix]] {
            return None;
        }
        Some(RayIntersection {
            coord: CylindricalCoord {
                r_au: self.r_au[[iy, ix]],
                phi: Angle::from_rad(self.phi_rad[[iy, ix]]),
                z_au: self.z_au[[iy, ix]],
            },
            depth_au: self.depth_au[[iy, ix]],
            side: if self.side_upper[[iy, ix]] {
                SurfaceSide::Upper
            } else {
                SurfaceSide::Lower
            },
            inc: Angle::from_rad(self.inc_rad[[iy, ix]]),
            pa: Angle::from_rad(self.pa_rad[[iy, ix]]),
        })
    }
}

/// Coordinate frame in which a [`RegionMask`] evaluates radial and azimuthal cuts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MaskFrame {
    /// Deprojected disk cylindrical coordinates $(R, \phi)$.
    #[default]
    Disk,
    /// Sky-plane polar coordinates $(r_{\mathrm{sky}}, \mathrm{PA}_{\mathrm{sky}})$
    /// relative to the disk center.
    Sky,
}

/// Azimuthal wedge selection in disk azimuth $\phi$ or sky $\mathrm{PA}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AzimuthWedge {
    /// Lower angular bound of the wedge.
    pub min: Angle,
    /// Upper angular bound of the wedge. If `min > max` (with
    /// `symmetric_abs == false`), the wedge wraps across the branch cut.
    pub max: Angle,
    /// When `true`, compare $\lvert\phi\rvert \in [0, \pi]$ (symmetric across
    /// the major axis).
    pub symmetric_abs: bool,
    /// When `true`, exclude pixels inside the wedge instead of including them.
    pub exclude: bool,
}

impl AzimuthWedge {
    /// Constructs an inclusive azimuthal wedge `[min, max]`.
    #[must_use]
    pub const fn include(min: Angle, max: Angle) -> Self {
        Self {
            min,
            max,
            symmetric_abs: false,
            exclude: false,
        }
    }

    fn matches(self, angle_rad: f64, frame: MaskFrame) -> bool {
        let inside = if self.symmetric_abs {
            let abs_ang = wrap_angle_pi(Angle::from_rad(angle_rad)).as_rad().abs();
            let lo = self.min.as_rad().abs().min(self.max.as_rad().abs());
            let hi = self.min.as_rad().abs().max(self.max.as_rad().abs());
            abs_ang >= lo && abs_ang <= hi
        } else {
            let (ang, lo, hi) = match frame {
                MaskFrame::Disk => (
                    wrap_angle_pi(Angle::from_rad(angle_rad)).as_rad(),
                    wrap_angle_pi(self.min).as_rad(),
                    wrap_angle_pi(self.max).as_rad(),
                ),
                MaskFrame::Sky => (
                    wrap_angle_2pi(Angle::from_rad(angle_rad)).as_rad(),
                    wrap_angle_2pi(self.min).as_rad(),
                    wrap_angle_2pi(self.max).as_rad(),
                ),
            };
            if lo <= hi {
                ang >= lo && ang <= hi
            } else {
                ang >= lo || ang <= hi
            }
        };
        if self.exclude { !inside } else { inside }
    }
}

/// Spatial region selector combining radial bounds (such as an inner working
/// angle), azimuthal wedges, and an optional caller-supplied boolean mask
/// (`true` = included pixel).
#[derive(Clone, Debug, Default)]
pub struct RegionMask<'a> {
    /// Coordinate frame for radial and azimuthal bounds.
    pub frame: MaskFrame,
    /// Optional inner radial bound $r_{\min}$ in $\mathrm{au}$.
    pub r_min_au: Option<f64>,
    /// Optional outer radial bound $r_{\max}$ in $\mathrm{au}$.
    pub r_max_au: Option<f64>,
    /// When `true`, exclude pixels inside `[r_min_au, r_max_au]` instead of
    /// including them.
    pub exclude_radial: bool,
    /// Optional azimuthal wedge cut.
    pub wedge: Option<AzimuthWedge>,
    /// Optional `(ny, nx)` boolean inclusion mask (`true` = included pixel).
    pub included_mask: Option<&'a BMatrix>,
}

impl RegionMask<'_> {
    /// Evaluates the combined spatial inclusion mask (`true` = included pixel)
    /// over `grid`.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidProfile`] if `included_mask` does not
    /// match `grid.shape()` or if radial bounds are non-finite or inverted.
    pub fn evaluate(&self, grid: &DeprojectedGrid) -> Result<BMatrix, KinemaError> {
        let shape = grid.shape();
        if let Some(user) = self.included_mask
            && user.dim() != shape
        {
            return Err(KinemaError::InvalidProfile(
                "user included_mask shape does not match deprojected grid",
            ));
        }
        if let Some(r_min) = self.r_min_au
            && (!r_min.is_finite() || r_min < 0.0)
        {
            return Err(KinemaError::InvalidProfile(
                "region mask r_min_au must be nonnegative and finite",
            ));
        }
        if let Some(r_max) = self.r_max_au
            && (!r_max.is_finite() || r_max < 0.0)
        {
            return Err(KinemaError::InvalidProfile(
                "region mask r_max_au must be nonnegative and finite",
            ));
        }
        if let (Some(lo), Some(hi)) = (self.r_min_au, self.r_max_au)
            && lo > hi
        {
            return Err(KinemaError::InvalidProfile(
                "region mask r_min_au must not exceed r_max_au",
            ));
        }

        let (ny, nx) = shape;
        let mut out = BMatrix::from_elem((ny, nx), false);
        for iy in 0..ny {
            for ix in 0..nx {
                if self.frame == MaskFrame::Disk && !grid.valid[[iy, ix]] {
                    continue;
                }
                if let Some(user) = self.included_mask
                    && !user[[iy, ix]]
                {
                    continue;
                }
                let (rad, ang) = match self.frame {
                    MaskFrame::Disk => (grid.r_au[[iy, ix]], grid.phi_rad[[iy, ix]]),
                    MaskFrame::Sky => (grid.sky_r_au[[iy, ix]], grid.sky_pa_rad[[iy, ix]]),
                };

                let in_r = self.r_min_au.is_none_or(|lo| rad >= lo)
                    && self.r_max_au.is_none_or(|hi| rad <= hi);
                let pass_r = if self.exclude_radial { !in_r } else { in_r };
                if !pass_r {
                    continue;
                }
                if let Some(wedge) = self.wedge
                    && !wedge.matches(ang, self.frame)
                {
                    continue;
                }
                out[[iy, ix]] = true;
            }
        }
        Ok(out)
    }
}

/// Summary statistic for 2D radial and azimuthal disk profiles.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ProfileStatistic {
    /// Sample mean with population standard deviation (scaled by
    /// $1 / \sqrt{N_{\mathrm{ind}}}$ when beam-correlated uncertainties are
    /// requested).
    #[default]
    Mean,
    /// Sample median with population standard deviation (scaled by
    /// $1 / \sqrt{N_{\mathrm{ind}}}$ when beam-correlated uncertainties are
    /// requested).
    Median,
    /// Sample median with asymmetric lower/upper percentile bounds (`low`,
    /// `high` in $(0, 100)$, for example `16.0` and `84.0`).
    Percentiles { low: f64, high: f64 },
}

impl ProfileStatistic {
    /// Standard $16\mathrm{th}/84\mathrm{th}$ percentile statistic around the median.
    #[must_use]
    pub const fn percentiles_1sigma() -> Self {
        Self::Percentiles {
            low: 16.0,
            high: 84.0,
        }
    }
}

/// Deprojected 1D radial profile extracted from a 2D map.
#[derive(Clone, Debug, PartialEq)]
pub struct RadialProfile {
    /// Bin center radii in $\mathrm{au}$.
    pub r_au: RVector,
    /// Bin edge radii in $\mathrm{au}$ (length `r_au.len() + 1`).
    pub r_edges_au: RVector,
    /// Profile statistic per radial bin (`NaN` for empty bins).
    pub value: RVector,
    /// Lower uncertainty (or scatter) per radial bin (`NaN` for empty bins).
    pub err_low: RVector,
    /// Upper uncertainty (or scatter) per radial bin (`NaN` for empty bins).
    pub err_high: RVector,
    /// Number of finite pixels contributing to each radial bin.
    pub count: Vec<usize>,
}

/// Deprojected 1D azimuthal profile extracted from a 2D map over a radial
/// annulus.
#[derive(Clone, Debug, PartialEq)]
pub struct AzimuthalProfile {
    /// Bin center disk azimuths $\phi$.
    pub phi: Vec<Angle>,
    /// Bin edge disk azimuths (length `phi.len() + 1`).
    pub phi_edges: Vec<Angle>,
    /// Profile statistic per azimuthal bin (`NaN` for empty bins).
    pub value: RVector,
    /// Lower uncertainty (or scatter) per azimuthal bin (`NaN` for empty bins).
    pub err_low: RVector,
    /// Upper uncertainty (or scatter) per azimuthal bin (`NaN` for empty bins).
    pub err_high: RVector,
    /// Number of finite pixels contributing to each azimuthal bin.
    pub count: Vec<usize>,
}

/// Extracts a deprojected radial profile from a 2D [`Map2D`] over strictly
/// ascending radial bin edges `r_edges_au` ($\mathrm{au}$).
///
/// When `assume_correlated` is `true` and the map carries beam metadata, each
/// bin's scatter is divided by $\sqrt{\max(N_{\mathrm{pix}} / N_{\mathrm{pix/beam}}, 1)}$.
/// When `assume_correlated` is `false`, `err_low` and `err_high` report the
/// unscaled azimuthal scatter in each bin.
///
/// # Errors
/// Returns [`KinemaError::InvalidProfile`] if `map.shape() != grid.shape()`,
/// if `r_edges_au` has fewer than two strictly ascending finite edges, or if
/// `statistic` percentile bounds are invalid.
pub fn radial_profile_2d(
    map: &Map2D,
    grid: &DeprojectedGrid,
    r_edges_au: &[f64],
    region: &RegionMask<'_>,
    statistic: ProfileStatistic,
    assume_correlated: bool,
) -> Result<RadialProfile, KinemaError> {
    if map.shape() != grid.shape() {
        return Err(KinemaError::InvalidProfile(
            "map shape does not match deprojected grid",
        ));
    }
    validate_bin_edges(r_edges_au, "radial bin edges")?;
    validate_profile_statistic(statistic)?;

    let included = region.evaluate(grid)?;
    let pix_per_beam = if assume_correlated {
        map_pixels_per_beam(map, grid.distance_pc())?
    } else {
        None
    };

    let n_bins = r_edges_au.len() - 1;
    let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); n_bins];
    let (ny, nx) = map.shape();
    let data = map.data();

    for iy in 0..ny {
        for ix in 0..nx {
            if !included[[iy, ix]] || !grid.valid[[iy, ix]] {
                continue;
            }
            let val = data[[iy, ix]];
            if !val.is_finite() {
                continue;
            }
            if let Some(bin) = find_bin_index(r_edges_au, grid.r_au[[iy, ix]]) {
                buckets[bin].push(val);
            }
        }
    }

    let r_au = RVector::from_shape_fn(n_bins, |b| f64::midpoint(r_edges_au[b], r_edges_au[b + 1]));
    let mut value = RVector::from_elem(n_bins, f64::NAN);
    let mut err_low = RVector::from_elem(n_bins, f64::NAN);
    let mut err_high = RVector::from_elem(n_bins, f64::NAN);
    let mut count = Vec::with_capacity(n_bins);

    for (b, bucket) in buckets.iter_mut().enumerate() {
        count.push(bucket.len());
        if bucket.is_empty() {
            continue;
        }
        let (center_val, lo, hi) = summarize_bucket(bucket, statistic);
        let scale = pix_per_beam.map_or(1.0, |ppb| {
            let n_ind = (usize_to_f64(bucket.len()) / ppb).max(1.0);
            1.0 / n_ind.sqrt()
        });
        value[b] = center_val;
        err_low[b] = lo * scale;
        err_high[b] = hi * scale;
    }

    Ok(RadialProfile {
        r_au,
        r_edges_au: RVector::from_vec(r_edges_au.to_vec()),
        value,
        err_low,
        err_high,
        count,
    })
}

/// Extracts a deprojected azimuthal profile from a 2D [`Map2D`] over the
/// radial annulus `r_range_au = (r_min_au, r_max_au)` and strictly ascending
/// azimuth edges `phi_edges` (in radians within $[-\pi, \pi]$).
///
/// # Errors
/// Returns [`KinemaError::InvalidProfile`] if shapes mismatch, `r_min_au >= r_max_au`,
/// `phi_edges` is not strictly ascending with at least two edges, or `statistic`
/// bounds are invalid.
pub fn azimuthal_profile_2d(
    map: &Map2D,
    grid: &DeprojectedGrid,
    r_range_au: (f64, f64),
    phi_edges: &[Angle],
    region: &RegionMask<'_>,
    statistic: ProfileStatistic,
    assume_correlated: bool,
) -> Result<AzimuthalProfile, KinemaError> {
    let (r_min_au, r_max_au) = r_range_au;
    if map.shape() != grid.shape() {
        return Err(KinemaError::InvalidProfile(
            "map shape does not match deprojected grid",
        ));
    }
    if !r_min_au.is_finite() || !r_max_au.is_finite() || r_min_au < 0.0 || r_min_au >= r_max_au {
        return Err(KinemaError::InvalidProfile(
            "azimuthal profile requires finite 0 <= r_min_au < r_max_au",
        ));
    }
    let edge_rads: Vec<f64> = phi_edges.iter().map(|a| a.as_rad()).collect();
    validate_bin_edges(&edge_rads, "azimuthal bin edges")?;
    validate_profile_statistic(statistic)?;

    let included = region.evaluate(grid)?;
    let pix_per_beam = if assume_correlated {
        map_pixels_per_beam(map, grid.distance_pc())?
    } else {
        None
    };

    let n_bins = edge_rads.len() - 1;
    let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); n_bins];
    let (ny, nx) = map.shape();
    let data = map.data();

    for iy in 0..ny {
        for ix in 0..nx {
            if !included[[iy, ix]] || !grid.valid[[iy, ix]] {
                continue;
            }
            let r_val = grid.r_au[[iy, ix]];
            if r_val < r_min_au || r_val > r_max_au {
                continue;
            }
            let val = data[[iy, ix]];
            if !val.is_finite() {
                continue;
            }
            if let Some(bin) = find_bin_index(&edge_rads, grid.phi_rad[[iy, ix]]) {
                buckets[bin].push(val);
            }
        }
    }

    let phi: Vec<Angle> = (0..n_bins)
        .map(|b| Angle::from_rad(f64::midpoint(edge_rads[b], edge_rads[b + 1])))
        .collect();
    let mut value = RVector::from_elem(n_bins, f64::NAN);
    let mut err_low = RVector::from_elem(n_bins, f64::NAN);
    let mut err_high = RVector::from_elem(n_bins, f64::NAN);
    let mut count = Vec::with_capacity(n_bins);

    for (b, bucket) in buckets.iter_mut().enumerate() {
        count.push(bucket.len());
        if bucket.is_empty() {
            continue;
        }
        let (center_val, lo, hi) = summarize_bucket(bucket, statistic);
        let scale = pix_per_beam.map_or(1.0, |ppb| {
            let n_ind = (usize_to_f64(bucket.len()) / ppb).max(1.0);
            1.0 / n_ind.sqrt()
        });
        value[b] = center_val;
        err_low[b] = lo * scale;
        err_high[b] = hi * scale;
    }

    Ok(AzimuthalProfile {
        phi,
        phi_edges: phi_edges.to_vec(),
        value,
        err_low,
        err_high,
        count,
    })
}

/// Output velocity-axis resampling for [`shift_and_stack_binned`].
#[derive(Clone, Debug, Default, PartialEq)]
pub enum StackResampling {
    /// Keep the same number of uniformly spaced velocity bins spanning the
    /// native cube velocity axis.
    #[default]
    Native,
    /// Resample onto `n_channels * factor` uniformly spaced velocity bins.
    Factor(usize),
    /// Resample onto uniform bins of width `dv_ms` ($\mathrm{m\thinspace s^{-1}}$).
    SpacingMs(f64),
    /// Resample onto explicit strictly ascending bin edges in
    /// $\mathrm{m\thinspace s^{-1}}$.
    EdgesMs(Vec<f64>),
}

/// Statistic used to combine shifted pixel intensities inside each velocity bin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StackStatistic {
    /// Sample mean per velocity bin.
    #[default]
    Mean,
    /// Sample median per velocity bin.
    Median,
}

/// Uncertainty estimator for shifted-and-stacked spectra.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum StackUncertainty {
    /// Standard error on the bin mean ($\sigma_{\mathrm{bin}} / \sqrt{N_{\mathrm{bin}}}$).
    #[default]
    StandardError,
    /// Iterative sigma-clipped empirical RMS estimated across the stacked
    /// spectrum channels.
    EmpiricalSigmaClip { nsigma: f64, max_iter: usize },
}

/// Options governing velocity-aligned shift-and-stack resampling and uncertainty
/// estimation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StackOptions {
    /// Target output velocity-axis binning.
    pub resampling: StackResampling,
    /// Bin-combination statistic (`Mean` or `Median`).
    pub statistic: StackStatistic,
    /// Per-channel uncertainty estimator.
    pub uncertainty: StackUncertainty,
}

/// Collection of deprojected pixel spectra extracted from a [`SpectralCube`]
/// over one radial annulus $[r_{\min}, r_{\max}]$, sorted by disk azimuth
/// $\phi \in (-\pi, \pi]$.
///
/// Serves as the shared annular representation consumed by Keplerian
/// shift-and-stack (Step 06) and sub-channel rotation-curve inference (Step 13).
#[derive(Clone, Debug, PartialEq)]
pub struct AnnulusSpectra {
    vel_ms: RVector,
    spectra: RMatrix,
    r_au: RVector,
    phi: Vec<Angle>,
    z_au: RVector,
    inc: Vec<Angle>,
    pa: Vec<Angle>,
    side_upper: Vec<bool>,
    flux_unit: FluxUnit,
}

impl AnnulusSpectra {
    /// Extracts pixel spectra from `cube` over the deprojected radial annulus
    /// `[r_min_au, r_max_au]`, intersected with `region` and optionally thinned
    /// azimuthally to approximately `beam_spacing_bmaj` beam major axes starting
    /// deterministically at `start_phi`.
    ///
    /// Channels are ordered in strictly ascending velocity ($\mathrm{m\thinspace s^{-1}}$),
    /// and masked voxels in `cube` are represented as `NaN` so they are omitted
    /// during stacking.
    ///
    /// # Errors
    /// Returns [`KinemaError::InvalidProfile`] if the spatial shapes mismatch,
    /// if `r_min_au >= r_max_au`, if `beam_spacing_bmaj` is non-positive or
    /// requires missing beam/distance metadata, or if no unmasked pixels fall
    /// inside the annulus. Propagates [`spectre::spectrum::SpectrumError`] if
    /// the cube's spectral axis cannot be converted to $\mathrm{m\thinspace s^{-1}}$.
    pub fn extract(
        cube: &SpectralCube,
        grid: &DeprojectedGrid,
        r_min_au: f64,
        r_max_au: f64,
        region: &RegionMask<'_>,
        beam_spacing_bmaj: Option<f64>,
        start_phi: Angle,
    ) -> Result<Self, KinemaError> {
        let (n_spec, ny, nx) = cube.shape();
        if (ny, nx) != grid.shape() {
            return Err(KinemaError::InvalidProfile(
                "cube spatial shape does not match deprojected grid",
            ));
        }
        if !r_min_au.is_finite() || !r_max_au.is_finite() || r_min_au < 0.0 || r_min_au >= r_max_au
        {
            return Err(KinemaError::InvalidProfile(
                "annulus extraction requires finite 0 <= r_min_au < r_max_au",
            ));
        }
        if let Some(spacing) = beam_spacing_bmaj
            && (!spacing.is_finite() || spacing <= 0.0)
        {
            return Err(KinemaError::InvalidProfile(
                "beam_spacing_bmaj must be positive and finite",
            ));
        }

        let (vel_ms, reversed) = cube_velocity_axis_ms(cube)?;
        let included = region.evaluate(grid)?;

        let mut pixels: Vec<(usize, usize, f64)> = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                if !included[[iy, ix]] || !grid.valid[[iy, ix]] {
                    continue;
                }
                let rad = grid.r_au[[iy, ix]];
                if rad < r_min_au || rad > r_max_au {
                    continue;
                }
                let has_finite = (0..n_spec).any(|k| !cube.is_masked(k, iy, ix));
                if has_finite {
                    pixels.push((iy, ix, grid.phi_rad[[iy, ix]]));
                }
            }
        }
        if pixels.is_empty() {
            return Err(KinemaError::InvalidProfile(
                "no unmasked pixels fall inside the requested annulus",
            ));
        }

        pixels.sort_by(|a, b| a.2.total_cmp(&b.2));

        if let Some(spacing) = beam_spacing_bmaj {
            let bmaj_au = cube_beam_major_au(cube, grid.distance_pc())?.ok_or(
                KinemaError::InvalidProfile(
                    "beam_spacing_bmaj requires beam metadata and valid distance_pc",
                ),
            )?;
            pixels = thin_pixels_by_beam(pixels, grid, bmaj_au * spacing, start_phi);
        }

        let n_pix = pixels.len();
        let data = cube.data();
        let mut spectra = RMatrix::from_elem((n_pix, n_spec), f64::NAN);
        let mut r_au = RVector::zeros(n_pix);
        let mut phi = Vec::with_capacity(n_pix);
        let mut z_au = RVector::zeros(n_pix);
        let mut inc = Vec::with_capacity(n_pix);
        let mut pa = Vec::with_capacity(n_pix);
        let mut side_upper = Vec::with_capacity(n_pix);

        for (p, &(iy, ix, phi_val)) in pixels.iter().enumerate() {
            r_au[p] = grid.r_au[[iy, ix]];
            phi.push(Angle::from_rad(phi_val));
            z_au[p] = grid.z_au[[iy, ix]];
            inc.push(Angle::from_rad(grid.inc_rad[[iy, ix]]));
            pa.push(Angle::from_rad(grid.pa_rad[[iy, ix]]));
            side_upper.push(grid.side_upper[[iy, ix]]);

            for k_out in 0..n_spec {
                let k_src = if reversed { n_spec - 1 - k_out } else { k_out };
                if !cube.is_masked(k_src, iy, ix) {
                    spectra[[p, k_out]] = data[[k_src, iy, ix]];
                }
            }
        }

        Ok(Self {
            vel_ms,
            spectra,
            r_au,
            phi,
            z_au,
            inc,
            pa,
            side_upper,
            flux_unit: cube.flux_unit(),
        })
    }

    /// Number of extracted pixels in this annulus.
    #[must_use]
    pub fn n_pixels(&self) -> usize {
        self.spectra.nrows()
    }

    /// Number of spectral channels.
    #[must_use]
    pub fn n_channels(&self) -> usize {
        self.vel_ms.len()
    }

    /// Ascending velocity channel centers in $\mathrm{m\thinspace s^{-1}}$.
    #[must_use]
    pub const fn vel_ms(&self) -> &RVector {
        &self.vel_ms
    }

    /// `(n_pixels, n_channels)` intensity matrix (`NaN` for masked voxels).
    #[must_use]
    pub const fn spectra(&self) -> &RMatrix {
        &self.spectra
    }

    /// Pixel cylindrical radii $R$ in $\mathrm{au}$.
    #[must_use]
    pub const fn r_au(&self) -> &RVector {
        &self.r_au
    }

    /// Pixel disk azimuths $\phi \in (-\pi, \pi]$.
    #[must_use]
    pub fn phi(&self) -> &[Angle] {
        &self.phi
    }

    /// Pixel emitting surface heights $z$ in $\mathrm{au}$.
    #[must_use]
    pub const fn z_au(&self) -> &RVector {
        &self.z_au
    }

    /// Pixel local signed inclinations $i(R)$.
    #[must_use]
    pub fn inc(&self) -> &[Angle] {
        &self.inc
    }

    /// Flux unit inherited from the source [`SpectralCube`].
    #[must_use]
    pub const fn flux_unit(&self) -> FluxUnit {
        self.flux_unit
    }

    /// Shifts every pixel spectrum by its modeled line-of-sight velocity offset
    /// $v_{\mathrm{los}}(R, \phi, z) - v_{\mathrm{sys}}$ from `velocity_field`
    /// and stacks them into a single aligned [`Spectrum`].
    ///
    /// # Errors
    /// Propagates errors from target velocity-grid construction and
    /// [`shift_and_stack_binned`].
    pub fn shift_and_stack(
        &self,
        velocity_field: &impl VelocityField,
        v_sys_ms: f64,
        options: &StackOptions,
    ) -> Result<Spectrum, KinemaError> {
        let mut shifts = Vec::with_capacity(self.n_pixels());
        for p in 0..self.n_pixels() {
            let hit = RayIntersection {
                coord: CylindricalCoord {
                    r_au: self.r_au[p],
                    phi: self.phi[p],
                    z_au: self.z_au[p],
                },
                depth_au: 0.0,
                side: if self.side_upper[p] {
                    SurfaceSide::Upper
                } else {
                    SurfaceSide::Lower
                },
                inc: self.inc[p],
                pa: self.pa[p],
            };
            shifts.push(velocity_field.los_velocity_at(hit, v_sys_ms) - v_sys_ms);
        }
        let vel_slice = self.vel_ms.as_slice().ok_or(KinemaError::InvalidProfile(
            "annulus velocity axis must be contiguous",
        ))?;
        let edges = build_target_edges(vel_slice, &options.resampling)?;
        shift_and_stack_binned(
            vel_slice,
            &self.spectra,
            &shifts,
            &edges,
            options.statistic,
            options.uncertainty,
            self.flux_unit,
        )
    }

    /// Shifts every pixel spectrum by a projected harmonic velocity
    /// $\Delta v(\phi) = v_{\mathrm{rot,proj}} \cos\phi + v_{\mathrm{rad,proj}} \sin\phi$
    /// in $\mathrm{m\thinspace s^{-1}}$ and stacks them into an aligned
    /// [`Spectrum`].
    ///
    /// # Errors
    /// Propagates errors from target velocity-grid construction and
    /// [`shift_and_stack_binned`].
    pub fn shift_and_stack_harmonic(
        &self,
        v_rot_proj_ms: f64,
        v_rad_proj_ms: f64,
        options: &StackOptions,
    ) -> Result<Spectrum, KinemaError> {
        let shifts: Vec<f64> = self
            .phi
            .iter()
            .map(|&phi| {
                let (sin_phi, cos_phi) = phi.as_rad().sin_cos();
                v_rot_proj_ms * cos_phi + v_rad_proj_ms * sin_phi
            })
            .collect();
        let vel_slice = self.vel_ms.as_slice().ok_or(KinemaError::InvalidProfile(
            "annulus velocity axis must be contiguous",
        ))?;
        let edges = build_target_edges(vel_slice, &options.resampling)?;
        shift_and_stack_binned(
            vel_slice,
            &self.spectra,
            &shifts,
            &edges,
            options.statistic,
            options.uncertainty,
            self.flux_unit,
        )
    }
}

/// Shifts a single 1D spectrum sampled on strictly ascending `vel_ms` by
/// `-shift_ms` via linear interpolation, evaluating $S_{\mathrm{shifted}}(v) = S(v + \Delta v)$
/// at each channel of `vel_ms`.
///
/// Channels whose shifted source coordinate falls outside
/// `[vel_ms[0], vel_ms[last]]` or brackets a non-finite value return `NaN`.
#[must_use]
pub fn shift_spectrum_linear(vel_ms: &[f64], flux: &[f64], shift_ms: f64) -> Vec<f64> {
    let n = vel_ms.len();
    if n == 0 || flux.len() != n || !shift_ms.is_finite() {
        return vec![f64::NAN; n];
    }
    let mut out = vec![f64::NAN; n];
    if n == 1 {
        if shift_ms == 0.0 && flux[0].is_finite() {
            out[0] = flux[0];
        }
        return out;
    }

    let v_min = vel_ms[0];
    let v_max = vel_ms[n - 1];
    for (idx, &v_target) in vel_ms.iter().enumerate() {
        let v_src = v_target + shift_ms;
        if v_src < v_min || v_src > v_max {
            continue;
        }
        let cell = vel_ms
            .partition_point(|&v| v <= v_src)
            .saturating_sub(1)
            .min(n - 2);
        let f0 = flux[cell];
        let f1 = flux[cell + 1];
        if !f0.is_finite() || !f1.is_finite() {
            continue;
        }
        let frac = (v_src - vel_ms[cell]) / (vel_ms[cell + 1] - vel_ms[cell]);
        out[idx] = f0 + frac * (f1 - f0);
    }
    out
}

/// Shared sub-channel shift-and-stack binning kernel: shifts each pixel's
/// velocity samples to $v_{p,k}^{\prime} = v_k - \Delta v_p$, bins all finite
/// samples into `target_edges_ms`, and returns an aligned [`Spectrum`] with
/// per-channel uncertainties and empty-bin masks (`true` = empty/excluded).
///
/// # Errors
/// Returns [`KinemaError::InvalidProfile`] if `vel_ms`, `spectra`, `shifts_ms`,
/// or `target_edges_ms` have incompatible or invalid dimensions, or propagates
/// [`spectre::spectrum::SpectrumError`] from [`SpectralAxis`] / [`Spectrum`].
pub fn shift_and_stack_binned(
    vel_ms: &[f64],
    spectra: &RMatrix,
    shifts_ms: &[f64],
    target_edges_ms: &[f64],
    statistic: StackStatistic,
    uncertainty: StackUncertainty,
    flux_unit: FluxUnit,
) -> Result<Spectrum, KinemaError> {
    let (n_pix, n_chan) = spectra.dim();
    if n_pix == 0 || n_chan == 0 || vel_ms.len() != n_chan || shifts_ms.len() != n_pix {
        return Err(KinemaError::InvalidProfile(
            "mismatched dimensions in shift_and_stack_binned",
        ));
    }
    validate_bin_edges(target_edges_ms, "target velocity bin edges")?;

    let n_bins = target_edges_ms.len() - 1;
    let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); n_bins];

    for p in 0..n_pix {
        let dv = shifts_ms[p];
        if !dv.is_finite() {
            continue;
        }
        for k in 0..n_chan {
            let val = spectra[[p, k]];
            if !val.is_finite() {
                continue;
            }
            let v_shifted = vel_ms[k] - dv;
            if let Some(bin) = find_bin_index(target_edges_ms, v_shifted) {
                buckets[bin].push(val);
            }
        }
    }

    let mut flux = RVector::zeros(n_bins);
    let mut err = RVector::zeros(n_bins);
    let mut mask = BVector::from_elem(n_bins, false);

    for (b, bucket) in buckets.iter_mut().enumerate() {
        if bucket.is_empty() {
            mask[b] = true;
            continue;
        }
        let (mean_val, pop_std) = mean_and_pop_std(bucket);
        flux[b] = match statistic {
            StackStatistic::Mean => mean_val,
            StackStatistic::Median => median_sorted(bucket),
        };
        err[b] = pop_std / usize_to_f64(bucket.len()).sqrt();
    }

    if let StackUncertainty::EmpiricalSigmaClip { nsigma, max_iter } = uncertainty {
        let rms = estimate_empirical_rms(&flux, &mask, nsigma, max_iter)?;
        for b in 0..n_bins {
            err[b] = if mask[b] { 0.0 } else { rms };
        }
    }

    let edges = RVector::from_vec(target_edges_ms.to_vec());
    let axis = SpectralAxis::from_edges(edges, SpectralUnit::MetersPerSecond)?;
    let spec = Spectrum::new(axis, flux, flux_unit)?
        .with_uncertainty(err)?
        .with_mask(mask)?;
    Ok(spec)
}

/// Extracts and velocity-aligns shifted-and-stacked spectra across every radial
/// annulus defined by `r_edges_au` ($\mathrm{au}$).
///
/// Annuli containing no unmasked pixels return `None` in their corresponding
/// entry rather than aborting the radial profile. For per-annulus beam-thinned
/// extraction, call [`AnnulusSpectra::extract`] followed by
/// [`AnnulusSpectra::shift_and_stack`].
///
/// # Errors
/// Returns [`KinemaError::InvalidProfile`] if `r_edges_au` is invalid or if a
/// non-empty annulus fails stacking.
pub fn radial_spectra(
    cube: &SpectralCube,
    grid: &DeprojectedGrid,
    velocity_field: &impl VelocityField,
    v_sys_ms: f64,
    r_edges_au: &[f64],
    region: &RegionMask<'_>,
    options: &StackOptions,
) -> Result<Vec<Option<Spectrum>>, KinemaError> {
    validate_bin_edges(r_edges_au, "radial bin edges")?;
    let n_bins = r_edges_au.len() - 1;
    let mut out = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let r_lo = r_edges_au[b];
        let r_hi = r_edges_au[b + 1];
        match AnnulusSpectra::extract(cube, grid, r_lo, r_hi, region, None, Angle::from_rad(0.0)) {
            Ok(ann) => {
                out.push(Some(ann.shift_and_stack(
                    velocity_field,
                    v_sys_ms,
                    options,
                )?));
            }
            Err(KinemaError::InvalidProfile(
                "no unmasked pixels fall inside the requested annulus",
            )) => {
                out.push(None);
            }
            Err(err) => return Err(err),
        }
    }
    Ok(out)
}

/// Computes the annulus-area-weighted velocity-aligned average [`Spectrum`]
/// across all annuli in `r_edges_au` ($\mathrm{au}$).
///
/// Each populated annulus $i$ is weighted by its midplane area
/// $w_i = \pi (r_{i+1}^2 - r_i^2)$. When the cube carries beam metadata,
/// annulus uncertainties are scaled to account for beam correlation
/// ($\sigma_i \leftarrow \sigma_{\mathrm{bin},i} \sqrt{N_{\mathrm{pix},i} / N_{\mathrm{ind},i}}$
/// where $N_{\mathrm{ind},i} = \max(N_{\mathrm{pix},i} / N_{\mathrm{pix/beam}}, 1)$).
///
/// # Errors
/// Returns [`KinemaError::InvalidProfile`] if `r_edges_au` is invalid or if no
/// annulus contains valid pixels.
pub fn average_disk_spectrum(
    cube: &SpectralCube,
    grid: &DeprojectedGrid,
    velocity_field: &impl VelocityField,
    v_sys_ms: f64,
    r_edges_au: &[f64],
    region: &RegionMask<'_>,
    options: &StackOptions,
) -> Result<Spectrum, KinemaError> {
    let (spec, _) = combine_disk_annuli(
        cube,
        grid,
        velocity_field,
        v_sys_ms,
        r_edges_au,
        region,
        options,
    )?;
    Ok(spec)
}

/// Computes the velocity-aligned disk-integrated flux-density [`Spectrum`] by
/// multiplying [`average_disk_spectrum`] by the total number of beams
/// $N_{\mathrm{beams}} = N_{\mathrm{pix,tot}} / N_{\mathrm{pix/beam}}$ covered
/// by the included annuli.
///
/// Converts [`FluxUnit::JyPerBeam`] to [`FluxUnit::Jy`] and
/// [`FluxUnit::MilliJyPerBeam`] to [`FluxUnit::MilliJy`].
///
/// # Errors
/// Returns [`KinemaError::InvalidProfile`] if the cube lacks beam metadata, if
/// `distance_pc` is unavailable for an `Au` WCS, if the cube flux unit is not
/// per-beam, or if no annulus contains valid pixels.
pub fn integrated_disk_spectrum(
    cube: &SpectralCube,
    grid: &DeprojectedGrid,
    velocity_field: &impl VelocityField,
    v_sys_ms: f64,
    r_edges_au: &[f64],
    region: &RegionMask<'_>,
    options: &StackOptions,
) -> Result<Spectrum, KinemaError> {
    let target_unit = match cube.flux_unit() {
        FluxUnit::JyPerBeam => FluxUnit::Jy,
        FluxUnit::MilliJyPerBeam => FluxUnit::MilliJy,
        _ => {
            return Err(KinemaError::InvalidProfile(
                "integrated_disk_spectrum requires Jy/beam or mJy/beam cube flux units",
            ));
        }
    };
    let pix_per_beam =
        cube_pixels_per_beam(cube, grid.distance_pc())?.ok_or(KinemaError::InvalidProfile(
            "integrated_disk_spectrum requires beam metadata on the spectral cube",
        ))?;
    let (avg, total_pixels) = combine_disk_annuli(
        cube,
        grid,
        velocity_field,
        v_sys_ms,
        r_edges_au,
        region,
        options,
    )?;
    let n_beams = usize_to_f64(total_pixels) / pix_per_beam;
    let flux = avg.flux() * n_beams;
    let axis = avg.spectral_axis().clone();
    let mut spec = Spectrum::new(axis, flux, target_unit)?;
    if let Some(unc) = avg.uncertainty() {
        spec = spec.with_uncertainty(unc * n_beams)?;
    }
    if let Some(mask) = avg.mask() {
        spec = spec.with_mask(mask.clone())?;
    }
    Ok(spec)
}

fn combine_disk_annuli(
    cube: &SpectralCube,
    grid: &DeprojectedGrid,
    velocity_field: &impl VelocityField,
    v_sys_ms: f64,
    r_edges_au: &[f64],
    region: &RegionMask<'_>,
    options: &StackOptions,
) -> Result<(Spectrum, usize), KinemaError> {
    validate_bin_edges(r_edges_au, "radial bin edges")?;
    let pix_per_beam = cube_pixels_per_beam(cube, grid.distance_pc())?;

    let n_annuli = r_edges_au.len() - 1;
    let mut ann_spectra: Vec<Spectrum> = Vec::new();
    let mut weights: Vec<f64> = Vec::new();
    let mut corr_scales: Vec<f64> = Vec::new();
    let mut total_pixels: usize = 0;

    for b in 0..n_annuli {
        let r_lo = r_edges_au[b];
        let r_hi = r_edges_au[b + 1];
        let ann = match AnnulusSpectra::extract(
            cube,
            grid,
            r_lo,
            r_hi,
            region,
            None,
            Angle::from_rad(0.0),
        ) {
            Ok(ann) => ann,
            Err(KinemaError::InvalidProfile(
                "no unmasked pixels fall inside the requested annulus",
            )) => continue,
            Err(err) => return Err(err),
        };
        let n_pix = ann.n_pixels();
        total_pixels += n_pix;
        let spec = ann.shift_and_stack(velocity_field, v_sys_ms, options)?;
        let area = PI * (r_hi * r_hi - r_lo * r_lo);
        let corr = match (options.uncertainty, pix_per_beam) {
            (StackUncertainty::StandardError, Some(ppb)) => {
                let n_pix_f = usize_to_f64(n_pix);
                let n_ind = (n_pix_f / ppb).max(1.0);
                (n_pix_f / n_ind).sqrt()
            }
            _ => 1.0,
        };
        ann_spectra.push(spec);
        weights.push(area);
        corr_scales.push(corr);
    }

    if ann_spectra.is_empty() {
        return Err(KinemaError::InvalidProfile(
            "no annuli contain unmasked pixels",
        ));
    }

    let axis = ann_spectra[0].spectral_axis().clone();
    let n_bins = axis.len();
    let mut flux = RVector::zeros(n_bins);
    let mut err = RVector::zeros(n_bins);
    let mut mask = BVector::from_elem(n_bins, false);

    for k in 0..n_bins {
        let mut w_sum = 0.0;
        let mut f_acc = 0.0;
        let mut var_acc = 0.0;
        for (idx, spec) in ann_spectra.iter().enumerate() {
            if spec.mask().is_some_and(|m| m[k]) {
                continue;
            }
            let w = weights[idx];
            w_sum += w;
            f_acc += w * spec.flux()[k];
            let sigma = spec.uncertainty().map_or(0.0, |u| u[k]) * corr_scales[idx];
            var_acc += (w * sigma) * (w * sigma);
        }
        if w_sum > 0.0 {
            flux[k] = f_acc / w_sum;
            err[k] = var_acc.sqrt() / w_sum;
        } else {
            mask[k] = true;
        }
    }

    if let StackUncertainty::EmpiricalSigmaClip { nsigma, max_iter } = options.uncertainty {
        let rms = estimate_empirical_rms(&flux, &mask, nsigma, max_iter)?;
        for k in 0..n_bins {
            err[k] = if mask[k] { 0.0 } else { rms };
        }
    }

    let spec = Spectrum::new(axis, flux, cube.flux_unit())?
        .with_uncertainty(err)?
        .with_mask(mask)?;
    Ok((spec, total_pixels))
}

fn pixel_sky_plane_au(
    wcs: &SpatialWcs,
    iy: usize,
    ix: usize,
    distance_pc: Option<f64>,
    center_au: SkyPlaneAu,
) -> Result<SkyPlaneAu, KinemaError> {
    let x_raw = (usize_to_f64(ix + 1) - wcs.crpix1) * wcs.cdelt1;
    let y_raw = (usize_to_f64(iy + 1) - wcs.crpix2) * wcs.cdelt2;
    let (east_au, north_au) = match wcs.unit {
        SpatialAxisUnit::Deg => {
            let dist = distance_pc.ok_or(KinemaError::InvalidDistance {
                distance_pc: f64::NAN,
            })?;
            (
                Angle::from_deg(x_raw).as_arcsec() * dist - center_au.east_au,
                Angle::from_deg(y_raw).as_arcsec() * dist - center_au.north_au,
            )
        }
        SpatialAxisUnit::Arcsec => {
            let dist = distance_pc.ok_or(KinemaError::InvalidDistance {
                distance_pc: f64::NAN,
            })?;
            (
                x_raw * dist - center_au.east_au,
                y_raw * dist - center_au.north_au,
            )
        }
        SpatialAxisUnit::Au => {
            let x_au = wcs.x_coord(ix);
            let y_au = wcs.y_coord(iy);
            // Standard East-left sky orientation: cdelt1 < 0 is East-positive,
            // while cdelt1 > 0 is right-handed Cartesian West-positive (+x right).
            let east = if wcs.cdelt1 < 0.0 { x_au } else { -x_au };
            (east - center_au.east_au, y_au - center_au.north_au)
        }
    };
    Ok(SkyPlaneAu::new(east_au, north_au))
}

fn cube_velocity_axis_ms(cube: &SpectralCube) -> Result<(RVector, bool), KinemaError> {
    let axis = cube
        .spectral_axis()
        .to_unit(SpectralUnit::MetersPerSecond, None, None)?;
    let vals = axis.values();
    if axis.is_ascending() {
        Ok((vals.clone(), false))
    } else {
        let n = vals.len();
        let rev = RVector::from_shape_fn(n, |k| vals[n - 1 - k]);
        Ok((rev, true))
    }
}

fn common_cube_beam(cube: &SpectralCube) -> Result<Option<Beam>, KinemaError> {
    let Some(fits_beam) = cube.beam() else {
        return Ok(None);
    };
    match fits_beam {
        FitsBeam::Single(beam) => Ok(Some(*beam)),
        FitsBeam::Table(_) => Ok(Some(fits_beam.common_beam()?)),
    }
}

fn cube_pixels_per_beam(
    cube: &SpectralCube,
    distance_pc: Option<f64>,
) -> Result<Option<f64>, KinemaError> {
    let Some(beam) = common_cube_beam(cube)? else {
        return Ok(None);
    };
    if cube.spatial_wcs().unit == SpatialAxisUnit::Au && distance_pc.is_none() {
        return Ok(None);
    }
    let pix_area = cube.spatial_wcs().pixel_area(distance_pc)?;
    Ok(Some(beam.pixels_per_beam(pix_area)))
}

fn map_pixels_per_beam(map: &Map2D, distance_pc: Option<f64>) -> Result<Option<f64>, KinemaError> {
    let Some(beam) = map.beam() else {
        return Ok(None);
    };
    if map.spatial_wcs().unit == SpatialAxisUnit::Au && distance_pc.is_none() {
        return Ok(None);
    }
    let pix_area = map.spatial_wcs().pixel_area(distance_pc)?;
    Ok(Some(beam.pixels_per_beam(pix_area)))
}

fn cube_beam_major_au(
    cube: &SpectralCube,
    distance_pc: Option<f64>,
) -> Result<Option<f64>, KinemaError> {
    let Some(beam) = common_cube_beam(cube)? else {
        return Ok(None);
    };
    let Some(dist) = distance_pc else {
        return Ok(None);
    };
    Ok(Some(beam.major().as_arcsec() * dist))
}

fn thin_pixels_by_beam(
    pixels: Vec<(usize, usize, f64)>,
    grid: &DeprojectedGrid,
    arc_spacing_au: f64,
    start_phi: Angle,
) -> Vec<(usize, usize, f64)> {
    if pixels.len() <= 2 {
        return pixels;
    }
    let mean_r = pixels
        .iter()
        .map(|&(iy, ix, _)| grid.r_au[[iy, ix]])
        .sum::<f64>()
        / usize_to_f64(pixels.len());
    let mut diffs: Vec<f64> = pixels.windows(2).map(|w| w[1].2 - w[0].2).collect();
    let med_dphi = median_sorted(&mut diffs);
    if mean_r <= 0.0 || med_dphi <= 0.0 {
        return pixels;
    }
    let raw_step = (arc_spacing_au / (mean_r * med_dphi)).floor();
    if !raw_step.is_finite() || raw_step < 2.0 {
        return pixels;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let step = (raw_step as usize).max(1);
    if step <= 1 {
        return pixels;
    }

    let target = wrap_angle_pi(start_phi).as_rad();
    let start_idx = pixels
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (a.2 - target).abs().total_cmp(&(b.2 - target).abs()))
        .map_or(0, |(idx, _)| idx);

    let n = pixels.len();
    let mut selected = Vec::with_capacity(n.div_ceil(step));
    let mut offset = 0;
    while offset < n {
        selected.push(pixels[(start_idx + offset) % n]);
        offset += step;
    }
    selected.sort_by(|a, b| a.2.total_cmp(&b.2));
    selected
}

fn build_target_edges(
    vel_ms: &[f64],
    resampling: &StackResampling,
) -> Result<Vec<f64>, KinemaError> {
    let n = vel_ms.len();
    if n < 2 {
        return Err(KinemaError::InvalidProfile(
            "shift-and-stack requires at least two velocity channels",
        ));
    }
    let v_start = vel_ms[0];
    let v_end = vel_ms[n - 1];
    match resampling {
        StackResampling::Native => Ok(linspace_vec(v_start, v_end, n + 1)),
        StackResampling::Factor(factor) => {
            if *factor == 0 {
                return Err(KinemaError::InvalidProfile(
                    "resampling factor must be positive",
                ));
            }
            Ok(linspace_vec(v_start, v_end, n * (*factor) + 1))
        }
        StackResampling::SpacingMs(dv) => {
            if !dv.is_finite() || *dv <= 0.0 {
                return Err(KinemaError::InvalidProfile(
                    "resampling spacing dv_ms must be positive and finite",
                ));
            }
            let span = v_end - v_start;
            let count_f = (span / dv).floor();
            if count_f < 1.0 {
                return Err(KinemaError::InvalidProfile(
                    "resampling spacing exceeds velocity axis span",
                ));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let n_bins = count_f as usize;
            let mut edges = Vec::with_capacity(n_bins + 1);
            let used_span = usize_to_f64(n_bins) * dv;
            let pad = 0.5 * (span - used_span);
            for k in 0..=n_bins {
                edges.push(v_start + pad + usize_to_f64(k) * dv);
            }
            Ok(edges)
        }
        StackResampling::EdgesMs(edges) => {
            validate_bin_edges(edges, "target velocity bin edges")?;
            Ok(edges.clone())
        }
    }
}

fn linspace_vec(start: f64, end: f64, len: usize) -> Vec<f64> {
    let denom = usize_to_f64(len - 1);
    (0..len)
        .map(|k| start + (end - start) * (usize_to_f64(k) / denom))
        .collect()
}

fn validate_bin_edges(edges: &[f64], label: &'static str) -> Result<(), KinemaError> {
    if edges.len() < 2 {
        return Err(KinemaError::InvalidProfile(label));
    }
    if !edges[0].is_finite() {
        return Err(KinemaError::InvalidProfile(label));
    }
    for k in 1..edges.len() {
        if !edges[k].is_finite() || edges[k] <= edges[k - 1] {
            return Err(KinemaError::InvalidProfile(label));
        }
    }
    Ok(())
}

fn validate_profile_statistic(stat: ProfileStatistic) -> Result<(), KinemaError> {
    if let ProfileStatistic::Percentiles { low, high } = stat
        && (!low.is_finite() || !high.is_finite() || low <= 0.0 || high >= 100.0 || low >= high)
    {
        return Err(KinemaError::InvalidProfile(
            "percentile bounds must satisfy 0 < low < high < 100",
        ));
    }
    Ok(())
}

fn find_bin_index(edges: &[f64], value: f64) -> Option<usize> {
    let last = edges.len() - 1;
    if value < edges[0] || value > edges[last] {
        return None;
    }
    if value >= edges[last] {
        return Some(last - 1);
    }
    let idx = edges.partition_point(|&e| e <= value);
    if idx == 0 || idx > last {
        None
    } else {
        Some(idx - 1)
    }
}

fn mean_and_pop_std(values: &[f64]) -> (f64, f64) {
    let n = usize_to_f64(values.len());
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
}

fn median_sorted(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        f64::midpoint(values[mid - 1], values[mid])
    } else {
        values[mid]
    }
}

fn percentile_from_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (pct / 100.0) * usize_to_f64(sorted.len() - 1);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - usize_to_f64(lo);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn summarize_bucket(bucket: &mut [f64], stat: ProfileStatistic) -> (f64, f64, f64) {
    match stat {
        ProfileStatistic::Mean => {
            let (mean, std) = mean_and_pop_std(bucket);
            (mean, std, std)
        }
        ProfileStatistic::Median => {
            let (_, std) = mean_and_pop_std(bucket);
            let med = median_sorted(bucket);
            (med, std, std)
        }
        ProfileStatistic::Percentiles { low, high } => {
            bucket.sort_by(f64::total_cmp);
            let p_med = percentile_from_sorted(bucket, 50.0);
            let p_lo = percentile_from_sorted(bucket, low);
            let p_hi = percentile_from_sorted(bucket, high);
            (p_med, p_med - p_lo, p_hi - p_med)
        }
    }
}

fn estimate_empirical_rms(
    flux: &RVector,
    mask: &BVector,
    nsigma: f64,
    max_iter: usize,
) -> Result<f64, KinemaError> {
    if !nsigma.is_finite() || nsigma <= 0.0 || max_iter == 0 {
        return Err(KinemaError::InvalidProfile(
            "empirical sigma clipping requires nsigma > 0 and max_iter >= 1",
        ));
    }
    let mut vals: Vec<f64> = flux
        .iter()
        .zip(mask.iter())
        .filter_map(|(&v, &m)| (!m && v.is_finite() && v != 0.0).then_some(v))
        .collect();
    if vals.is_empty() {
        return Ok(0.0);
    }
    let mut std = vals.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
    for _ in 0..max_iter {
        let kept: Vec<f64> = vals
            .iter()
            .copied()
            .filter(|&v| v.abs() <= nsigma * std)
            .collect();
        if kept.is_empty() {
            return Ok(std);
        }
        let (_, next_std) = mean_and_pop_std(&kept);
        if next_std == 0.0 || !next_std.is_finite() || (next_std - std).abs() <= 1e-15 * std {
            return Ok(if next_std > 0.0 && next_std.is_finite() {
                next_std
            } else {
                std
            });
        }
        std = next_std;
        vals = kept;
    }
    Ok(std)
}

#[allow(clippy::cast_precision_loss)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[cfg(test)]
mod tests {
    use planetes_ext::types::{BMatrix, RMatrix, RTensor, RVector};
    use spectre::beam::FitsBeam;
    use spectre::beam::{Angle, Beam};
    use spectre::cube::{Map2D, SpatialWcs, SpectralCube};
    use spectre::spectrum::SpectralAxis;
    use spectre::spectrum::{FluxUnit, SpectralUnit};

    use super::{AnnulusSpectra, AzimuthWedge, DeprojectedGrid, RegionMask, StackOptions};
    use super::{
        MaskFrame, ProfileStatistic, StackResampling, StackStatistic, StackUncertainty,
        SurfaceSelection,
    };
    use super::{
        average_disk_spectrum, azimuthal_profile_2d, integrated_disk_spectrum, radial_profile_2d,
        radial_spectra, shift_spectrum_linear,
    };
    use crate::geometry::coords::{DiskOrientation, SkyOffset};
    use crate::geometry::coords::{RotationSense, SurfaceSide};
    use crate::geometry::projection::DiskGeometry;
    use crate::geometry::surface::{EmittingSurface, SurfacePair};
    use crate::geometry::velocity::KeplerianField;
    use crate::geometry::velocity::VelocityField;

    fn make_synthetic_cube(
        disk: &DiskGeometry,
        wcs: &SpatialWcs,
        shape: (usize, usize),
        dist_pc: Option<f64>,
        vel_ms: &[f64],
        kinematics: (f64, f64, f64),
    ) -> (SpectralCube, DeprojectedGrid, KeplerianField) {
        let (ny, nx) = shape;
        let (m_star, v_sys_ms, line_sigma_ms) = kinematics;
        let grid = DeprojectedGrid::from_wcs(
            wcs,
            ny,
            nx,
            dist_pc,
            disk,
            SurfaceSelection::Side(SurfaceSide::Upper),
        )
        .unwrap();
        let sense = disk
            .orientation()
            .rotation_sense()
            .unwrap_or(RotationSense::CounterClockwise);
        let kep = KeplerianField::elevated(m_star, sense).unwrap();

        let n_spec = vel_ms.len();
        let mut data = RTensor::zeros((n_spec, ny, nx));
        for iy in 0..ny {
            for ix in 0..nx {
                let Some(hit) = grid.hit_at(iy, ix) else {
                    continue;
                };
                if hit.coord.r_au < 20.0 || hit.coord.r_au > 180.0 {
                    continue;
                }
                let v0 = kep.los_velocity_at(hit, v_sys_ms);
                // Radially smooth peak intensity I(R) = 1.0 * (100 / R)
                let peak = 100.0 / hit.coord.r_au;
                for (k, &v) in vel_ms.iter().enumerate() {
                    let arg = (v - v0) / line_sigma_ms;
                    data[[k, iy, ix]] = peak * (-0.5 * arg * arg).exp();
                }
            }
        }

        let axis = SpectralAxis::from_centers(
            RVector::from_vec(vel_ms.to_vec()),
            SpectralUnit::MetersPerSecond,
        )
        .unwrap();
        let beam = Beam::circular(Angle::from_arcsec(0.15)).unwrap();
        let cube = SpectralCube::new(data, axis, wcs.clone(), FluxUnit::JyPerBeam)
            .unwrap()
            .with_beam(FitsBeam::Single(beam))
            .unwrap();
        (cube, grid, kep)
    }

    #[test]
    fn radial_and_azimuthal_profiles_recover_analytic_flared_2d_map() {
        let dist_pc = 100.0;
        let ny = 81;
        let nx = 81;
        let wcs =
            SpatialWcs::celestial_sin(180.0, -30.0, Angle::from_arcsec(0.05), nx, ny).unwrap();
        let orient = DiskOrientation::new(
            Angle::from_deg(45.0),
            Angle::from_deg(125.0),
            SkyOffset::ZERO,
        )
        .unwrap();
        let surf = EmittingSurface::conical(0.2).unwrap();
        let disk = DiskGeometry::new(orient, SurfacePair::symmetric(surf), 250.0).unwrap();
        let grid = DeprojectedGrid::from_wcs(
            &wcs,
            ny,
            nx,
            Some(dist_pc),
            &disk,
            SurfaceSelection::Side(SurfaceSide::Upper),
        )
        .unwrap();

        // Populate 2D map with I(R, phi) = (R / 100) + 0.25 * cos(phi).
        let mut map_data = RMatrix::from_elem((ny, nx), f64::NAN);
        for iy in 0..ny {
            for ix in 0..nx {
                if grid.valid()[[iy, ix]] {
                    let r = grid.r_au()[[iy, ix]];
                    let phi = grid.phi_rad()[[iy, ix]];
                    map_data[[iy, ix]] = r / 100.0 + 0.25 * phi.cos();
                }
            }
        }
        let map = Map2D::new(
            map_data,
            wcs,
            "Jy/beam",
            Some(Beam::circular(Angle::from_arcsec(0.15)).unwrap()),
        )
        .unwrap();

        // Azimuthally averaged radial profile cancels cos(phi) and recovers R / 100.
        let r_edges = [40.0, 60.0, 80.0, 100.0, 120.0, 140.0];
        let prof = radial_profile_2d(
            &map,
            &grid,
            &r_edges,
            &RegionMask::default(),
            ProfileStatistic::Mean,
            true,
        )
        .unwrap();
        for b in 0..prof.r_au.len() {
            assert!((prof.value[b] - prof.r_au[b] / 100.0).abs() < 0.03);
            assert!(prof.err_low[b] > 0.0 && prof.count[b] > 20);
        }

        // Azimuthal profile in [90, 110] au recovers 1.0 + 0.25 * cos(phi).
        let phi_edges: Vec<Angle> = (-6..=6)
            .map(|k| Angle::from_deg(f64::from(k) * 30.0))
            .collect();
        let az = azimuthal_profile_2d(
            &map,
            &grid,
            (90.0, 110.0),
            &phi_edges,
            &RegionMask::default(),
            ProfileStatistic::Median,
            false,
        )
        .unwrap();
        for b in 0..az.phi.len() {
            let expected = 1.0 + 0.25 * az.phi[b].cos();
            assert!((az.value[b] - expected).abs() < 0.04);
        }

        // Percentiles and sky-frame inner-working-angle mask work cleanly.
        let mask_iwa = RegionMask {
            frame: MaskFrame::Sky,
            r_min_au: Some(70.0),
            wedge: Some(AzimuthWedge::include(
                Angle::from_deg(0.0),
                Angle::from_deg(180.0),
            )),
            ..RegionMask::default()
        };
        let prof_pct = radial_profile_2d(
            &map,
            &grid,
            &r_edges,
            &mask_iwa,
            ProfileStatistic::percentiles_1sigma(),
            false,
        )
        .unwrap();
        assert_eq!(prof_pct.count[0], 0);
        assert!(prof_pct.value[0].is_nan());
        assert!(prof_pct.count[4] > 0);
    }

    #[test]
    fn shift_and_stack_collapses_keplerian_broadening_onto_vsys() {
        let dist_pc = 100.0;
        let ny = 61;
        let nx = 61;
        let wcs = SpatialWcs::celestial_sin(0.0, 0.0, Angle::from_arcsec(0.06), nx, ny).unwrap();
        let orient = DiskOrientation::new(
            Angle::from_deg(40.0),
            Angle::from_deg(135.0),
            SkyOffset::ZERO,
        )
        .unwrap();
        let surf = EmittingSurface::tapered_power_law(25.0, 100.0, 1.2, 200.0, 2.0, None).unwrap();
        let disk = DiskGeometry::new(orient, SurfacePair::symmetric(surf), 200.0).unwrap();

        let v_sys = 4_000.0;
        let line_sigma = 150.0;
        let vel_ms: Vec<f64> = (-60..=60).map(|k| v_sys + f64::from(k) * 100.0).collect();
        let (cube, grid, kep) = make_synthetic_cube(
            &disk,
            &wcs,
            (ny, nx),
            Some(dist_pc),
            &vel_ms,
            (1.0, v_sys, line_sigma),
        );

        let ann = AnnulusSpectra::extract(
            &cube,
            &grid,
            85.0,
            105.0,
            &RegionMask::default(),
            None,
            Angle::from_rad(0.0),
        )
        .unwrap();
        let opts = StackOptions {
            resampling: StackResampling::Native,
            statistic: StackStatistic::Mean,
            uncertainty: StackUncertainty::StandardError,
        };
        let stacked = ann.shift_and_stack(&kep, v_sys, &opts).unwrap();
        let (peak_idx, &peak_val) = stacked
            .flux()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let peak_v = stacked.spectral_axis().values()[peak_idx];
        assert!((peak_v - v_sys).abs() <= 60.0, "peak_v={peak_v}");
        // Peak intensity at R ~ 95 au is ~100/95 ~ 1.05 Jy/beam (far above unshifted double-horn peak).
        assert!(peak_val > 0.95, "peak_val={peak_val}");

        // Beam-thinned extraction reduces pixel count deterministically.
        let thinned = AnnulusSpectra::extract(
            &cube,
            &grid,
            85.0,
            105.0,
            &RegionMask::default(),
            Some(1.0),
            Angle::from_deg(15.0),
        )
        .unwrap();
        assert!(thinned.n_pixels() < ann.n_pixels());

        // Multi-annulus radial_spectra, average_disk_spectrum, and integrated_disk_spectrum.
        let r_edges = [40.0, 70.0, 100.0, 130.0, 160.0];
        let rad_specs = radial_spectra(
            &cube,
            &grid,
            &kep,
            v_sys,
            &r_edges,
            &RegionMask::default(),
            &opts,
        )
        .unwrap();
        assert_eq!(rad_specs.len(), 4);
        assert!(rad_specs.iter().all(Option::is_some));

        let avg = average_disk_spectrum(
            &cube,
            &grid,
            &kep,
            v_sys,
            &r_edges,
            &RegionMask::default(),
            &opts,
        )
        .unwrap();
        let integ = integrated_disk_spectrum(
            &cube,
            &grid,
            &kep,
            v_sys,
            &r_edges,
            &RegionMask::default(),
            &opts,
        )
        .unwrap();
        assert_eq!(integ.flux_unit(), FluxUnit::Jy);
        assert!(integ.flux()[peak_idx] > avg.flux()[peak_idx]);
    }

    #[test]
    fn shift_spectrum_linear_and_physical_au_wcs_standard_orientation() {
        let vel = [0.0, 100.0, 200.0, 300.0, 400.0];
        let flux = [0.0, 1.0, 2.0, 1.0, 0.0];
        // Shifting by +50 m/s evaluates S(v + 50): peak at v=200 moves to v=150 -> S_shifted(100)=1.5, S_shifted(200)=1.5.
        let shifted = shift_spectrum_linear(&vel, &flux, 50.0);
        assert!((shifted[0] - 0.5).abs() < 1e-12);
        assert!((shifted[1] - 1.5).abs() < 1e-12);
        assert!((shifted[2] - 1.5).abs() < 1e-12);
        assert!((shifted[3] - 0.5).abs() < 1e-12);
        assert!(shifted[4].is_nan());

        // Physical AU WCS with positive cdelt1 (Cartesian +x right = West) maps
        // ix = 0 (left side, x < 0) to positive east_au (East-left standard).
        let wcs_au = SpatialWcs::physical_au(-100.0, -100.0, 10.0, 10.0).unwrap();
        let orient =
            DiskOrientation::new(Angle::from_deg(0.0), Angle::from_deg(90.0), SkyOffset::ZERO)
                .unwrap();
        let disk = DiskGeometry::flat(orient, 200.0).unwrap();
        let grid =
            DeprojectedGrid::from_wcs(&wcs_au, 21, 21, None, &disk, SurfaceSelection::FrontMost)
                .unwrap();
        // Row iy = 10 (y = 0), col ix = 0 (x = -100 -> east_au = +100, along PA = 90 deg -> phi = 0).
        assert!((grid.r_au()[[10, 0]] - 100.0).abs() < 1e-10);
        assert!(grid.phi_rad()[[10, 0]].abs() < 1e-10);

        // User mask shape validation check.
        let bad_mask = BMatrix::from_elem((5, 5), true);
        let region = RegionMask {
            included_mask: Some(&bad_mask),
            ..RegionMask::default()
        };
        assert!(region.evaluate(&grid).is_err());
    }
}
