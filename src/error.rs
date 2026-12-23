//! Typed domain errors for `kinema`.

use spectre::beam::BeamError;
use spectre::cube::CubeError;
use spectre::spectrum::SpectrumError;
use thiserror::Error;

/// Errors returned by `kinema` geometry, extraction, and modeling operations.
#[derive(Debug, Error, PartialEq)]
pub enum KinemaError {
    /// Inclination lies outside $[-\pi/2, \pi/2]$ (or $[0, \pi/2]$ for unsigned
    /// constructors) or is non-finite.
    #[error("inclination ({inc_deg} deg) must be finite and within [-90, 90] deg")]
    InvalidInclination { inc_deg: f64 },

    /// Position angle is non-finite.
    #[error("position angle ({pa_deg} deg) must be finite")]
    InvalidPositionAngle { pa_deg: f64 },

    /// Celestial center offset is non-finite.
    #[error("disk center offset ({dra_arcsec} arcsec, {ddec_arcsec} arcsec) must be finite")]
    InvalidCenter { dra_arcsec: f64, ddec_arcsec: f64 },

    /// Source distance is non-positive or non-finite.
    #[error("source distance ({distance_pc} pc) must be positive and finite")]
    InvalidDistance { distance_pc: f64 },

    /// Cylindrical radius is negative or non-finite.
    #[error("cylindrical radius ({r_au} au) must be nonnegative and finite")]
    InvalidRadius { r_au: f64 },

    /// Emitting surface parameters or tabulated grid are invalid.
    #[error("invalid emitting surface: {0}")]
    InvalidSurface(&'static str),

    /// Disk geometry or warp parameters are invalid.
    #[error("invalid disk geometry: {0}")]
    InvalidGeometry(&'static str),

    /// Velocity field or pressure-support parameters are invalid.
    #[error("invalid velocity field: {0}")]
    InvalidVelocity(&'static str),

    /// Profile extraction, masking, or shift-and-stack parameters are invalid.
    #[error("invalid profile extraction: {0}")]
    InvalidProfile(&'static str),

    /// Error propagated from [`spectre::beam`].
    #[error(transparent)]
    SpectreBeam(#[from] BeamError),

    /// Error propagated from [`spectre::cube`].
    #[error(transparent)]
    SpectreCube(#[from] CubeError),

    /// Error propagated from [`spectre::spectrum`].
    #[error(transparent)]
    SpectreSpectrum(#[from] SpectrumError),
}
