//! Shared protoplanetary disk geometry, canonical coordinates, emitting
//! surfaces, sky-to-disk projection, and velocity kinematics.

pub mod coords;
pub mod projection;
pub mod surface;
pub mod velocity;

pub use coords::{CylindricalCoord, DiskOrientation, RotatedSkyAu, SkyOffset, SkyPlaneAu};
pub use coords::{RotationSense, SurfaceSide};
pub use coords::{wrap_angle_2pi, wrap_angle_pi};
pub use projection::WarpProfile;
pub use projection::{DiskGeometry, RayIntersection, TabulatedWarp, WarpedDiskGeometry};
pub use surface::Surface;
pub use surface::{EmittingSurface, SurfaceExtrapolation, TabulatedKind};
pub use surface::{SurfacePair, TabulatedSurface};
pub use velocity::{EnvelopeInnerMode, KeplerianMode};
pub use velocity::{
    HydrostaticPowerLaw, KeplerianField, PressureSupportedKeplerian, UlrichEnvelopeField,
    Velocity3D,
};
pub use velocity::{RadialPressureTerm, VelocityField};
pub use velocity::{keplerian_speed_ms, midplane_keplerian_speed_ms, ulrich_mu0};
