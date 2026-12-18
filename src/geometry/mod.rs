//! Shared protoplanetary disk geometry, canonical coordinates, emitting
//! surfaces, sky-to-disk projection, and velocity kinematics.

pub mod coords;

pub use coords::{CylindricalCoord, DiskOrientation, RotatedSkyAu, SkyOffset, SkyPlaneAu};
pub use coords::{RotationSense, SurfaceSide};
pub use coords::{wrap_angle_2pi, wrap_angle_pi};
