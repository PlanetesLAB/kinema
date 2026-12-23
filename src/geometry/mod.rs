//! Shared protoplanetary disk geometry, canonical coordinates, emitting
//! surfaces, sky-to-disk projection, and velocity kinematics.

pub mod coords;
pub mod profiles;
pub mod projection;
pub mod surface;
pub mod velocity;

pub use coords::{CylindricalCoord, DiskOrientation, RotatedSkyAu, SkyOffset, SkyPlaneAu};
pub use coords::{RotationSense, SurfaceSide};
pub use coords::{wrap_angle_2pi, wrap_angle_pi};
pub use profiles::{
    AnnulusSpectra, AzimuthWedge, AzimuthalProfile, DeprojectedGrid, RadialProfile, RegionMask,
    StackOptions,
};
pub use profiles::{
    MaskFrame, ProfileStatistic, StackResampling, StackStatistic, StackUncertainty,
    SurfaceSelection,
};
pub use profiles::{
    average_disk_spectrum, azimuthal_profile_2d, integrated_disk_spectrum, radial_profile_2d,
    radial_spectra, shift_and_stack_binned, shift_spectrum_linear,
};
pub use projection::{DiskGeometry, RayIntersection, TabulatedWarp, WarpedDiskGeometry};
pub use projection::{SkyDeprojection, WarpProfile};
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
