//! Protoplanetary disk kinematics, emitting-surface tomography, velocity-field
//! decomposition, parametric forward modeling, and dynamical inference.
//!
//! # Unit contract
//!
//! `kinema` shares its physical unit conventions with `scorpia`, `spectre`, and
//! `codata`:
//!
//! - Disk-frame lengths $(R, z)$ and physical sky offsets are in astronomical
//!   units ($\mathrm{au}$).
//! - Plane angles ($\mathrm{PA}$, $i$, $\phi$, and celestial offsets
//!   $\Delta\alpha, \Delta\delta$) use [`spectre::beam::Angle`].
//! - Velocities ($v_\phi, v_R, v_z, v_{\mathrm{los}}, v_{\mathrm{sys}}$) are in
//!   $\mathrm{m\thinspace s^{-1}}$ (positive away from the observer).
//! - Stellar and disk masses are in $M_\odot$ and source distances are in
//!   $\mathrm{pc}$, with small-angle sky conversion
//!   $x\thinspace[\mathrm{au}] = \theta\thinspace[\mathrm{arcsec}] \cdot d\thinspace[\mathrm{pc}]$.

#![doc(
    html_root_url = "https://docs.planeteslab.org/kinema/",
    html_logo_url = "https://raw.githubusercontent.com/PlanetesLAB/release-workflows/refs/heads/main/rustdoc-logo.jpg"
)]
#![allow(clippy::doc_markdown)]

pub mod error;
pub mod geometry;

pub use error::KinemaError;
