# glazier-cuda

The checkerboard cellular Potts sweep on the GPU, behind [`glazier`](https://crates.io/crates/glazier-cpm).

[![crates.io](https://img.shields.io/crates/v/glazier-cuda.svg)](https://crates.io/crates/glazier-cuda)
[![docs.rs](https://docs.rs/glazier-cuda/badge.svg)](https://docs.rs/glazier-cuda)

Copy attempts run in parallel by lattice colour, four colours in a plane and eight in a volume. Same-colour targets stay two apart on every axis, so no two attempts read a site that the other writes. The field solver, chemotaxis, division, death and the length term also run on the device.

cudarc loads the driver at run time. The crate builds with no CUDA headers and no linking, and a device is needed only to run it.

Version 0.4 alternates field buffers within each species rather than
swapping entire multi-species arrays, and uses the joint nonnegative
diffusion-decay stencil. Run the required-device example
`cargo run -p glazier-cuda --example device_transport_certificate` to
compare mixed-parity transport against the serial engine.
