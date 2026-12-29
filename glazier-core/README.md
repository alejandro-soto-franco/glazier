# glazier-core

The lattice, the energies and the serial sweep behind [`glazier`](https://crates.io/crates/glazier-cpm).

[![crates.io](https://img.shields.io/crates/v/glazier-core.svg)](https://crates.io/crates/glazier-core)
[![docs.rs](https://docs.rs/glazier-core/badge.svg)](https://docs.rs/glazier-core)

The crate implements contact, volume, surface and length energies on a periodic lattice in two or three dimensions. It also has diffusing species with secretion and uptake, chemotaxis, persistent motility, division, death and a local connectivity test. The Blueprint reader for the JSON description that every engine in the workspace reads lives here.

The serial sweep is the reference that the other engines are compared against.

Version 0.4 corrects the medium's type-zero contact energy and the joint
diffusion-decay positivity bound. The previous effective contact matrix
may differ from the declared matrix; existing trajectories should be
recomputed. Omitted optional exchange is treated as zero exchange.
