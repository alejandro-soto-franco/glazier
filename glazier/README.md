# glazier

Cellular Potts tissue simulation on the CPU and the GPU, in Rust.

[![crates.io](https://img.shields.io/crates/v/glazier-cpm.svg)](https://crates.io/crates/glazier-cpm)
[![docs.rs](https://docs.rs/glazier-cpm/badge.svg)](https://docs.rs/glazier-cpm)

The facade crate re-exports `glazier-core`, adds `glazier-cuda` behind the `cuda` feature, and ships the `glazier` binary that runs a JSON model description.

```bash
cargo install glazier-cpm --features cuda
glazier --model monolayer.json --out runs/gpu --engine gpu
```

An unrelated crate owns the crates.io name `glazier`, so the package is `glazier-cpm`. The library and the binary keep the name `glazier`.

The engine simulates a sheet or a block of cells on a periodic lattice under contact, volume, surface and length energies. It adds diffusing chemical fields, chemotaxis, persistent motility, division, death and a connectivity veto. The device runs every term of the serial reference and is 304 times faster on a 4096 by 4096 lattice.

The [repository](https://github.com/alejandro-soto-franco/glazier) has the full documentation and figures.

The name honours James Glazier, whose work with Graner and Hogeweg applied the Potts lattice to tissue.
