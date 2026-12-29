//! Finite manufactured transport controls; output the native final state.
use glazier_core::{
    Lattice,
    field::{Fields, Species},
};
fn main() {
    // diffusion and decay in sixteenths. Each joint Euler count below is a
    // power of two; native arithmetic is therefore exactly dyadic.
    for (w, h, d) in [(4, 3, 1), (3, 2, 2), (1, 3, 1), (2, 2, 2)] {
        let lattice = Lattice::medium(w, h, d, 1);
        let dim = if d == 1 { 2 } else { 3 };
        for (diff, decay) in [(1u64, 0u64), (2, 4), (4, 4), (5, 0)] {
            let mut f = Fields::new(
                vec![Species {
                    name: "a".into(),
                    diffusion: diff as f64 / 16.,
                    decay: decay as f64 / 16.,
                    initial: 0.,
                }],
                lattice.len(),
                dim,
            );
            for seed in 0..8 {
                for (i, u) in f.values[0].iter_mut().enumerate() {
                    *u = ((i * 13 + seed * 7 + 3) % 17) as f64;
                }
                f.diffuse(&lattice);
                for (i, u) in f.values[0].iter().enumerate() {
                    println!(
                        "{w},{h},{d},{diff},{decay},{seed},{},{i},{:016x}",
                        f.substeps[0],
                        u.to_bits()
                    );
                }
            }
        }
    }
}
