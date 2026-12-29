use glazier_core::field::{Fields, Species};
use glazier_core::lattice::Lattice;
use glazier_core::{CellType, Model, Simulation};

fn model() -> Model {
    Model {
        width: 6,
        height: 6,
        contact: vec![0., 1., 1., 1.],
        types: vec![CellType::default(); 2],
        ..Default::default()
    }
}

#[test]
fn zero_tile_side_is_an_error_not_a_panic() {
    assert!(Simulation::tiled(model(), 0).is_err());
}
#[test]
fn zero_grid_side_is_an_error_not_a_panic() {
    assert!(Simulation::tiled_grid(model(), 0, 1, 1, 1).is_err());
}
#[test]
fn reject_nonfinite_temperature_contact_and_nematic() {
    let mut m = model();
    m.temperature = f64::NAN;
    assert!(m.validate().is_err());
    let mut m = model();
    m.contact[0] = f64::INFINITY;
    assert!(m.validate().is_err());
    let mut m = model();
    m.nematic = vec![[0., f64::NAN]; 36];
    assert!(m.validate().is_err());
}
#[test]
fn reject_overflow_and_unrepresentable_lattice_and_type_count() {
    let mut m = model();
    m.width = usize::MAX;
    assert!(m.validate().is_err());
    let mut m = model();
    m.width = u32::MAX as usize;
    assert!(m.validate().is_err());
    let mut m = model();
    m.types = vec![CellType::default(); 257];
    m.contact = vec![0.; 257 * 257];
    assert!(m.validate().is_err());
}
#[test]
fn species_without_optional_exchange_is_valid_and_does_not_panic() {
    let mut m = model();
    m.species = vec![Species {
        name: "a".into(),
        diffusion: 0.0,
        decay: 0.0,
        initial: 2.0,
    }];
    let mut sim = Simulation::tiled(m, 3).unwrap();
    sim.step();
    assert!(sim.fields.values[0].iter().all(|&x| x == 2.0));
}
#[test]
fn diffusion_and_decay_are_jointly_positivity_preserving() {
    for (d, dim) in [(0.25, 2), (1.0 / 6.0, 3)] {
        let depth = if dim == 2 { 1 } else { 6 };
        let lattice = Lattice::medium(6, 6, depth, 1);
        let mut fields = Fields::new(
            vec![Species {
                name: "a".into(),
                diffusion: d,
                decay: 0.2,
                initial: 0.0,
            }],
            lattice.len(),
            dim,
        );
        fields.values[0][0] = 5.0;
        fields.diffuse(&lattice);
        assert!(
            fields.values[0].iter().all(|&x| x >= 0.0),
            "{dim}D: {:?}",
            fields.values[0]
        );
        assert!((fields.total(0) - 5.0 * (1.0 - 0.2 / 2.0_f64).powi(2)).abs() < 1e-12);
    }
}

#[test]
fn exact_contact_volume_surface_delta_on_periodic_multigraphs() {
    // Degenerate short periodic dimensions create parallel directed bonds. The
    // oracle deliberately enumerates those bonds rather than deduplicating
    // neighbors: this is the multiplicity of the model's lattice stencil.
    fn offsets(order: u8, d: usize) -> Vec<(isize, isize, isize)> {
        let mut out = vec![];
        for z in -1isize..=1 {
            for y in -1isize..=1 {
                for x in -1isize..=1 {
                    let n = x.abs() + y.abs() + z.abs();
                    if (d > 1 || z == 0) && n > 0 && n <= order as isize {
                        out.push((x, y, z));
                    }
                }
            }
        }
        out
    }
    let mut tested = 0;
    for (w, h, d) in [(1, 2, 1), (2, 2, 1), (3, 2, 1), (2, 2, 2), (3, 2, 2)] {
        for order in 1..=3 {
            let n = w * h * d;
            let off = offsets(if d == 1 && order >= 2 { 2 } else { order }, d);
            let mut m = model();
            m.width = w;
            m.height = h;
            m.depth = d;
            m.neighbour_order = order;
            m.contact = vec![0., 2., 3., 2., 5., 7., 3., 7., 11.];
            m.types = vec![
                CellType::default(),
                CellType {
                    target_volume: 3.,
                    lambda_volume: 2.,
                    target_surface: 4.,
                    lambda_surface: 1.,
                    ..Default::default()
                },
                CellType {
                    target_volume: 2.,
                    lambda_volume: 3.,
                    target_surface: 5.,
                    lambda_surface: 2.,
                    ..Default::default()
                },
            ];
            let energy = |a: &[u32]| -> i64 {
                let mut vol = [0i64; 3];
                let mut surf = [0i64; 3];
                let mut contact = 0i64;
                for (i, &l) in a.iter().enumerate() {
                    vol[l as usize] += 1;
                    let (x, y, z) = (
                        (i % w) as isize,
                        ((i / w) % h) as isize,
                        (i / (w * h)) as isize,
                    );
                    for &(dx, dy, dz) in &off {
                        let k = ((z + dz).rem_euclid(d as isize) as usize * h
                            + (y + dy).rem_euclid(h as isize) as usize)
                            * w
                            + (x + dx).rem_euclid(w as isize) as usize;
                        let r = a[k];
                        if r != l {
                            surf[l as usize] += 1;
                            contact += m.contact[l as usize * 3 + r as usize] as i64;
                        }
                    }
                }
                assert_eq!(contact % 2, 0);
                contact / 2
                    + 2 * (vol[1] - 3).pow(2)
                    + 3 * (vol[2] - 2).pow(2)
                    + (surf[1] - 4).pow(2)
                    + 2 * (surf[2] - 5).pow(2)
            };
            for seed in 0..128usize {
                let mut a = (0..n)
                    .map(|i| ((i * 13 + seed * 7 + (i + seed).pow(2)) % 3) as u32)
                    .collect::<Vec<_>>();
                a[0] = 1;
                a[1] = 2;
                let mut sim = Simulation::from_labels(m.clone(), a.clone()).unwrap();
                sim.set_cell_types(&[1, 2]);
                let original = energy(&a);
                assert_eq!(sim.energy(), original as f64);
                for i in 0..n {
                    for new in 0..3 {
                        let mut b = a.clone();
                        b[i] = new;
                        let want = energy(&b) - original;
                        assert_eq!(
                            sim.delta_energy(i, new),
                            want as f64,
                            "{w}x{h}x{d} order {order}, seed {seed}, site {i}: {new}"
                        );
                        tested += 1;
                    }
                }
            }
        }
    }
    assert_eq!(tested, 36864);
}
