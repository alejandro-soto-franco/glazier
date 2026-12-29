//! A required-device smoke; unlike optional GPU tests an unavailable device fails.
use glazier_core::{
    CellType, Model, Simulation,
    field::{Exchange, Species},
};
use glazier_cuda::GpuSimulation;
fn main() {
    let mut checks = 0;
    for depth in [1, 4] {
        let model = Model {
            width: 4,
            height: 4,
            depth,
            contact: vec![0.; 4],
            types: vec![CellType::default(); 2],
            species: vec![
                Species {
                    name: "a".into(),
                    diffusion: 0.125,
                    decay: 0.25,
                    initial: 0.,
                },
                Species {
                    name: "b".into(),
                    diffusion: 0.25,
                    decay: 0.25,
                    initial: 0.,
                },
                Species {
                    name: "c".into(),
                    diffusion: 0.,
                    decay: 0.5,
                    initial: 0.,
                },
            ],
            exchange: vec![
                Exchange::default(),
                Exchange {
                    secretion: vec![0.125, 0.25, 0.5],
                    uptake: vec![0.0, 0.125, 0.25],
                },
            ],
            ..Default::default()
        };
        let mut cpu = Simulation::from_labels(model, vec![1; 16 * depth]).expect("CPU fixture");
        for (s, values) in cpu.fields.values.iter_mut().enumerate() {
            for (i, v) in values.iter_mut().enumerate() {
                *v = ((i * 13 + s * 7 + 3) % 17) as f64;
            }
        }
        let mut gpu = GpuSimulation::from_cpu(&cpu).expect("required physical CUDA device");
        for k in 0..4 {
            cpu.step();
            gpu.step(1).expect("device transport");
            for (s, expected) in cpu.fields.values.iter().enumerate() {
                let got = gpu.field(s).expect("device field");
                assert_eq!(got.len(), expected.len());
                for (i, (&x, &y)) in got.iter().zip(expected).enumerate() {
                    assert!(
                        x >= 0. && x.is_finite() && (x - y).abs() <= 1e-5 * (1.0 + y.abs()),
                        "depth {depth} step {k} species {s} site {i}: gpu {x}, cpu {y}"
                    );
                    checks += 1;
                }
            }
        }
    }
    println!("Physical CUDA mixed-parity multi-species transport passed: {checks} field values");
}
