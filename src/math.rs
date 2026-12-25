use rand::{RngExt, rngs::StdRng};

pub fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

pub fn sigmoid_derivative(y: f64) -> f64 {
    y * (1.0 - y)
}

pub fn random_weight(rng: &mut StdRng) -> f64 {
    rng.random_range(-1.0..=1.0)
}
