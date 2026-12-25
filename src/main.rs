use rand::{SeedableRng, rngs::StdRng};

use crate::math::sigmoid_derivative;

mod math;

const TRAINING_DATA: [(f64, f64, f64); 4] = [
    (0.0, 0.0, 0.0),
    (0.0, 1.0, 1.0),
    (1.0, 0.0, 1.0),
    (1.0, 1.0, 0.0),
];

fn main() {
    let mut rng = StdRng::seed_from_u64(42);

    let mut w11: f64 = math::random_weight(&mut rng);
    let mut w12: f64 = math::random_weight(&mut rng);
    let mut b1: f64 = 0.0;

    let mut w22: f64 = math::random_weight(&mut rng);
    let mut w21: f64 = math::random_weight(&mut rng);
    let mut b2: f64 = 0.0;

    let mut wy1: f64 = math::random_weight(&mut rng);
    let mut wy2: f64 = math::random_weight(&mut rng);
    let mut by: f64 = 0.0;

    let learning_rate: f64 = 0.5;

    for epoch in 0..=10_000 {
        let mut total_error: f64 = 0.0;

        for (x1, x2, target) in TRAINING_DATA {
            // Hidden Neuron 1
            let z1: f64 = (x1 * w11) + (x2 * w12) + b1;
            let a1 = math::sigmoid(z1);

            // Hidden Neuron 2
            let z2 = (x1 * w21) + (x2 * w22) + b2;
            let a2 = math::sigmoid(z2);

            // Output Neuron
            let zy = (a1 * wy1) + (a2 * wy2) + by;
            let y = math::sigmoid(zy);

            let error = target - y;

            total_error += error * error;

            let dy = error * sigmoid_derivative(y);
            let da1 = dy * wy1 * sigmoid_derivative(a1);
            let da2 = dy * wy2 * sigmoid_derivative(a2);

            wy1 += learning_rate * dy * a1;
            wy2 += learning_rate * dy * a2;
            by += learning_rate * dy;

            w11 += learning_rate * da1 * x1;
            w12 += learning_rate * da1 * x2;
            b1 += learning_rate * da1;

            w21 += learning_rate * da2 * x1;
            w22 += learning_rate * da2 * x2;
            b2 += learning_rate * da2;
        }
        if total_error == 0.0 {
            break;
        }
        if epoch % 1_000 == 0 {
            println!("Epoch {} | Total Error: {}", epoch, total_error);
        }
    }

    for (x1, x2, target) in TRAINING_DATA {
        // Hidden Neuron 1
        let z1: f64 = (x1 * w11) + (x2 * w12) + b1;
        let a1 = math::sigmoid(z1);

        // Hidden Neuron 2
        let z2 = (x1 * w21) + (x2 * w22) + b2;
        let a2 = math::sigmoid(z2);

        // Output Neuron
        let zy = (a1 * wy1) + (a2 * wy2) + by;
        let y = math::sigmoid(zy);

        println!("Prediction: {} | Target: {}", y, target)
    }
}
