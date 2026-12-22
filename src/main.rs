const TRAINING_DATA: [(f64, f64, f64); 4] = [
    (0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0),
    (1.0, 1.0, 1.0),
];

fn activation(z: f64) -> f64 {
    if z > 0.0 { 1.0 } else { 0.0 }
}

fn main() {
    let mut w1: f64 = 0.0;
    let mut w2: f64 = 0.0;
    let mut bias: f64 = 0.0;
    let learning_rate: f64 = 0.1;

    for epoch in 0..=19 {
        let mut total_error: f64 = 0.0;

        for i in TRAINING_DATA {
            let z = (i.0 * w1) + (i.1 * w2) + bias;
            let prediction = activation(z);

            let error = i.2 - prediction;
            total_error = total_error + error.abs();

            w1 = w1 + (learning_rate * error * i.0);
            w2 = w2 + (learning_rate * error * i.1);
            bias = bias + (learning_rate * error);
        }
        println!("Epoch {} | total_error {}", epoch, total_error);
        if total_error == 0.0 {
            break;
        }
    }

    println!("w1 {}, w2 {}, bias {}", w1, w2, bias);

    for i in TRAINING_DATA {
        let z = (i.0 * w1) + (i.1 * w2) + bias;
        let prediction = activation(z);
        println!("{}", prediction);
    }
}
