use ndarray::{Array1, Array2, ArrayView1};
use ndarray_rand::RandomExt;
use ndarray_rand::rand_distr::StandardNormal;
use ndarray_rand::rand::Rng;
use crate::car::Car;
use serde::{Serialize, Deserialize};

const MUTATION_SIZE: f32 = 0.02;
const MUTATION_CLAMP: f32 = 3.5;

fn leaky_relu(x: f32) -> f32 {
    if x > 0.0 { return x } else { return x * 0.01 }
}

#[derive(Clone)]
pub struct EvolvingAgent {
    pub brain: EvolvingNetwork,
    pub car: Car,
    pub fitness: f32,
    pub next_checkpoint: usize,
    pub time_last_checkpoint: f32,
    pub time_total_checkpoints: f32,
    pub brake_time: f32,
    pub is_elite: bool,
}

impl EvolvingAgent {
    pub fn new(brain: EvolvingNetwork, car: Car) -> Self {
        Self { brain, car, fitness: 0.0, next_checkpoint: 0, time_last_checkpoint: 0.0, time_total_checkpoints: 0.0, brake_time: 0.0, is_elite: false }
    }

    pub fn reset(&mut self) {
        self.car.reset_car();
        self.fitness = 0.0;
        self.next_checkpoint = 0;
        self.time_last_checkpoint = 0.0;
        self.time_total_checkpoints = 0.0;
        self.brake_time = 0.0;
    }

    pub fn crossed_checkpoint(&mut self) {
        self.next_checkpoint += 1;
        self.time_total_checkpoints += self.time_last_checkpoint;
        self.time_last_checkpoint = 0.0;
    }

    pub fn update_fitness(&mut self, fitness: f32) {
        self.fitness = fitness;
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct EvolvingNetwork {
    weights2: Array2<f32>,
    bias2: Array1<f32>,
    weights1: Array2<f32>,
    bias1: Array1<f32>,
}

impl EvolvingNetwork {
    pub fn new(input_len: usize, output_len: usize, hidden_len: usize) -> Self {
        let weights1 = Array2::random((input_len, hidden_len), StandardNormal) * 0.5;
        let bias1 = Array1::random(hidden_len, StandardNormal) * 0.1;
        let weights2 = Array2::random((hidden_len, output_len), StandardNormal) * 0.5;
        let bias2 = Array1::random(output_len, StandardNormal) * 0.1;

        Self { weights1, bias1, weights2, bias2 }
    }

    pub fn predict(&self, input: ArrayView1<f32>) -> Array1<f32> {
        let layer1 = input.dot(&self.weights1) + &self.bias1;
        let layer2 = layer1.mapv(leaky_relu);
        let layer3 = layer2.dot(&self.weights2) + &self.bias2;
        layer3.mapv(f32::tanh)
    }

    pub fn mutate(&mut self, rng: &mut impl Rng, scale: f32) {
        self.weights1.mapv_inplace(|x| {
            if rng.random_bool(0.15) {
                (x + rng.sample::<f32, _>(StandardNormal) * MUTATION_SIZE * scale).clamp(-MUTATION_CLAMP, MUTATION_CLAMP)
            } else {
                x
            }
        });
        self.bias1.mapv_inplace(|x| {
            if rng.random_bool(0.15) {
                (x + rng.sample::<f32, _>(StandardNormal) * MUTATION_SIZE * scale).clamp(-MUTATION_CLAMP, MUTATION_CLAMP)
            } else {
                x
            }
        });
        self.weights2.mapv_inplace(|x| {
            if rng.random_bool(0.15) {
                (x + rng.sample::<f32, _>(StandardNormal) * MUTATION_SIZE * scale).clamp(-MUTATION_CLAMP, MUTATION_CLAMP)
            } else {
                x
            }
        });
        self.bias2.mapv_inplace(|x| {
            if rng.random_bool(0.15) {
                (x + rng.sample::<f32, _>(StandardNormal) * MUTATION_SIZE * scale).clamp(-MUTATION_CLAMP, MUTATION_CLAMP)
            } else {
                x
            }
        });
    }
}
