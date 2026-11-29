#![allow(dead_code)]
mod neural;
mod brain;
mod car;

use macroquad::prelude::*;
use ndarray_rand::rand_distr::num_traits::Float;
use ndarray::{Array1, Array2, array};
use neural::NeuralNetwork;
use brain::{EvolvingNetwork, EvolvingAgent};
use car::{Car, Checkpoint};
use std::vec::Vec;

const CENTER_X1: f32 = 240.0;
const CENTER_X2: f32 = CENTER_X1 + 2.0 * OUTER_RADIUS;
const CENTER_Y: f32 = 400.0;
const INNER_RADIUS: f32 = 110.0;
const OUTER_RADIUS: f32 = 230.0;
const STEP_SIZE: f32 = 2.0;
const RECORDING_CAP: usize = 1000;
const RESTART_X: f32 = 70.0;
const RAY_RANGE: f32 = 100.0;
const CARS: usize = 1;

fn create_network() -> NeuralNetwork {
    let input_vectors = array![
        [2.0, 1.5],
        [2.0, 1.0],
        [1.0, 1.5],
        [1.5, 2.0],
        [2.5, 0.5],
        [2.0, 0.5],
        [2.5, 1.0],
        [1.0, 1.0],
    ];

    let targets = array![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];

    let hidden = 8;

    let learning_rate = 0.05;

    let network = NeuralNetwork::new(input_vectors, targets, hidden, learning_rate);

    return network;
}

fn create_driving_network(inputs: Array2<f32>, targets: Array1<f32>) -> NeuralNetwork {
    let hidden = 8;

    let learning_rate = 0.05;

    let network = NeuralNetwork::new(inputs, targets, hidden, learning_rate);

    return network;
}

fn train_network(network: &mut NeuralNetwork) -> Vec<f32> {
    network.train(100)
}

fn create_evolving(input_len: usize, output_len: usize, hidden_len: usize) -> EvolvingNetwork {
    EvolvingNetwork::new(input_len, output_len, hidden_len)
}

fn is_on_road(x: f32, y: f32) -> bool {
    let closest = x.clamp(CENTER_X1, CENTER_X2);
    let dist = (x - closest).hypot(y - CENTER_Y);
    dist <= OUTER_RADIUS - 4.0 && dist >= INNER_RADIUS + 4.0
}

fn side_of_checkpoint(x: f32, y: f32, cp: &Checkpoint) -> f32 {
    let ax = cp.ox - cp.ix;
    let ay = cp.oy - cp.iy;
    let bx = x - cp.ix;
    let by = y - cp.iy;
    ax * by - bx * ay
}

fn did_cross_checkpoint(x1: f32, y1: f32, x2: f32, y2: f32, cp: &Checkpoint) -> bool {
    let side1 = side_of_checkpoint(x1, y1, cp);
    let side2 = side_of_checkpoint(x2, y2, cp);
    side1 < 0.0 && side2 > 0.0
}

fn raycast(x: f32, y: f32, angle: f32, max_range: f32) -> f32 {
    let mut steps = 0;
    let mut px = x;
    let mut py = y;
    let angle_cos = angle.cos();
    let angle_sin = angle.sin();

    while is_on_road(px, py) && steps as f32 * STEP_SIZE < max_range {
        steps += 1;

        px += STEP_SIZE * angle_cos;
        py += STEP_SIZE * angle_sin;
    }

    draw_line(x, y, px, py, 4.0, GRAY);

    ((steps as f32 * STEP_SIZE) / max_range).clamp(0.0, 1.0)
}

fn get_rays(car: &Car) -> Vec<f32> {
    let ray_angles = [-45.0, 0.0, 45.0];
    let mut rays: Vec<f32> = vec![];

    for angle in ray_angles {
        rays.push(raycast(car.x, car.y, car.angle + angle.to_radians(), RAY_RANGE));
    }

    return rays;
}

fn center_steering(steering: f32) -> f32 {
    (steering + 1.0) / 2.0
}

#[macroquad::main("Car Game")]
async fn main() {
    let car = Car { x: RESTART_X, y: CENTER_Y, angle: (-90.0).to_radians(), speed: 0.0, alive: true };
    let network = create_evolving(3, 1, 8);
    let agent = EvolvingAgent::new(network, car);
    let mut living = CARS;
    let mut agents = vec![agent; CARS];
    let checkpoints = vec![
        Checkpoint { ox: CENTER_X1 - OUTER_RADIUS, oy: CENTER_Y, ix: CENTER_X1 - INNER_RADIUS, iy: CENTER_Y },
        Checkpoint { ox: CENTER_X1 + OUTER_RADIUS, oy: CENTER_Y - OUTER_RADIUS, ix: CENTER_X1 + OUTER_RADIUS, iy: CENTER_Y - INNER_RADIUS },
        Checkpoint { ox: CENTER_X1 + OUTER_RADIUS, oy: CENTER_Y + OUTER_RADIUS, ix: CENTER_X1 + OUTER_RADIUS, iy: CENTER_Y + INNER_RADIUS },
        Checkpoint { ox: CENTER_X2 + OUTER_RADIUS, oy: CENTER_Y, ix: CENTER_X2 + INNER_RADIUS, iy: CENTER_Y },
    ];

    loop {
        clear_background(RED);

        draw_circle(CENTER_X1, CENTER_Y, OUTER_RADIUS, BLACK);
        draw_circle(CENTER_X2, CENTER_Y, OUTER_RADIUS, BLACK);
        draw_rectangle(CENTER_X1, CENTER_Y - OUTER_RADIUS, OUTER_RADIUS * 2.0, OUTER_RADIUS * 2.0, BLACK);

        draw_circle(CENTER_X1, CENTER_Y, INNER_RADIUS, RED);
        draw_circle(CENTER_X2, CENTER_Y, INNER_RADIUS, RED);
        draw_rectangle(CENTER_X1, CENTER_Y - INNER_RADIUS, OUTER_RADIUS * 2.0, INNER_RADIUS * 2.0, RED);

        for c in &checkpoints {
            draw_line(c.ix, c.iy, c.ox, c.oy, 10.0, Color { r: 0.0, g: 0.0, b: 255.0, a: 0.4 })
        }

        next_frame().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Horizontal checkpoint from inner (0,0) to outer (10,0).
    fn cp() -> Checkpoint {
        Checkpoint { ix: 0.0, iy: 0.0, ox: 10.0, oy: 0.0 }
    }

    fn vcp() -> Checkpoint {
        Checkpoint { ix: 0.0, iy: 0.0, ox: 0.0, oy: 10.0 }
    }

    #[test]
    fn sides_have_opposite_signs() {
        let below = side_of_checkpoint(5.0, -3.0, &cp());
        let above = side_of_checkpoint(5.0, 3.0, &cp());
        assert!(below < 0.0);
        assert!(above > 0.0);
    }
    
    #[test]
    fn point_on_the_line_is_zero() {
        assert_eq!(side_of_checkpoint(5.0, 0.0, &cp()), 0.0);
    }
    

    #[test]
    fn vertical_crossing_counts() {
        // negative side -> positive side
        assert!(did_cross_checkpoint(5.0, 3.0, -5.0, 3.0, &vcp()));
    }

    #[test]
    fn forward_crossing_counts() {
        // negative side -> positive side
        assert!(did_cross_checkpoint(5.0, -3.0, 5.0, 3.0, &cp()));
    }

    #[test]
    fn backward_crossing_does_not_count() {
        assert!(!did_cross_checkpoint(5.0, 3.0, 5.0, -3.0, &cp()));
    }

    #[test]
    fn staying_on_one_side_is_a_miss() {
        assert!(!did_cross_checkpoint(5.0, -3.0, 5.0, -1.0, &cp()));
    }

    #[test]
    fn crossing_the_infinite_line_beyond_the_segment_is_a_miss() {
        assert!(!did_cross_checkpoint(20.0, -3.0, 20.0, 3.0, &cp()));
        assert!(!did_cross_checkpoint(-2.0, -3.0, -2.0, 3.0, &cp()));
    }

    #[test]
    fn standing_still_is_a_miss() {
        assert!(!did_cross_checkpoint(5.0, 3.0, 5.0, 3.0, &cp()));
    }

    #[test]
    fn diagonal_crossing_counts() {
        assert!(did_cross_checkpoint(2.0, -4.0, 8.0, 4.0, &cp()));
    }
}