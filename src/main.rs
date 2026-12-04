#![allow(dead_code)]
mod neural;
mod brain;
mod car;

use macroquad::prelude::*;
use ndarray_rand::rand::{Rng, rng};
use ndarray::{Array1, ArrayView1, Array2, array};
use neural::NeuralNetwork;
use brain::{EvolvingNetwork, EvolvingAgent};
use car::{Car, Checkpoint, Controls};
use std::vec::Vec;
use std::f32::consts::PI;

const CENTER_X1: f32 = 240.0;
const CENTER_X2: f32 = CENTER_X1 + 2.0 * OUTER_RADIUS;
const CENTER_Y: f32 = 400.0;
const INNER_RADIUS: f32 = 110.0;
const OUTER_RADIUS: f32 = 230.0;
const MAP_WIDTH: usize = 1004;

const RESTART_X: f32 = 231.0;
const RESTART_Y: f32 = 495.0;
const RESTART_ANGLE: f32 = -75.0;

const RAYS: usize = 7;
const RAY_RANGE: f32 = 100.0;
const STEP_SIZE: f32 = 4.0;
const ANGLES: [f32; RAYS] = [deg_to_rad(-90.0), deg_to_rad(-45.0), deg_to_rad(-20.0), deg_to_rad(0.0), deg_to_rad(20.0), deg_to_rad(45.0), deg_to_rad(90.0)];

const CARS: usize = 50;
const SIM_DT: f32 = 1.0 / 60.0;
const CHECKPOINT_TIMEOUT: f32 = 10.0;
const GENERATION_TIMEOUT: f32 = 45.0;
const ELITE_COUNT: usize = 4;

const fn deg_to_rad(deg: f32) -> f32 {
    deg  * (PI / 180.0)
}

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

fn is_on_road(road: &[u8], x: f32, y: f32) -> bool {
    let px = x as usize;
    let py = y as usize;
    road[py * MAP_WIDTH + px] != 0
}

/// Takes 6 arguments, first x and y of a point, then the line end and start
fn side_of_line(px: f32, py: f32, lx1: f32, ly1: f32, lx2: f32, ly2: f32) -> f32 {
    let ax = lx2 - lx1;
    let ay = ly2 - ly1;
    let bx = px - lx1;
    let by = py - ly1;
    ax * by - bx * ay
}

/// Takes a car's previous and current positions and a checkpoint,
/// and checks if the car crossed the checkpoint moving forward.
fn did_cross_checkpoint(x1: f32, y1: f32, x2: f32, y2: f32, cp: &Checkpoint) -> bool {
    let car1 = side_of_line(x1, y1, cp.ix, cp.iy, cp.ox, cp.oy);
    let car2 = side_of_line(x2, y2, cp.ix, cp.iy, cp.ox, cp.oy);
    let check1 = side_of_line(cp.ix, cp.iy, x1, y1, x2, y2);
    let check2 = side_of_line(cp.ox, cp.oy, x1, y1, x2, y2);
    (car1 < 0.0 && car2 > 0.0) && (check1 * check2 < 0.0)
}

fn raycast(road: &[u8], x: f32, y: f32, angle_sc: (f32, f32), max_range: f32) -> f32 {
    let mut dist = 0.0;
    let mut px = x;
    let mut py = y;
    let step_x = STEP_SIZE * angle_sc.0;
    let step_y = STEP_SIZE * angle_sc.1;

    while is_on_road(road, px, py) && dist < max_range {
        dist += STEP_SIZE;

        px += step_x;
        py += step_y;
    }

    (dist / max_range).clamp(0.0, 1.0)
}

fn get_rays(road: &[u8], car: &Car) -> [f32; RAYS] {
    let mut rays = [0.0; RAYS];

    for i in 0..RAYS {
        let angle = car.angle + ANGLES[i];
        rays[i] = raycast(road, car.x, car.y, (angle.cos(), angle.sin()), RAY_RANGE);
    }

    return rays;
}

fn get_inputs(road: &[u8], car: &Car) -> [f32; RAYS + 1] {
    let rays = get_rays(road, car);
    let mut inputs = [0.0; RAYS + 1];

    for (i, &ray) in rays.iter().enumerate() {
        inputs[i] = ray;
    }

    inputs[RAYS] = car.speed / car::MAX_SPEED;

    inputs
}

fn center_value(val: f32) -> f32 {
    (val + 1.0) / 2.0
}

fn update_agent(road: &[u8], agent: &mut EvolvingAgent, cp: &Checkpoint, dt: f32) {
    if !agent.car.alive { return }
    let prev_x = agent.car.x;
    let prev_y = agent.car.y;
    let inputs = get_inputs(road, &agent.car);
    let control = agent.brain.predict(ArrayView1::from(&inputs));
    let controls = Controls { steering: control[0], throttle: 0.75 * control[1] + 0.25 };
    agent.car.update(&controls, dt);

    if !is_on_road(road, agent.car.x, agent.car.y) {
        agent.car.alive = false;
    }

    if did_cross_checkpoint(prev_x, prev_y, agent.car.x, agent.car.y, cp) {
        agent.crossed_checkpoint();
    } else {
        agent.time_last_checkpoint += dt;
    }

    if agent.time_last_checkpoint >= CHECKPOINT_TIMEOUT {
        agent.car.alive = false;
    }
}

fn get_closeness_score(cx: f32, cy: f32, cp1: &Checkpoint, cp2: &Checkpoint) -> f32 {
    let midx1 = (cp1.ix + cp1.ox) / 2.0;
    let midy1 = (cp1.iy + cp1.oy) / 2.0;
    let midx2 = (cp2.ix + cp2.ox) / 2.0;
    let midy2 = (cp2.iy + cp2.oy) / 2.0;

    let gap = (midx1 - midx2).hypot(midy1 - midy2);
    let dist = (cx - midx2).hypot(cy - midy2);

    (1.0 - (dist / gap)).clamp(0.0, 1.0)
}

fn get_time_score(time: f32, tcheckpoints: f32) -> f32 {
    if tcheckpoints == 0.0 { return 0.0 }
    let avg = time / tcheckpoints;
    1.0 - avg / CHECKPOINT_TIMEOUT
}

fn calc_fitness(agent: &EvolvingAgent, checkpoints: &[Checkpoint]) -> f32 {
    let score = agent.next_checkpoint as f32 
        + 0.3 * get_closeness_score(agent.car.x, agent.car.y, &checkpoints[(agent.next_checkpoint + checkpoints.len() - 1) % checkpoints.len()], &checkpoints[agent.next_checkpoint % checkpoints.len()])
        + 0.7 * get_time_score(agent.time_total_checkpoints, agent.next_checkpoint as f32);

    score
}

fn compute_bool_map(road: &Image) -> Vec<u8> {
    let width = road.width();
    let height = road.height();
    let mut map = vec![0_u8; width * height];

    for i in 0..width {
        for j in 0..height {
            let pixel = road.get_pixel(i as u32, j as u32);

            map[j * width + i] = if pixel.g <= 0.1 { 1 } else { 0 };
        }
    }

    map
}

#[macroquad::main("Car Game")]
async fn main() {
    let track = load_image("./Track.png").await.unwrap();
    let track_t = Texture2D::from_image(&track);
    let track_map = compute_bool_map(&track);
    let car = Car { x: RESTART_X, y: RESTART_Y, angle: (RESTART_ANGLE).to_radians(), speed: 0.0, alive: true, braking: false };
    let mut agents = (0..CARS)
        .map(|_| EvolvingAgent::new(
            create_evolving(RAYS + 1, 2, 8),
            car.clone(),
        ))
        .collect::<Vec<_>>();
    let checkpoints = vec![
        Checkpoint { ox: 183.0, oy: 398.0, ix: 303.0, iy: 395.0 },
        Checkpoint { ox: 348.0, oy: 126.0, ix: 383.0, iy: 240.0 },
        Checkpoint { ox: 631.0, oy: 110.0, ix: 624.0, iy: 228.0 },
        Checkpoint { ox: 676.0, oy: 427.0, ix: 626.0, iy: 317.0 },
        Checkpoint { ox: 761.0, oy: 581.0, ix: 645.0, iy: 617.0 },
        Checkpoint { ox: 543.0, oy: 801.0, ix: 587.0, iy: 694.0 },
        Checkpoint { ox: 281.0, oy: 819.0, ix: 308.0, iy: 706.0 },
        Checkpoint { ox: 132.0, oy: 580.0, ix: 247.0, iy: 615.0 },
    ];
    let mut generation = 0 as usize;
    let mut last_printed = 0;
    let mut gen_time = 0.0;
    let mut best = 0.0;
    let mut fastest = 0.0;
    let mut avg = 0.0;
    let mut generator = rng();
    let mut paused = true;
    let mut ff = 1;
    let mut headless = false;

    loop {
        if is_key_pressed(KeyCode::Space) {
            paused = !paused;
        }

        if is_key_pressed(KeyCode::H) {
            headless = !headless;
        }

        if is_key_pressed(KeyCode::Key1) {
            ff = 1;
        }

        if is_key_pressed(KeyCode::Key2) {
            ff = 2;
        }

        if is_key_pressed(KeyCode::Key3) {
            ff = 5;
        }

        if is_key_pressed(KeyCode::Key4) {
            ff = 10;
        }

        if is_key_pressed(KeyCode::Key5) {
            ff = 20;
        }

        if is_key_pressed(KeyCode::Key6) {
            ff = 50;
        }

        if is_key_pressed(KeyCode::Key7) {
            ff = 100;
        }

        if is_key_pressed(KeyCode::Key8) {
            ff = 500;
        }

        if is_key_pressed(KeyCode::Key9) {
            ff = 1000;
        }

        let before = get_time();
        if !paused {
            for _ in 0..ff {
                for agent in &mut agents {
                    let index = agent.next_checkpoint;
                    update_agent(&track_map, agent, &checkpoints[index % checkpoints.len()], SIM_DT);
                }

                let all_dead = agents.iter().all(|a| !a.car.alive);

                if gen_time >= GENERATION_TIMEOUT || all_dead {
                    generation += 1;
                    gen_time = 0.0;
                    avg = 0.0;

                    for agent in &mut agents {
                        let fitness = calc_fitness(agent, &checkpoints);
                        agent.update_fitness(fitness);
                        avg += fitness;
                    }

                    agents.sort_by(|a, b| (&b.fitness).total_cmp(&a.fitness));
                    let elites: Vec<EvolvingNetwork> = agents[0..ELITE_COUNT]
                                                        .iter()
                                                        .map(|a| a.brain.clone())
                                                        .collect();
                    let top = &agents[0].clone();
                    best = top.fitness;
                    fastest = top.time_total_checkpoints;
                    
                    println!("-----Gen {}-----", generation);
                    for i in 0..agents.len() {
                        print!("{}: {}/8 Checkpoints, Score: {}", if agents[i].car.alive { "A" } else { "X" }, agents[i].next_checkpoint, agents[i].fitness);
                        if i < ELITE_COUNT {
                            agents[i].brain.clone_from(&elites[i]);
                            println!();
                        } else {
                            let elite_idx = generator.random_range(0..ELITE_COUNT);
                            agents[i].brain.clone_from(&elites[elite_idx]);
                            agents[i].brain.mutate(&mut generator);
                            println!(" - {}", elite_idx);
                        }

                        agents[i].reset();
                    }
                }

                gen_time += SIM_DT;
            }
        }
        let after = get_time();

        if !headless {

            clear_background(Color { r: 0.0, g: 255.0, b: 0.0, a: 1.0 });

            // draw_circle(CENTER_X1, CENTER_Y, OUTER_RADIUS, BLACK);
            // draw_circle(CENTER_X2, CENTER_Y, OUTER_RADIUS, BLACK);
            // draw_rectangle(CENTER_X1, CENTER_Y - OUTER_RADIUS, OUTER_RADIUS * 2.0, OUTER_RADIUS * 2.0, BLACK);

            // draw_circle(CENTER_X1, CENTER_Y, INNER_RADIUS, RED);
            // draw_circle(CENTER_X2, CENTER_Y, INNER_RADIUS, RED);
            // draw_rectangle(CENTER_X1, CENTER_Y - INNER_RADIUS, OUTER_RADIUS * 2.0, INNER_RADIUS * 2.0, RED);

            draw_texture(&track_t, 0., 0., WHITE);

            draw_text(format!("Generation: {generation}"), 10.0, 20.0, 20.0, DARKGRAY);
            draw_text(format!("Generation Time: {gen_time}"), 10.0, 50.0, 20.0, DARKGRAY);
            draw_text(format!("Top Score: {best}"), 10.0, 80.0, 20.0, DARKGRAY);
            draw_text(format!("Avg. Score: {}", avg / CARS as f32), 10.0, 110.0, 20.0, DARKGRAY);
            draw_text(format!("fastest: {}", fastest), 10.0, 140., 20., DARKGRAY);
            draw_text(format!("Frame time: {:.2} ms", (after - before) * 1000.0), 10.0, 170.0, 20.0, DARKGRAY);

            if paused {
                draw_text("PAUSED", 10.0, 200.0, 20.0, DARKGRAY);
            }

            for c in &checkpoints {
                draw_line(c.ix, c.iy, c.ox, c.oy, 10.0, Color { r: 0.0, g: 0.0, b: 255.0, a: 0.4 })
            }

            
            for (i, agent) in agents.iter().enumerate() {
                let color = if agent.car.alive {
                    if i == 0 {
                        YELLOW
                    } else {
                        BLUE
                    }
                } else {
                    RED
                };
                draw_line(agent.car.x, agent.car.y, agent.car.front_x(), agent.car.front_y(), 25.0, color);
                if agent.car.braking { draw_circle(agent.car.front_x(), agent.car.front_y(), 2.0, RED); }
            }
        } else {
            if generation != last_printed {
                if generation % 10 == 0 {
                    println!("Gen: {generation}");
                    println!("Frame time: {:.2}", (after - before) * 1000.0);
                }
                
                last_printed = generation;
            }
        }
        
        next_frame().await
    }
}