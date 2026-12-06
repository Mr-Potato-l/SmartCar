mod neural;
mod brain;
mod car;

use macroquad::prelude::*;
use ndarray_rand::rand::{Rng, rng};
use ndarray::{ArrayView1};
use brain::{EvolvingNetwork, EvolvingAgent};
use car::{Car, Checkpoint, Controls};
use std::vec::Vec;
use std::f32::consts::PI;
const MAP_WIDTH: usize = 1004;

const RESTART_X: f32 = 231.0;
const RESTART_Y: f32 = 495.0;
const RESTART_ANGLE: f32 = -75.0;

const RAYS: usize = 7;
const RAY_RANGE: f32 = 300.0;
const STEP_SIZE: f32 = 5.0;
const ANGLES: [f32; RAYS] = [deg_to_rad(-90.0), deg_to_rad(-45.0), deg_to_rad(-20.0), deg_to_rad(0.0), deg_to_rad(20.0), deg_to_rad(45.0), deg_to_rad(90.0)];
const INPUTS: usize = RAYS + 5;

const CARS: usize = 50;
const SIM_DT: f32 = 1.0 / 60.0;
const CHECKPOINT_TIMEOUT: f32 = 5.0;
const GENERATION_TIMEOUT: f32 = 30.0;
const ELITE_COUNT: usize = 6;

const fn deg_to_rad(deg: f32) -> f32 {
    deg  * (PI / 180.0)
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

fn get_closest_point_on_line(car: &Car, cp: &Checkpoint) -> (f32, f32) {
    let ax = cp.ix - cp.ox;
    let ay = cp.iy - cp.oy;
    let bx = car.x - cp.ox;
    let by = car.y - cp.oy;

    let dot1 = ax * bx + ay * by;
    let dot2 = ax * ax + ay * ay;

    let t = (dot1 / dot2).clamp(0.0, 1.0);

    (cp.ox + ax * t, cp.oy + ay * t)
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

fn get_relative_angle_to_checkpoint(car: &Car, cp: &Checkpoint) -> (f32, f32) {
    let (px, py) = get_closest_point_on_line(car, cp);
    let gapx = px - car.x;
    let gapy = py - car.y;
    let angle = gapy.atan2(gapx);
    let target = angle - car.angle;
    
    (target.sin(), target.cos())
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

fn get_inputs(road: &[u8], car: &Car, cp1: &Checkpoint, cp2: &Checkpoint) -> [f32; INPUTS] {
    let rays = get_rays(road, car);
    let mut inputs = [0.0; INPUTS];

    for (i, &ray) in rays.iter().enumerate() {
        inputs[i] = ray;
    }

    inputs[RAYS] = car.speed / car::MAX_SPEED;

    let cp_current = get_relative_angle_to_checkpoint(car, cp1);
    inputs[RAYS + 1] = cp_current.0;
    inputs[RAYS + 2] = cp_current.1;

    let cp_next = get_relative_angle_to_checkpoint(car, cp2);
    inputs[RAYS + 3] = cp_next.0;
    inputs[RAYS + 4] = cp_next.1;

    inputs
}

fn update_agent(road: &[u8], agent: &mut EvolvingAgent, cps: &[Checkpoint], dt: f32) {
    if !agent.car.alive { return }
    let prev_x = agent.car.x;
    let prev_y = agent.car.y;
    let index = agent.next_checkpoint % cps.len();
    let idx_next = (agent.next_checkpoint + 1) % cps.len();
    let inputs = get_inputs(road, &agent.car, &cps[index], &cps[idx_next]);
    let control = agent.brain.predict(ArrayView1::from(&inputs));
    let controls = Controls { steering: control[0], throttle: control[1] };
    agent.car.update(&controls, dt);

    if !is_on_road(road, agent.car.x, agent.car.y) {
        agent.car.alive = false;
    }

    if did_cross_checkpoint(prev_x, prev_y, agent.car.x, agent.car.y, &cps[index]) {
        agent.crossed_checkpoint();
    } else {
        agent.time_last_checkpoint += dt;
    }

    if agent.car.braking {
        agent.brake_time += dt;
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

    (1.0 - avg / CHECKPOINT_TIMEOUT).clamp(0.0, 1.0)
}

fn calc_fitness(agent: &EvolvingAgent, checkpoints: &[Checkpoint]) -> f32 {
    let mut score = agent.next_checkpoint as f32 
        + 0.3 * get_closeness_score(agent.car.x, agent.car.y, &checkpoints[(agent.next_checkpoint + checkpoints.len() - 1) % checkpoints.len()], &checkpoints[agent.next_checkpoint % checkpoints.len()])
        + 0.7 * get_time_score(agent.time_total_checkpoints, agent.next_checkpoint as f32);
    
    if !agent.car.alive {
        score -= 0.2;
    }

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
            create_evolving(INPUTS, 2, 8),
            car.clone(),
        ))
        .collect::<Vec<_>>();
    let checkpoints = vec![
        Checkpoint { ox: 183.0, oy: 398.0, ix: 303.0, iy: 395.0 },
        Checkpoint { ox: 348.0, oy: 126.0, ix: 383.0, iy: 240.0 },
        Checkpoint { ox: 631.0, oy: 110.0, ix: 625.0, iy: 232.0 },
        Checkpoint { ox: 842.0, oy: 246.0, ix: 715.0, iy: 272.0 },
        Checkpoint { ox: 676.0, oy: 427.0, ix: 626.0, iy: 317.0 },
        Checkpoint { ox: 645.0, oy: 466.0, ix: 550.0, iy: 541.0 },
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
    let mut ff = 1;
    let mut paused = true;
    let mut headless = false;
    let mut testing = false;
    let mut mutate = true;

    loop {
        if is_key_pressed(KeyCode::Space) {
            paused = !paused;
        }

        if is_key_pressed(KeyCode::H) {
            headless = !headless;
        }

        if is_key_pressed(KeyCode::T) {
            testing = true;
        }

        if is_key_pressed(KeyCode::M) {
            mutate = !mutate;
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
        if !paused && !testing {
            for _ in 0..ff {
                for agent in &mut agents {
                    update_agent(&track_map, agent, &checkpoints, SIM_DT);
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

                    let mut brake_total = 0.0;
                    for agent in &agents[0..ELITE_COUNT] {
                        brake_total += agent.brake_time;
                    }
                    
                    for i in 0..agents.len() {
                        if mutate {
                            if i < ELITE_COUNT - 3 {
                                agents[i].brain.clone_from(&elites[i]);
                                agents[i].is_elite = true;
                            } else if i < ELITE_COUNT {
                                agents[i].brain.clone_from(&elites[i]);
                                agents[i].is_elite = true;
                                agents[i].brain.mutate(&mut generator, 0.4);
                            } else if i < CARS - 8 {
                                let elite_idx = generator.random_range(0..ELITE_COUNT);
                                agents[i].brain.clone_from(&elites[elite_idx]);
                                agents[i].brain.mutate(&mut generator, 1.0);
                                agents[i].is_elite = false;
                            } else {
                                let elite_idx = generator.random_range(0..ELITE_COUNT);
                                agents[i].brain.clone_from(&elites[elite_idx]);
                                agents[i].brain.mutate(&mut generator, 3.0);
                                agents[i].is_elite = false;
                            }
                        }

                        agents[i].reset();
                    }

                    if generation >= 200 && brake_total == 0.0 {
                        agents = (0..CARS)
                            .map(|_| EvolvingAgent::new(
                            create_evolving(INPUTS, 2, 8),
                                car.clone(),
                            ))
                            .collect::<Vec<_>>();

                        generation = 0;
                        gen_time = 0.0;
                    }
                }

                gen_time += SIM_DT;
            }
        }
        let after = get_time();

        if !headless {

            clear_background(Color { r: 0.0, g: 255.0, b: 0.0, a: 1.0 });

            draw_texture(&track_t, 0., 0., WHITE);

            draw_text(format!("Generation: {generation}"), 10.0, 20.0, 20.0, DARKGRAY);
            draw_text(format!("Generation Time: {gen_time}"), 10.0, 50.0, 20.0, DARKGRAY);
            draw_text(format!("Top Score: {best}"), 10.0, 80.0, 20.0, DARKGRAY);
            draw_text(format!("Avg. Score: {}", avg / CARS as f32), 10.0, 110.0, 20.0, DARKGRAY);
            draw_text(format!("fastest: {}", fastest), 10.0, 140., 20., DARKGRAY);
            draw_text(format!("Frame time: {:.2} ms", (after - before) * 1000.0), 10.0, 170.0, 20.0, DARKGRAY);
            draw_text(format!("Mutation: {}", if mutate { "ON" } else { "OFF" }), 10.0, 200.0, 20.0, DARKGRAY);
            draw_text(format!("Mouse: ({}, {})", mouse_position().0, mouse_position().1), 10.0, 230.0, 20.0, DARKGRAY);

            if paused {
                draw_text("PAUSED", 10.0, 260.0, 20.0, DARKGRAY);
            }

            for c in &checkpoints {
                draw_line(c.ix, c.iy, c.ox, c.oy, 10.0, Color { r: 0.0, g: 0.0, b: 255.0, a: 0.4 })
            }
            
            for agent in &agents {
                let color = if agent.car.alive {
                    if agent.is_elite {
                        YELLOW
                    } else {
                        Color { r: 0.0, g: 0.47, b: 0.95, a: 0.2 }
                    }
                } else {
                    Color { r: 0.9, g: 0.16, b: 0.22, a: 0.2 }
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