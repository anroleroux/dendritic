use dendritic::{
    network::{Network, TaskRecord},
    network_config::NetworkConfig,
};

const CONFIG: &str = include_str!("../configs/walker.toml");

/// The example, shortened, with faster learning to match.
fn short() -> NetworkConfig {
    let mut c = NetworkConfig::parse(CONFIG).unwrap();
    c.simulation.duration = 21.0;
    c.reward_plasticity.as_mut().unwrap().pairing.amplitude = 0.12;
    c.recording.windows.clear();
    c
}

fn run(c: &NetworkConfig) -> TaskRecord {
    Network::new(c).run().task.unwrap()
}

/// Share of the last `n` steps that went towards the target.
fn late_success(task: &TaskRecord, n: usize) -> f64 {
    let last = &task.decisions[task.decisions.len() - n..];
    last.iter().filter(|d| d.reward > 0.0).count() as f64 / n as f64
}

#[test]
fn learns_to_step_towards_the_target() {
    let success = late_success(&run(&short()), 30);
    assert!(success > 0.75, "{success}");
}

/// The senses and motors are not matched by where they sit on the sheet: with
/// the motor regions swapped the opposite mapping is learned.
#[test]
fn learns_the_opposite_mapping_when_the_motors_are_swapped() {
    let mut c = short();
    let t = c.task.as_mut().unwrap();
    std::mem::swap(&mut t.step_left, &mut t.step_right);
    let success = late_success(&run(&c), 30);
    assert!(success > 0.75, "{success}");
}

#[test]
fn learns_nothing_useful_without_reward() {
    let mut c = short();
    c.task.as_mut().unwrap().reward = false;
    let success = late_success(&run(&c), 40);
    assert!(success < 0.7, "{success}");
}

#[test]
fn walker_and_reward_follow_the_rules() {
    let mut c = short();
    c.simulation.duration = 6.0;
    let task = run(&c);
    // One decision per 300 ms.
    assert_eq!(task.decisions.len(), 20);
    for d in &task.decisions {
        assert!(d.walker < task.track && d.target < task.track);
        assert_ne!(d.walker, d.target);
        let voted = d.right_spikes.cmp(&d.left_spikes);
        assert_eq!(d.reward > 0.0, voted == d.target.cmp(&d.walker), "{d:?}");
    }
    for pair in task.decisions.windows(2) {
        let reached = pair[0].walker as i32 + pair[0].step;
        assert_eq!(pair[1].walker as i32, reached);
        if reached != pair[0].target as i32 {
            assert_eq!(pair[1].target, pair[0].target);
        }
    }
}

#[test]
fn bad_task_configs_are_rejected() {
    for (from, to) in [
        ("step_left  = \"step left\"", "step_left = \"nowhere\""),
        ("track      = 15", "track = 1"),
        ("columns = [0, 20]", "columns = [0, 41]"),
        ("rewarded = true", "rewarded = true\nplastic = true"),
        (
            "[reward_plasticity]\npairing = { amplitude = 0.04, tau_rise = 1.2",
            "[reward_plasticity]\npairing = { amplitude = 0.04, tau_rise = 30.0",
        ),
    ] {
        assert!(CONFIG.contains(from), "{from}");
        assert!(
            NetworkConfig::parse(&CONFIG.replacen(from, to, 1)).is_err(),
            "{to}"
        );
    }
    let start = CONFIG.find("[task]").unwrap();
    let end = CONFIG.find("[neuron.excitatory]").unwrap();
    let without_task = format!("{}{}", &CONFIG[..start], &CONFIG[end..]);
    assert!(NetworkConfig::parse(&without_task).is_err());
}
