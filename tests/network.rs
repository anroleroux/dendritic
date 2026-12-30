use dendritic::{
    network::Network,
    network_config::{Direction, NetworkConfig, Probe, Site},
};

const CONFIG: &str = include_str!("../configs/network_2d.toml");

/// The example network on a smaller sheet and a shorter run.
fn small() -> NetworkConfig {
    let mut c = NetworkConfig::parse(CONFIG).unwrap();
    c.topology.width = 30;
    c.topology.height = 14;
    c.simulation.duration = 8.0;
    c.recording.windows = vec![[7.0, 8.0]];
    c.recording.probes = vec![Probe::Flat([15, 7])];
    c
}

fn point_the_bar(c: &mut NetworkConfig, direction: Direction) {
    for bar in c.input.iter_mut().filter_map(|i| i.bar.as_mut()) {
        bar.direction = direction;
    }
}

/// Mean change of rightward minus leftward connections, in percentage points.
fn rightward_bias(network: &Network) -> f64 {
    let learned = network.learned_by_offset();
    let mean = |side: &dyn Fn(i32) -> bool| {
        let x: Vec<f64> = learned
            .iter()
            .filter(|(o, _)| side(*o))
            .map(|(_, w)| *w)
            .collect();
        x.iter().sum::<f64>() / x.len() as f64
    };
    mean(&|o| (1..=4).contains(&o)) - mean(&|o| (-4..=-1).contains(&o))
}

#[test]
fn connections_respect_the_configured_topology() {
    let c = small();
    let network = Network::new(&c);
    let (width, n) = (c.topology.width as u32, network.inhibitory.len());
    assert_eq!(n, 30 * 14);
    assert_eq!(network.inhibitory.iter().filter(|i| **i).count(), n / 5);

    let mut basal_inputs = vec![0; n];
    for (l, _) in network.synapses() {
        assert_ne!(l.source, l.target);
        let dx = (l.source % width) as f64 - (l.target % width) as f64;
        let dy = (l.source / width) as f64 - (l.target / width) as f64;
        let limit = if l.site == Site::Apical { 16.0 } else { 8.0 };
        assert!(dx.hypot(dy) <= limit, "{l:?}");
        if l.plastic {
            assert!(
                !network.inhibitory[l.source as usize] && !network.inhibitory[l.target as usize]
            );
        }
        if l.plastic && l.site == Site::Basal {
            basal_inputs[l.target as usize] += 1;
        }
    }
    // A neuron in the middle has plenty of candidates; one in a corner has fewer.
    assert!(basal_inputs.iter().all(|&k| k <= 60));
    assert!(basal_inputs.contains(&60));
}

/// STDP should strengthen connections pointing the way the bar moves, because
/// there the source fires shortly before the target.
#[test]
fn network_learns_the_direction_of_motion() {
    for (direction, sign) in [(Direction::Right, 1.0), (Direction::Left, -1.0)] {
        let mut c = small();
        point_the_bar(&mut c, direction);
        let mut network = Network::new(&c);
        network.run();
        let bias = rightward_bias(&network);
        assert!(bias * sign > 3.0, "{direction:?}: rightward bias {bias:.1}");
    }
}

#[test]
fn without_the_bar_no_direction_is_preferred() {
    let mut c = small();
    c.input.retain(|i| i.bar.is_none());
    let mut network = Network::new(&c);
    network.run();
    let bias = rightward_bias(&network);
    assert!(bias.abs() < 1.0, "rightward bias {bias:.1}");
}

#[test]
fn only_the_seed_decides_the_run_not_the_number_of_threads() {
    let spikes = |seed| {
        let mut c = small();
        c.simulation.duration = 1.0;
        c.simulation.seed = seed;
        c.recording.windows = vec![[0.0, 1.0]];
        let w = Network::new(&c).run().windows.remove(0);
        (w.spike_ms, w.spike_neuron)
    };
    let one_thread = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    assert_eq!(spikes(1), one_thread.install(|| spikes(1)));
    assert_ne!(spikes(1), spikes(2));
}

#[test]
fn balancing_pulls_firing_towards_the_target_rate() {
    let final_rate = |enabled| {
        let mut c = small();
        c.homeostasis.enabled = enabled;
        c.homeostasis.target_rate = 2.0;
        c.homeostasis.gain = 0.2;
        c.homeostasis.tau_rate = 1.0;
        let hz = Network::new(&c).run().excitatory_hz;
        let last = &hz[hz.len() - 20..];
        last.iter().sum::<f32>() / last.len() as f32
    };
    let (balanced, free) = (final_rate(true), final_rate(false));
    assert!(
        balanced > 0.0 && balanced < free,
        "balanced {balanced:.2}, free {free:.2}"
    );
}

#[test]
fn balancing_stops_apical_synapses_from_only_growing() {
    let apical_change = |enabled| {
        let mut c = small();
        c.homeostasis.enabled = enabled;
        let mut network = Network::new(&c);
        network.run();
        let changes: Vec<f64> = network
            .synapses()
            .filter(|(l, _)| l.plastic && l.site == Site::Apical)
            .map(|(_, s)| s.weight / s.initial - 1.0)
            .collect();
        let mean = changes.iter().sum::<f64>() / changes.len() as f64;
        let weakened = changes.iter().filter(|x| **x < 0.0).count();
        (mean, weakened)
    };
    let (free_mean, free_weakened) = apical_change(false);
    let (mean, weakened) = apical_change(true);
    assert_eq!(free_weakened, 0);
    assert!(weakened > 0);
    assert!(
        mean < 0.5 * free_mean,
        "balanced {mean:.3}, free {free_mean:.3}"
    );
}

#[test]
fn silent_without_input() {
    let mut c = small();
    c.simulation.duration = 1.0;
    c.recording.windows.clear();
    c.input.clear();
    let r = Network::new(&c).run();
    assert!(
        r.excitatory_hz
            .iter()
            .chain(&r.inhibitory_hz)
            .all(|hz| *hz == 0.0)
    );
}

#[test]
fn bad_network_configs_are_rejected() {
    for (from, to) in [
        ("width  = 50", "width = 0"),
        ("delay_base     = 1.0", "delay_base = 0.0"),
        ("inhibitory_fraction = 0.2", "inhibitory_fraction = 1.2"),
        ("[27.0, 30.0]", "[27.0, 31.0]"),
        ("[38, 20]", "[50, 20]"),
        ("weight = 0.6", "weight = 0.6\nplastic = true"),
        ("inputs  = 60", "input = 60"),
        ("weight  = 0.5", "weight = 0.0"),
        ("height = 40", "height = 40\ndepth = 0"),
        ("[38, 20]", "[38, 20, 1]"),
    ] {
        assert!(CONFIG.contains(from), "{from}");
        assert!(
            NetworkConfig::parse(&CONFIG.replacen(from, to, 1)).is_err(),
            "{to}"
        );
    }
}

/// The layered example, smaller and shorter.
fn small_block() -> NetworkConfig {
    let text = include_str!("../configs/block_3d.toml")
        .replace("rows    = [0, 16]", "rows    = [0, 10]")
        .replace("height = 16", "height = 10");
    let mut c = NetworkConfig::parse(&text.replace("[15, 8, ", "[15, 5, ")).unwrap();
    c.simulation.duration = 9.0;
    c.recording.windows.clear();
    c
}

#[test]
fn block_connections_are_measured_in_three_dimensions() {
    let c = small_block();
    let network = Network::new(&c);
    assert_eq!(network.inhibitory.len(), 30 * 10 * 6);
    let t = &c.topology;
    assert_eq!(t.index([3, 4, 5]), 5 * 300 + 4 * 30 + 3);
    assert_eq!(t.place(t.index([3, 4, 5])), [3, 4, 5]);

    let mut upward = 0;
    for (l, _) in network.synapses() {
        let (a, b) = (t.place(l.source as usize), t.place(l.target as usize));
        let squares = (0..3).map(|k| (a[k].abs_diff(b[k]) as f64).powi(2));
        assert!(squares.sum::<f64>().sqrt() <= 8.0);
        let (from, to) = (a[2] / 2, b[2] / 2);
        match l.site {
            // Between pairs of layers: up onto basal, down onto apical.
            Site::Apical => assert_eq!(from, to + 1),
            Site::Basal => assert!(to == from || to == from + 1),
            Site::Soma => assert_eq!(from, to),
        }
        upward += (to > from) as usize;
    }
    assert!(upward > 0);
}

#[test]
fn direction_learning_spreads_upwards_only_through_connections() {
    let middle_bias = |connected: bool| {
        let mut c = small_block();
        if !connected {
            c.connection
                .retain(|k| k.same_region || k.site == Site::Apical);
        }
        let layers = Network::new(&c).run().learned_by_layer;
        let mean = |sign: i32| {
            let near = layers[2].iter().chain(&layers[3]);
            let x: Vec<f64> = near
                .filter(|(o, _)| (1..=4).contains(&(o * sign)))
                .map(|(_, w)| *w)
                .collect();
            x.iter().sum::<f64>() / x.len() as f64
        };
        mean(1) - mean(-1)
    };
    let (connected, cut) = (middle_bias(true), middle_bias(false));
    println!("connected {connected:.2}, cut {cut:.2}");
    assert!(
        connected > 1.0 && cut.abs() < 0.5,
        "connected {connected:.2}, cut {cut:.2}"
    );
}
