use dendritic::{
    config::Config,
    neuron::{Input, Neuron},
    stdp,
};

const CONFIG: &str = include_str!("../configs/single_neuron.toml");

fn config() -> Config {
    Config::parse(CONFIG).unwrap()
}

fn interpolate(points: &[stdp::Point], x: f64) -> f64 {
    let i = points.partition_point(|p| p.dt_ms < x);
    let (a, b) = (points[i - 1], points[i]);
    a.change_pct + (b.change_pct - a.change_pct) * (x - a.dt_ms) / (b.dt_ms - a.dt_ms)
}

#[test]
fn matches_the_target_curve() {
    let points = stdp::run_curve(&config()).unwrap();
    for (dt, target) in stdp::reference_curve() {
        let got = interpolate(&points, dt);
        assert!(
            (got - target).abs() < 4.0,
            "at {dt} ms: simulated {got:.1}%, target {target}%"
        );
    }
}

#[test]
fn timing_order_decides_the_sign_and_distant_spikes_do_not_matter() {
    let c = config();
    let (input_alone, _) = stdp::run_unpaired(&c, true);
    let points = stdp::run_curve(&c).unwrap();
    for p in &points {
        if p.dt_ms.abs() > 60.0 {
            assert!((p.change_pct - input_alone).abs() < 0.5, "{p:?}");
        } else if p.dt_ms.abs() < 30.0 && p.dt_ms.abs() > 0.5 {
            assert_eq!(p.change_pct > 0.0, p.dt_ms < 0.0, "{p:?}");
        }
    }
}

#[test]
fn input_alone_weakens_slightly_and_spikes_alone_do_nothing() {
    let c = config();
    let (change, spikes) = stdp::run_unpaired(&c, true);
    assert_eq!(spikes, 0, "synaptic input alone must stay below threshold");
    let expected = -100.0 * c.basal_plasticity.input_cost * c.protocol.pairings as f64;
    assert!(
        change < 0.0 && (change - expected).abs() < 0.1,
        "{change} vs {expected}"
    );
    let (change, spikes) = stdp::run_unpaired(&c, false);
    assert_eq!(spikes, c.protocol.pairings);
    assert!(change.abs() < 1e-9);
}

#[test]
fn result_does_not_depend_on_the_time_step() {
    let coarse = config();
    let mut fine = config();
    fine.protocol.dt = coarse.protocol.dt / 4.0;
    for offset in [-20.0, -5.0, 10.0, 20.0] {
        let (a, b) = (
            stdp::run_offset(&coarse, offset),
            stdp::run_offset(&fine, offset),
        );
        assert!((a.dt_ms - b.dt_ms).abs() < 0.2, "{a:?} vs {b:?}");
        assert!((a.change_pct - b.change_pct).abs() < 1.5, "{a:?} vs {b:?}");
    }
}

/// With the spike current negligible and adaptation off, a constant current
/// must settle at the potential given by the linear conductance network.
#[test]
fn membrane_equation_settles_at_the_analytic_steady_state() {
    let mut p = config().neuron;
    p.adapt_g = 0.0;
    p.v_threshold = 1000.0;
    p.v_detect = 1000.0;
    let mut neuron = Neuron::at_rest(&p);
    let current = 50.0;
    for _ in 0..20_000 {
        neuron.step(
            &p,
            Input {
                soma: current,
                ..Default::default()
            },
            0.1,
        );
    }
    let series = |g_leak: f64, g_soma: f64| g_leak * g_soma / (g_leak + g_soma);
    let g_total = p.soma.g_leak
        + series(p.basal.g_leak, p.basal.g_soma)
        + series(p.apical.g_leak, p.apical.g_soma);
    let expected = p.e_leak + current / g_total;
    assert!(
        (neuron.v_soma - expected).abs() < 1e-6,
        "{} vs {expected}",
        neuron.v_soma
    );
    let basal =
        p.e_leak + (expected - p.e_leak) * p.basal.g_soma / (p.basal.g_soma + p.basal.g_leak);
    assert!((neuron.v_basal - basal).abs() < 1e-6);
}

#[test]
fn bad_configs_are_rejected() {
    for (from, to) in [
        ("pairings      = 60", "pairings = 0"),
        ("dt            = 0.1", "dt = 0.0"),
        ("weight     = 1.0", "wieght = 1.0"),
        ("period        = 1000.0", "period = 100.0"),
        ("input_cost = 0.00025", "input_cost = -0.1"),
        ("reach     = 20.0", "reach = 0.0"),
        ("[50.0, 55.0, 60.0]", "[50.0]"),
    ] {
        assert!(CONFIG.contains(from));
        assert!(
            Config::parse(&CONFIG.replacen(from, to, 1)).is_err(),
            "{to}"
        );
    }
}
