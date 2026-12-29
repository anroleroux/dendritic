//! Shows the two dendrites of one neuron learning by different rules.

use serde::Deserialize;

use crate::{
    cell::{Cell, Dendrite, Stimulus, epsc_change_pct},
    config::Config,
};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoactivityProtocol {
    /// Positions along the apical dendrite, in um.
    pub cluster: Vec<f64>,
    pub isolated: f64,
    pub input_lead: f64,
    pub separation_max: f64,
    pub separation_step: f64,
    pub lag_max: f64,
    pub lag_step: f64,
    pub lag_separation: f64,
}

/// Changes in EPSC amplitude, in percent.
#[derive(Debug, Clone, Copy)]
pub struct Outcome {
    pub basal: f64,
    /// Mean over the cluster.
    pub apical_cluster: f64,
    pub apical_isolated: f64,
    pub spikes: usize,
}

/// Drive a basal synapse, an apical cluster and an isolated apical synapse
/// together, just before a current pulse. With `block_spikes` the pulse still
/// arrives but the neuron cannot fire.
pub fn run_compartments(c: &Config, block_spikes: bool) -> Outcome {
    let mut c = c.clone();
    if block_spikes {
        c.neuron = c.neuron.without_spikes();
    }
    let cluster = c.coactivity.cluster.len();
    let mut positions = c.coactivity.cluster.clone();
    positions.push(c.coactivity.isolated);

    let pulse_at = c.protocol.period / 2.0;
    let input_at = pulse_at - c.coactivity.input_lead;
    let stimulus = Stimulus {
        basal: vec![(input_at, 0)],
        apical: (0..positions.len()).map(|i| (input_at, i)).collect(),
        pulse_at: Some(pulse_at),
    };
    let mut cell = Cell::new(&c, 1, &positions);
    let spikes = (0..c.protocol.pairings)
        .map(|_| cell.run_period(&c, &stimulus, |_, _| {}).len())
        .sum();
    let apical = |i: usize| epsc_change_pct(&c, Dendrite::Apical, cell.apical[i].weight);
    Outcome {
        basal: epsc_change_pct(&c, Dendrite::Basal, cell.basal[0].weight),
        apical_cluster: (0..cluster).map(apical).sum::<f64>() / cluster as f64,
        apical_isolated: apical(cluster),
        spikes,
    }
}

/// Change at one of two apical synapses `separation` um apart when the other
/// receives its input `lag` ms later (earlier if negative). No current pulse.
pub fn run_pair(c: &Config, separation: f64, lag: f64) -> f64 {
    let at = c.protocol.period / 2.0;
    let stimulus = Stimulus {
        apical: vec![(at, 0), (at + lag, 1)],
        ..Default::default()
    };
    let mut cell = Cell::new(c, 0, &[0.0, separation]);
    for _ in 0..c.protocol.pairings {
        cell.run_period(c, &stimulus, |_, _| {});
    }
    epsc_change_pct(c, Dendrite::Apical, cell.apical[0].weight)
}

/// (separation in um, change in percent) for synchronous pairs.
pub fn separation_curve(c: &Config) -> Vec<(f64, f64)> {
    let p = &c.coactivity;
    let n = (p.separation_max / p.separation_step + 1e-9) as usize;
    (0..=n)
        .map(|i| i as f64 * p.separation_step)
        .map(|s| (s, run_pair(c, s, 0.0)))
        .collect()
}

/// (lag in ms, change in percent) for pairs at a fixed separation.
pub fn lag_curve(c: &Config) -> Vec<(f64, f64)> {
    let p = &c.coactivity;
    let n = (p.lag_max / p.lag_step + 1e-9) as i64;
    (-n..=n)
        .map(|i| i as f64 * p.lag_step)
        .map(|lag| (lag, run_pair(c, p.lag_separation, lag)))
        .collect()
}
