//! Spike-timing experiment: measure the synaptic current, repeatedly pair
//! synaptic input with an evoked spike, then measure the current again.

use serde::Deserialize;

use crate::{
    cell::{Cell, Dendrite, Stimulus, epsc_change_pct},
    config::Config,
};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Protocol {
    pub dt: f64,
    pub pairings: usize,
    pub period: f64,
    /// Requested input time relative to the start of the current pulse.
    pub offset_min: f64,
    pub offset_max: f64,
    pub offset_step: f64,
    pub pulse_current: f64,
    pub pulse_width: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Point {
    /// Measured mean (input time - spike time), in ms.
    pub dt_ms: f64,
    /// Change in measured EPSC amplitude, in percent.
    pub change_pct: f64,
    pub spikes: usize,
}

fn stimulus(input_at: Option<f64>, pulse_at: Option<f64>) -> Stimulus {
    Stimulus {
        basal: input_at.map(|t| (t, 0)).into_iter().collect(),
        apical: Vec::new(),
        pulse_at,
    }
}

/// Run the whole experiment at one offset.
pub fn run_offset(c: &Config, offset: f64) -> Point {
    let pulse_at = c.protocol.period / 2.0;
    let input_at = pulse_at + offset;
    let stimulus = stimulus(Some(input_at), Some(pulse_at));
    let mut cell = Cell::new(c, 1, &[]);
    let (mut spikes, mut total_dt) = (0, 0.0);
    for _ in 0..c.protocol.pairings {
        for t in cell.run_period(c, &stimulus, |_, _| {}) {
            spikes += 1;
            total_dt += input_at - t;
        }
    }
    Point {
        dt_ms: total_dt / spikes as f64,
        change_pct: epsc_change_pct(c, Dendrite::Basal, cell.basal[0].weight),
        spikes,
    }
}

/// Control: the same number of periods with only one of the two stimuli.
/// Returns (change in EPSC amplitude in percent, spike count).
pub fn run_unpaired(c: &Config, input_only: bool) -> (f64, usize) {
    let at = Some(c.protocol.period / 2.0);
    let stimulus = if input_only {
        stimulus(at, None)
    } else {
        stimulus(None, at)
    };
    let mut cell = Cell::new(c, 1, &[]);
    let spikes = (0..c.protocol.pairings)
        .map(|_| cell.run_period(c, &stimulus, |_, _| {}).len())
        .sum();
    (
        epsc_change_pct(c, Dendrite::Basal, cell.basal[0].weight),
        spikes,
    )
}

/// Sweep every offset. Fails if any pairing did not evoke exactly one spike,
/// because its timing would then be meaningless.
pub fn run_curve(c: &Config) -> Result<Vec<Point>, String> {
    let p = &c.protocol;
    let n = ((p.offset_max - p.offset_min) / p.offset_step + 1e-9) as usize;
    (0..=n)
        .map(|i| {
            let offset = p.offset_min + i as f64 * p.offset_step;
            let point = run_offset(c, offset);
            if point.spikes == p.pairings {
                Ok(point)
            } else {
                Err(format!(
                    "offset {offset} ms: {} spikes in {} pairings, expected one each",
                    point.spikes, p.pairings
                ))
            }
        })
        .collect()
}

/// Soma potential during one pairing, as (time relative to the pulse, mV).
pub fn voltage_trace(c: &Config, offset: f64) -> Vec<(f64, f64)> {
    let pulse_at = c.protocol.period / 2.0;
    let mut trace = Vec::new();
    Cell::new(c, 1, &[]).run_period(
        c,
        &stimulus(Some(pulse_at + offset), Some(pulse_at)),
        |t, v| trace.push((t - pulse_at, v)),
    );
    trace
}

/// The curve we are trying to reproduce, as (dt_ms, change_pct).
pub fn reference_curve() -> Vec<(f64, f64)> {
    include_str!("../data/stdp_reference.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("dt_ms"))
        .map(|l| {
            let (x, y) = l.split_once(',').expect("two columns");
            (x.parse().expect("number"), y.parse().expect("number"))
        })
        .collect()
}
