//! Spike-timing experiment: measure the synaptic current, repeatedly pair
//! synaptic input with an evoked spike, then measure the current again.

use serde::Deserialize;

use crate::{
    config::Config,
    neuron::{Input, Neuron},
    synapse::Synapse,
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

/// Peak synaptic current reaching the soma while it is clamped at rest.
pub fn epsc_amplitude(c: &Config, weight: f64) -> f64 {
    let dt = c.protocol.dt;
    let mut neuron = Neuron::at_rest(&c.neuron);
    let mut synapse = Synapse::new(&c.synapse, &c.plasticity, dt);
    synapse.weight = weight;
    synapse.on_input(&c.synapse, &c.plasticity);
    let mut peak: f64 = 0.0;
    for _ in 0..(20.0 * c.synapse.tau_decay / dt) as usize {
        let basal = synapse.current(&c.synapse, neuron.v_basal);
        neuron.step_dendrites(
            &c.neuron,
            Input {
                basal,
                ..Default::default()
            },
            dt,
        );
        synapse.decay();
        peak = peak.max(c.neuron.basal.g_soma * (neuron.v_basal - neuron.v_soma));
    }
    peak
}

struct Pairing {
    neuron: Neuron,
    synapse: Synapse,
}

impl Pairing {
    fn new(c: &Config) -> Self {
        Pairing {
            neuron: Neuron::at_rest(&c.neuron),
            synapse: Synapse::new(&c.synapse, &c.plasticity, c.protocol.dt),
        }
    }

    /// One period. `input_at` and `pulse_at` are times within it, or None to
    /// omit that stimulus. Returns spike times; `observe` sees (time, soma V).
    fn run(
        &mut self,
        c: &Config,
        input_at: Option<f64>,
        pulse_at: Option<f64>,
        mut observe: impl FnMut(f64, f64),
    ) -> Vec<f64> {
        let p = &c.protocol;
        let to_step = |t: f64| (t / p.dt).round() as usize;
        let input_step = input_at.map(to_step);
        let pulse_steps = pulse_at.map(|t| to_step(t)..to_step(t + p.pulse_width));
        let mut spikes = Vec::new();
        for i in 0..to_step(p.period) {
            if input_step == Some(i) {
                self.synapse.on_input(&c.synapse, &c.plasticity);
            }
            let pulsing = pulse_steps.as_ref().is_some_and(|r| r.contains(&i));
            let input = Input {
                soma: if pulsing { p.pulse_current } else { 0.0 },
                basal: self.synapse.current(&c.synapse, self.neuron.v_basal),
                apical: 0.0,
            };
            let fired = self.neuron.step(&c.neuron, input, p.dt);
            self.synapse.decay();
            let now = (i + 1) as f64 * p.dt;
            if fired {
                self.synapse.on_spike(&c.synapse, &c.plasticity);
                spikes.push(now);
            }
            observe(now, self.neuron.v_soma);
        }
        spikes
    }
}

/// Run the whole experiment at one offset.
pub fn run_offset(c: &Config, offset: f64) -> Point {
    let pulse_at = c.protocol.period / 2.0;
    let input_at = pulse_at + offset;
    let mut pairing = Pairing::new(c);
    let (mut spikes, mut total_dt) = (0, 0.0);
    for _ in 0..c.protocol.pairings {
        for t in pairing.run(c, Some(input_at), Some(pulse_at), |_, _| {}) {
            spikes += 1;
            total_dt += input_at - t;
        }
    }
    Point {
        dt_ms: total_dt / spikes as f64,
        change_pct: change_pct(c, pairing.synapse.weight),
        spikes,
    }
}

/// Control: the same number of periods with only one of the two stimuli.
/// Returns (change in EPSC amplitude in percent, spike count).
pub fn run_unpaired(c: &Config, input_only: bool) -> (f64, usize) {
    let at = Some(c.protocol.period / 2.0);
    let (input_at, pulse_at) = if input_only { (at, None) } else { (None, at) };
    let mut pairing = Pairing::new(c);
    let spikes = (0..c.protocol.pairings)
        .map(|_| pairing.run(c, input_at, pulse_at, |_, _| {}).len())
        .sum();
    (change_pct(c, pairing.synapse.weight), spikes)
}

fn change_pct(c: &Config, weight: f64) -> f64 {
    100.0 * (epsc_amplitude(c, weight) / epsc_amplitude(c, c.synapse.weight) - 1.0)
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
    Pairing::new(c).run(c, Some(pulse_at + offset), Some(pulse_at), |t, v| {
        trace.push((t - pulse_at, v))
    });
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
