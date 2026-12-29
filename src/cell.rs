//! A neuron together with the synapses on its two dendrites.

use crate::{
    apical::ApicalDendrite,
    config::Config,
    neuron::{Input, Neuron},
    synapse::Synapse,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dendrite {
    Basal,
    Apical,
}

/// What happens during one period. Inputs are (time, synapse index).
#[derive(Debug, Clone, Default)]
pub struct Stimulus {
    pub basal: Vec<(f64, usize)>,
    pub apical: Vec<(f64, usize)>,
    /// Start of the somatic current pulse, if there is one.
    pub pulse_at: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Cell {
    pub neuron: Neuron,
    pub basal: Vec<Synapse>,
    pub apical: ApicalDendrite,
}

impl Cell {
    pub fn new(c: &Config, basal_synapses: usize, apical_positions: &[f64]) -> Self {
        let dt = c.protocol.dt;
        Cell {
            neuron: Neuron::at_rest(&c.neuron),
            basal: vec![Synapse::new(&c.synapse, &c.basal_plasticity, dt); basal_synapses],
            apical: ApicalDendrite::new(&c.synapse, &c.apical_plasticity, apical_positions, dt),
        }
    }

    /// Simulate one period and return the spike times. `observe` sees
    /// (time, soma potential) after every step.
    pub fn run_period(
        &mut self,
        c: &Config,
        stimulus: &Stimulus,
        mut observe: impl FnMut(f64, f64),
    ) -> Vec<f64> {
        let p = &c.protocol;
        let to_step = |t: f64| (t / p.dt).round() as usize;
        let schedule = |inputs: &[(f64, usize)]| -> Vec<(usize, usize)> {
            inputs.iter().map(|&(t, i)| (to_step(t), i)).collect()
        };
        let (basal, apical) = (schedule(&stimulus.basal), schedule(&stimulus.apical));
        let pulse = stimulus
            .pulse_at
            .map(|t| to_step(t)..to_step(t + p.pulse_width));

        let mut spikes = Vec::new();
        for step in 0..to_step(p.period) {
            for &(_, i) in basal.iter().filter(|(at, _)| *at == step) {
                self.basal[i].on_input(&c.synapse, &c.basal_plasticity);
            }
            for &(_, i) in apical.iter().filter(|(at, _)| *at == step) {
                self.apical.on_input(i, &c.synapse, &c.apical_plasticity);
            }
            let pulsing = pulse.as_ref().is_some_and(|r| r.contains(&step));
            let (v_basal, v_apical) = (self.neuron.v_basal, self.neuron.v_apical);
            let input = Input {
                soma: if pulsing { p.pulse_current } else { 0.0 },
                basal: self
                    .basal
                    .iter()
                    .map(|s| s.current(&c.synapse, v_basal))
                    .sum(),
                apical: self.apical.current(&c.synapse, v_apical),
            };
            let fired = self.neuron.step(&c.neuron, input, p.dt);
            self.basal.iter_mut().for_each(Synapse::decay);
            self.apical.decay();
            let now = (step + 1) as f64 * p.dt;
            if fired {
                for s in &mut self.basal {
                    s.on_spike(&c.synapse, &c.basal_plasticity);
                }
                spikes.push(now);
            }
            observe(now, self.neuron.v_soma);
        }
        spikes
    }
}

/// Peak current reaching the soma, clamped at rest, when one synapse of the
/// given weight receives one input.
pub fn epsc_amplitude(c: &Config, dendrite: Dendrite, weight: f64) -> f64 {
    let dt = c.protocol.dt;
    let mut neuron = Neuron::at_rest(&c.neuron);
    let mut conductance = weight;
    let mut peak: f64 = 0.0;
    for _ in 0..(20.0 * c.synapse.tau_decay / dt) as usize {
        let current = |v: f64| conductance * (c.synapse.e_reversal - v);
        let input = match dendrite {
            Dendrite::Basal => Input {
                basal: current(neuron.v_basal),
                ..Default::default()
            },
            Dendrite::Apical => Input {
                apical: current(neuron.v_apical),
                ..Default::default()
            },
        };
        neuron.step_dendrites(&c.neuron, input, dt);
        conductance *= (-dt / c.synapse.tau_decay).exp();
        let (params, v) = match dendrite {
            Dendrite::Basal => (&c.neuron.basal, neuron.v_basal),
            Dendrite::Apical => (&c.neuron.apical, neuron.v_apical),
        };
        peak = peak.max(params.g_soma * (v - neuron.v_soma));
    }
    peak
}

/// Change in EPSC amplitude relative to a synapse at its initial weight.
pub fn epsc_change_pct(c: &Config, dendrite: Dendrite, weight: f64) -> f64 {
    let before = epsc_amplitude(c, dendrite, c.synapse.weight);
    100.0 * (epsc_amplitude(c, dendrite, weight) / before - 1.0)
}
