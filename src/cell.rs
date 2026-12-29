//! A neuron together with the synapses on its two dendrites.

use crate::{
    config::Config,
    neuron::{Input, Neuron},
    plasticity::{ApicalRule, BasalRule, Synapse, Trace},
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
    /// Sorted by position.
    pub apical: Vec<Synapse>,
    basal_rule: BasalRule,
    apical_rule: ApicalRule,
    spike_trace: Trace,
    basal_conductance: f64,
    apical_conductance: f64,
    now: f64,
}

impl Cell {
    /// `apical_positions` must be in ascending order.
    pub fn new(c: &Config, basal_synapses: usize, apical_positions: &[f64]) -> Self {
        assert!(apical_positions.is_sorted());
        let synapse = |position| Synapse::new(c.synapse.weight, c.synapse.weight_max, position);
        Cell {
            neuron: Neuron::at_rest(&c.neuron),
            basal: vec![synapse(0.0); basal_synapses],
            apical: apical_positions.iter().copied().map(synapse).collect(),
            basal_rule: BasalRule::new(&c.basal_plasticity),
            apical_rule: ApicalRule::new(&c.apical_plasticity),
            spike_trace: Trace::default(),
            basal_conductance: 0.0,
            apical_conductance: 0.0,
            now: 0.0,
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

        let keep = (-p.dt / c.synapse.tau_decay).exp();
        let start = self.now;
        let mut spikes = Vec::new();
        for step in 0..to_step(p.period) {
            let at = start + step as f64 * p.dt;
            for &(_, i) in basal.iter().filter(|(due, _)| *due == step) {
                self.basal_conductance += self.basal[i].weight;
                self.basal_rule
                    .on_input(&mut self.basal[i], &self.spike_trace, at);
            }
            for &(_, i) in apical.iter().filter(|(due, _)| *due == step) {
                self.apical_conductance += self.apical[i].weight;
                self.apical_rule.on_input(&mut self.apical, i, at);
            }
            let pulsing = pulse.as_ref().is_some_and(|r| r.contains(&step));
            let e = c.synapse.e_reversal;
            let input = Input {
                soma: if pulsing { p.pulse_current } else { 0.0 },
                basal: self.basal_conductance * (e - self.neuron.v_basal),
                apical: self.apical_conductance * (e - self.neuron.v_apical),
            };
            let fired = self.neuron.step(&c.neuron, input, p.dt);
            self.basal_conductance *= keep;
            self.apical_conductance *= keep;
            let elapsed = (step + 1) as f64 * p.dt;
            if fired {
                self.basal_rule
                    .on_spike(&mut self.basal, &mut self.spike_trace, start + elapsed);
                spikes.push(elapsed);
            }
            observe(elapsed, self.neuron.v_soma);
        }
        self.now = start + p.period;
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
