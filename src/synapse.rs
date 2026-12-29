//! Basal conductance synapse with pair-based spike-timing-dependent plasticity.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SynapseParams {
    /// Initial peak conductance.
    pub weight: f64,
    pub weight_max: f64,
    pub e_reversal: f64,
    pub tau_decay: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraceParams {
    pub amplitude: f64,
    pub tau_rise: f64,
    pub tau_decay: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BasalPlasticityParams {
    /// Left by presynaptic input, read when the neuron spikes.
    pub ltp: TraceParams,
    /// Left by a postsynaptic spike, read when input arrives.
    pub ltd: TraceParams,
    /// Fraction of the initial weight lost with every input. A spike close
    /// after the input outweighs it; without one the synapse weakens.
    pub input_cost: f64,
}

/// Difference of two decaying exponentials, scaled so one event peaks at 1.
#[derive(Debug, Clone)]
struct Trace {
    slow: f64,
    fast: f64,
    keep_slow: f64,
    keep_fast: f64,
    scale: f64,
}

impl Trace {
    fn new(p: &TraceParams, dt: f64) -> Self {
        let (r, d) = (p.tau_rise, p.tau_decay);
        let t_peak = (d / r).ln() * d * r / (d - r);
        Trace {
            slow: 0.0,
            fast: 0.0,
            keep_slow: (-dt / d).exp(),
            keep_fast: (-dt / r).exp(),
            scale: 1.0 / ((-t_peak / d).exp() - (-t_peak / r).exp()),
        }
    }

    fn decay(&mut self) {
        self.slow *= self.keep_slow;
        self.fast *= self.keep_fast;
    }

    fn bump(&mut self) {
        self.slow += 1.0;
        self.fast += 1.0;
    }

    fn value(&self) -> f64 {
        self.scale * (self.slow - self.fast)
    }
}

#[derive(Debug, Clone)]
pub struct Synapse {
    pub weight: f64,
    conductance: f64,
    keep_conductance: f64,
    pre: Trace,
    post: Trace,
}

impl Synapse {
    pub fn new(p: &SynapseParams, plasticity: &BasalPlasticityParams, dt: f64) -> Self {
        Synapse {
            weight: p.weight,
            conductance: 0.0,
            keep_conductance: (-dt / p.tau_decay).exp(),
            pre: Trace::new(&plasticity.ltp, dt),
            post: Trace::new(&plasticity.ltd, dt),
        }
    }

    pub fn decay(&mut self) {
        self.conductance *= self.keep_conductance;
        self.pre.decay();
        self.post.decay();
    }

    /// Presynaptic input arrives: open the conductance, then pay the input
    /// cost and depress further if the neuron fired recently.
    pub fn on_input(&mut self, p: &SynapseParams, l: &BasalPlasticityParams) {
        self.conductance += self.weight;
        self.change(p, -l.input_cost - l.ltd.amplitude * self.post.value());
        self.pre.bump();
    }

    /// The neuron fired: potentiate if input arrived recently.
    pub fn on_spike(&mut self, p: &SynapseParams, l: &BasalPlasticityParams) {
        self.change(p, l.ltp.amplitude * self.pre.value());
        self.post.bump();
    }

    fn change(&mut self, p: &SynapseParams, fraction: f64) {
        self.weight = (self.weight + p.weight * fraction).clamp(0.0, p.weight_max);
    }

    /// Current into a compartment at potential `v`.
    pub fn current(&self, p: &SynapseParams, v: f64) -> f64 {
        self.conductance * (p.e_reversal - v)
    }
}
