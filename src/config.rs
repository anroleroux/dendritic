use serde::Deserialize;

use crate::{
    coactivity::CoactivityProtocol,
    neuron::NeuronParams,
    plasticity::{ApicalPlasticityParams, BasalPlasticityParams},
    stdp::Protocol,
};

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
pub struct Config {
    pub neuron: NeuronParams,
    pub synapse: SynapseParams,
    pub basal_plasticity: BasalPlasticityParams,
    pub apical_plasticity: ApicalPlasticityParams,
    pub protocol: Protocol,
    pub coactivity: CoactivityProtocol,
}

impl Config {
    pub fn parse(text: &str) -> Result<Self, String> {
        let config: Config = toml::from_str(text).map_err(|e| e.to_string())?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        self.neuron.validate()?;
        self.basal_plasticity.validate()?;
        self.apical_plasticity.validate()?;
        let (s, p) = (&self.synapse, &self.protocol);
        let k = &self.coactivity;
        let positive = [
            ("synapse.weight", s.weight),
            ("synapse.tau_decay", s.tau_decay),
            ("coactivity.separation_step", k.separation_step),
            ("coactivity.lag_step", k.lag_step),
            ("protocol.dt", p.dt),
            ("protocol.offset_step", p.offset_step),
        ];
        for (name, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(format!("{name} must be positive, got {value}"));
            }
        }
        if s.weight > s.weight_max {
            return Err("synapse.weight exceeds synapse.weight_max".into());
        }
        if p.pairings == 0 {
            return Err("protocol.pairings must be at least 1".into());
        }
        if p.offset_min > p.offset_max {
            return Err("protocol.offset_min exceeds protocol.offset_max".into());
        }
        if k.cluster.len() < 2 {
            return Err("coactivity.cluster needs at least two synapses".into());
        }
        if !k.cluster.is_sorted() || k.cluster.last() > Some(&k.isolated) {
            return Err("coactivity: list cluster positions in order, before isolated".into());
        }
        if k.input_lead.abs().max(k.lag_max) + 20.0 > p.period / 2.0 {
            return Err("protocol.period is too short for the coactivity timings".into());
        }
        // The spike is evoked mid-period; leave room for latency on either side.
        if p.offset_min.abs().max(p.offset_max.abs()) + 20.0 > p.period / 2.0 {
            return Err("protocol.period is too short for the requested offsets".into());
        }
        Ok(())
    }
}
