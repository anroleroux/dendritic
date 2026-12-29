use serde::Deserialize;

use crate::{
    neuron::NeuronParams, stdp::Protocol, synapse::PlasticityParams, synapse::SynapseParams,
};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub neuron: NeuronParams,
    pub synapse: SynapseParams,
    pub plasticity: PlasticityParams,
    pub protocol: Protocol,
}

impl Config {
    pub fn parse(text: &str) -> Result<Self, String> {
        let config: Config = toml::from_str(text).map_err(|e| e.to_string())?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        let (n, s, l, p) = (
            &self.neuron,
            &self.synapse,
            &self.plasticity,
            &self.protocol,
        );
        let positive = [
            ("neuron.soma.capacitance", n.soma.capacitance),
            ("neuron.basal.capacitance", n.basal.capacitance),
            ("neuron.apical.capacitance", n.apical.capacitance),
            ("neuron.slope_factor", n.slope_factor),
            ("neuron.tau_adapt", n.tau_adapt),
            ("synapse.weight", s.weight),
            ("synapse.tau_decay", s.tau_decay),
            ("plasticity.ltp.tau_rise", l.ltp.tau_rise),
            ("plasticity.ltd.tau_rise", l.ltd.tau_rise),
            ("protocol.dt", p.dt),
            ("protocol.offset_step", p.offset_step),
        ];
        for (name, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(format!("{name} must be positive, got {value}"));
            }
        }
        for (name, t) in [("ltp", &l.ltp), ("ltd", &l.ltd)] {
            if t.tau_decay <= t.tau_rise {
                return Err(format!("plasticity.{name}: tau_decay must exceed tau_rise"));
            }
        }
        if s.weight > s.weight_max {
            return Err("synapse.weight exceeds synapse.weight_max".into());
        }
        if n.refractory < n.spike_width {
            return Err("neuron.refractory must be at least neuron.spike_width".into());
        }
        if p.pairings == 0 {
            return Err("protocol.pairings must be at least 1".into());
        }
        if p.offset_min > p.offset_max {
            return Err("protocol.offset_min exceeds protocol.offset_max".into());
        }
        // The spike is evoked mid-period; leave room for latency on either side.
        if p.offset_min.abs().max(p.offset_max.abs()) + 20.0 > p.period / 2.0 {
            return Err("protocol.period is too short for the requested offsets".into());
        }
        Ok(())
    }
}
