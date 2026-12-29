use serde::Deserialize;

use crate::{
    apical::ApicalPlasticityParams,
    coactivity::CoactivityProtocol,
    neuron::NeuronParams,
    stdp::Protocol,
    synapse::{BasalPlasticityParams, SynapseParams},
};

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
        let (n, s, l, p) = (
            &self.neuron,
            &self.synapse,
            &self.basal_plasticity,
            &self.protocol,
        );
        let k = &self.coactivity;
        let positive = [
            ("neuron.soma.capacitance", n.soma.capacitance),
            ("neuron.basal.capacitance", n.basal.capacitance),
            ("neuron.apical.capacitance", n.apical.capacitance),
            ("neuron.slope_factor", n.slope_factor),
            ("neuron.tau_adapt", n.tau_adapt),
            ("synapse.weight", s.weight),
            ("synapse.tau_decay", s.tau_decay),
            ("basal_plasticity.ltp.tau_rise", l.ltp.tau_rise),
            ("basal_plasticity.ltd.tau_rise", l.ltd.tau_rise),
            ("apical_plasticity.reach", self.apical_plasticity.reach),
            ("apical_plasticity.tau", self.apical_plasticity.tau),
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
        for (name, t) in [("ltp", &l.ltp), ("ltd", &l.ltd)] {
            if t.tau_decay <= t.tau_rise {
                return Err(format!(
                    "basal_plasticity.{name}: tau_decay must exceed tau_rise"
                ));
            }
        }
        if !(l.input_cost.is_finite() && l.input_cost >= 0.0) {
            return Err("basal_plasticity.input_cost must not be negative".into());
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
        if k.cluster.len() < 2 {
            return Err("coactivity.cluster needs at least two synapses".into());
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
