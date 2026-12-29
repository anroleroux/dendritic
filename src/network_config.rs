//! Everything that defines a network simulation.

use serde::Deserialize;

use crate::{
    neuron::NeuronParams,
    plasticity::{ApicalPlasticityParams, BasalPlasticityParams},
};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetworkConfig {
    pub simulation: Simulation,
    pub topology: Topology,
    pub neuron: Populations,
    pub synapse: SynapseParams,
    pub basal_plasticity: BasalPlasticityParams,
    pub apical_plasticity: ApicalPlasticityParams,
    pub homeostasis: Homeostasis,
    #[serde(default)]
    pub connection: Vec<Connection>,
    #[serde(default)]
    pub input: Vec<InputSource>,
    pub recording: Recording,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Simulation {
    pub dt: f64,
    /// In seconds.
    pub duration: f64,
    pub seed: u64,
}

/// A rectangular sheet with one neuron per site.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Topology {
    pub width: usize,
    pub height: usize,
    pub inhibitory_fraction: f64,
    /// Length over which apical synapses are scattered, in um.
    pub apical_length: f64,
    /// Transmission delay: delay_base + distance * delay_per_site.
    pub delay_base: f64,
    pub delay_per_site: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Populations {
    pub excitatory: NeuronParams,
    pub inhibitory: NeuronParams,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SynapseParams {
    pub e_excitatory: f64,
    pub e_inhibitory: f64,
    pub tau_excitatory: f64,
    pub tau_inhibitory: f64,
    /// Largest weight a synapse can reach, relative to its initial weight.
    pub max_growth: f64,
}

/// Keeps excitatory neurons near a target rate. Every `interval`, each neuron's
/// plastic weights are multiplied by 1 + gain * (1 - rate / target_rate). The
/// total apical weight only follows that factor, so when one apical synapse
/// strengthens the neuron's others weaken.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Homeostasis {
    pub enabled: bool,
    /// In Hz.
    pub target_rate: f64,
    pub gain: f64,
    /// In seconds.
    pub interval: f64,
    /// Averaging time of the rate estimate, in seconds.
    pub tau_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Population {
    Excitatory,
    Inhibitory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Site {
    Soma,
    Basal,
    Apical,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Connection {
    pub from: Population,
    pub to: Population,
    pub site: Site,
    /// In sites.
    pub max_distance: f64,
    /// Inputs per target neuron, drawn at random from those in range.
    pub inputs: usize,
    pub weight: f64,
    /// Learn by the rule of the target dendrite.
    #[serde(default)]
    pub plastic: bool,
}

/// Random external input: every target neuron gets its own Poisson train.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputSource {
    pub to: Population,
    pub site: Site,
    /// In Hz, per neuron.
    pub rate: f64,
    pub weight: f64,
    /// Without a bar the input is on everywhere, all the time.
    pub bar: Option<Bar>,
}

/// A vertical bar that sweeps across the sheet; input is on only under it.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bar {
    pub direction: Direction,
    /// In sites.
    pub width: f64,
    /// In sites per second.
    pub speed: f64,
    /// Time from the start of one sweep to the next, in ms.
    pub period: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    Left,
    Right,
}

impl Bar {
    /// Left edge of the bar, which starts and ends each sweep off the sheet.
    pub fn left_edge(&self, sheet_width: usize, now: f64) -> f64 {
        let travelled = (now % self.period) * self.speed / 1000.0;
        match self.direction {
            Direction::Right => travelled - self.width,
            Direction::Left => sheet_width as f64 - travelled,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recording {
    /// Stretches recorded in full, as [start, end] in seconds.
    pub windows: Vec<[f64; 2]>,
    /// Neurons whose potentials are recorded, as [column, row].
    pub probes: Vec<[usize; 2]>,
    /// Interval between potential samples, in ms.
    pub probe_interval: f64,
    /// Bin for the population rates over the whole run, in ms.
    pub rate_bin: f64,
}

impl NetworkConfig {
    pub fn parse(text: &str) -> Result<Self, String> {
        let config: NetworkConfig = toml::from_str(text).map_err(|e| e.to_string())?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        let (s, t, h, r) = (
            &self.simulation,
            &self.topology,
            &self.homeostasis,
            &self.recording,
        );
        self.neuron
            .excitatory
            .validate()
            .map_err(|e| format!("excitatory {e}"))?;
        self.neuron
            .inhibitory
            .validate()
            .map_err(|e| format!("inhibitory {e}"))?;
        self.basal_plasticity.validate()?;
        self.apical_plasticity.validate()?;
        for (name, value) in [
            ("simulation.dt", s.dt),
            ("simulation.duration", s.duration),
            ("topology.apical_length", t.apical_length),
            ("synapse.tau_excitatory", self.synapse.tau_excitatory),
            ("synapse.tau_inhibitory", self.synapse.tau_inhibitory),
            ("homeostasis.target_rate", h.target_rate),
            ("homeostasis.interval", h.interval),
            ("recording.probe_interval", r.probe_interval),
            ("recording.rate_bin", r.rate_bin),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(format!("{name} must be positive, got {value}"));
            }
        }
        if t.width == 0 || t.height == 0 {
            return Err("topology.width and height must be at least 1".into());
        }
        if !(0.0..=1.0).contains(&t.inhibitory_fraction) {
            return Err("topology.inhibitory_fraction must be between 0 and 1".into());
        }
        if !(t.delay_base >= s.dt && t.delay_per_site >= 0.0) {
            return Err("topology.delay_base must be at least simulation.dt".into());
        }
        if self.synapse.max_growth < 1.0 {
            return Err("synapse.max_growth must be at least 1".into());
        }
        if h.tau_rate < h.interval {
            return Err("homeostasis.tau_rate must be at least homeostasis.interval".into());
        }
        for (i, c) in self.connection.iter().enumerate() {
            if !(c.weight >= 0.0 && c.max_distance > 0.0 && c.max_distance.is_finite()) {
                return Err(format!("connection {}: bad weight or max_distance", i + 1));
            }
            let can_learn = c.from == Population::Excitatory
                && c.to == Population::Excitatory
                && c.site != Site::Soma;
            if c.plastic && !can_learn {
                return Err(format!(
                    "connection {}: only excitatory inputs to excitatory dendrites can be plastic",
                    i + 1
                ));
            }
        }
        for (i, input) in self.input.iter().enumerate() {
            if !(input.rate >= 0.0 && input.weight >= 0.0 && input.rate * s.dt < 1000.0) {
                return Err(format!("input {}: bad rate or weight", i + 1));
            }
            if let Some(bar) = &input.bar
                && !(bar.width > 0.0 && bar.speed > 0.0 && bar.period > 0.0)
            {
                return Err(format!("input {}: bad bar", i + 1));
            }
        }
        for [start, end] in &r.windows {
            if !(0.0 <= *start && start < end && *end <= s.duration) {
                return Err(format!(
                    "recording window [{start}, {end}] is outside the run"
                ));
            }
        }
        for [x, y] in &r.probes {
            if *x >= t.width || *y >= t.height {
                return Err(format!("recording probe [{x}, {y}] is off the sheet"));
            }
        }
        Ok(())
    }
}
