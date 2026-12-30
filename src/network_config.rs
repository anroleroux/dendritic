//! Everything that defines a network simulation.

use serde::{Deserialize, Serialize};

use crate::{
    neuron::NeuronParams,
    plasticity::{ApicalPlasticityParams, BasalPlasticityParams, RewardPlasticityParams},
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
    pub reward_plasticity: Option<RewardPlasticityParams>,
    pub homeostasis: Homeostasis,
    #[serde(default)]
    pub region: Vec<Region>,
    #[serde(default)]
    pub connection: Vec<Connection>,
    #[serde(default)]
    pub input: Vec<InputSource>,
    pub task: Option<TaskConfig>,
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

/// A rectangular sheet, or a block of several layers, with one neuron per site.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Topology {
    pub width: usize,
    pub height: usize,
    /// Number of layers, one site apart. 1 makes a flat sheet.
    #[serde(default = "one")]
    pub depth: usize,
    pub inhibitory_fraction: f64,
    /// Length over which apical synapses are scattered, in um.
    pub apical_length: f64,
    /// Transmission delay: delay_base + distance * delay_per_site.
    pub delay_base: f64,
    pub delay_per_site: f64,
}

fn one() -> usize {
    1
}

impl Topology {
    pub fn neurons(&self) -> usize {
        self.width * self.height * self.depth
    }

    pub fn index(&self, [column, row, layer]: [usize; 3]) -> usize {
        (layer * self.height + row) * self.width + column
    }

    /// Column, row and layer of a neuron.
    pub fn place(&self, neuron: usize) -> [usize; 3] {
        let sheet = self.width * self.height;
        let within = neuron % sheet;
        [within % self.width, within / self.width, neuron / sheet]
    }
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

/// A named box, as [first, end) ranges.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub name: String,
    pub columns: [usize; 2],
    pub rows: [usize; 2],
    /// All layers if not given.
    pub layers: Option<[usize; 2]>,
}

impl Region {
    pub fn contains(&self, neuron: usize, topology: &Topology) -> bool {
        let [x, y, z] = topology.place(neuron);
        let within = |[first, end]: [usize; 2], i| (first..end).contains(&i);
        within(self.columns, x)
            && within(self.rows, y)
            && self.layers.is_none_or(|layers| within(layers, z))
    }
}

/// What the walker can sense about its target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Sense {
    TargetLeft,
    TargetRight,
}

/// A walker on a track that is rewarded for stepping towards a target. In each
/// decision it senses the target's side, then steps to the side whose motor
/// region fired more.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskConfig {
    /// Number of places on the track.
    pub track: usize,
    /// How long the walker senses the target before stepping, in ms.
    pub sense_time: f64,
    /// Pause after each step, in ms.
    pub pause: f64,
    /// Motor regions.
    pub step_left: String,
    pub step_right: String,
    /// Without it the walker still moves but no reward signal is sent.
    pub reward: bool,
    /// How fast the expected reward follows the received one, per decision.
    pub expectation_rate: f64,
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
    /// Learn from the task's reward signal instead.
    #[serde(default)]
    pub rewarded: bool,
    /// Regions the sources and targets must lie in; empty means anywhere.
    #[serde(default)]
    pub from_regions: Vec<String>,
    #[serde(default)]
    pub to_regions: Vec<String>,
    /// Connect only neurons that share a region.
    #[serde(default)]
    pub same_region: bool,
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
    /// Region that receives it; everywhere if not given.
    pub region: Option<String>,
    /// Makes this a sense of the task: on only while the walker senses this.
    pub when: Option<Sense>,
}

/// A bar spanning all rows and layers that sweeps across the columns; input is
/// on only under it.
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

/// A neuron given as [column, row] in the first layer, or [column, row, layer].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(untagged)]
pub enum Probe {
    Flat([usize; 2]),
    Deep([usize; 3]),
}

impl Probe {
    pub fn place(self) -> [usize; 3] {
        match self {
            Probe::Flat([column, row]) => [column, row, 0],
            Probe::Deep(place) => place,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recording {
    /// Stretches recorded in full, as [start, end] in seconds.
    pub windows: Vec<[f64; 2]>,
    /// Neurons whose potentials are recorded.
    pub probes: Vec<Probe>,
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

    pub fn region(&self, name: &str) -> Option<&Region> {
        self.region.iter().find(|r| r.name == name)
    }

    fn validate_regions(&self) -> Result<(), String> {
        for (i, r) in self.region.iter().enumerate() {
            let fits = |[a, b]: [usize; 2], size| a < b && b <= size;
            let t = &self.topology;
            let layers = r.layers.unwrap_or([0, t.depth]);
            if !(fits(r.columns, t.width) && fits(r.rows, t.height) && fits(layers, t.depth)) {
                return Err(format!("region {}: empty or off the sheet", r.name));
            }
            if self.region[..i].iter().any(|other| other.name == r.name) {
                return Err(format!("region {} is defined twice", r.name));
            }
        }
        let connections = self
            .connection
            .iter()
            .flat_map(|c| c.from_regions.iter().chain(&c.to_regions));
        let inputs = self.input.iter().filter_map(|i| i.region.as_ref());
        let motors = self.task.iter().flat_map(|t| [&t.step_left, &t.step_right]);
        for name in connections.chain(inputs).chain(motors) {
            if self.region(name).is_none() {
                return Err(format!("there is no region called {name}"));
            }
        }
        Ok(())
    }

    fn validate_task(&self) -> Result<(), String> {
        if let Some(rule) = &self.reward_plasticity {
            rule.validate()?;
        }
        let Some(t) = &self.task else {
            if self.input.iter().any(|i| i.when.is_some()) {
                return Err("an input with `when` needs a [task]".into());
            }
            if self.connection.iter().any(|c| c.rewarded) {
                return Err("rewarded connections need a [task]".into());
            }
            return Ok(());
        };
        if t.track < 2 {
            return Err("task.track must be at least 2".into());
        }
        if !(t.sense_time >= self.simulation.dt && t.pause >= self.simulation.dt) {
            return Err("task.sense_time and pause must be at least simulation.dt".into());
        }
        if !(0.0..=1.0).contains(&t.expectation_rate) {
            return Err("task.expectation_rate must be between 0 and 1".into());
        }
        Ok(())
    }

    fn validate(&self) -> Result<(), String> {
        self.validate_regions()?;
        self.validate_task()?;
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
        if t.neurons() == 0 {
            return Err("topology.width, height and depth must be at least 1".into());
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
            if c.rewarded && (c.plastic || c.site != Site::Basal || !can_learn) {
                return Err(format!(
                    "connection {}: rewarded needs excitatory inputs to excitatory basal dendrites, without plastic",
                    i + 1
                ));
            }
            if c.rewarded && self.reward_plasticity.is_none() {
                return Err("rewarded connections need [reward_plasticity]".into());
            }
            if (c.plastic || c.rewarded) && c.weight == 0.0 {
                return Err(format!(
                    "connection {}: a learning connection cannot start at zero weight",
                    i + 1
                ));
            }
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
        for probe in &r.probes {
            let [x, y, z] = probe.place();
            if x >= t.width || y >= t.height || z >= t.depth {
                return Err(format!("recording probe [{x}, {y}, {z}] is off the sheet"));
            }
        }
        Ok(())
    }
}
