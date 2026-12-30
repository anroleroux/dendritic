//! A sheet or layered block of neurons connected by delayed synapses.
//!
//! Every spike takes at least the shortest delay to arrive, so for that long
//! neurons cannot affect each other. The network therefore advances in blocks
//! of that length: neurons run in parallel, then exchange their spikes.

use rayon::prelude::*;
use serde::Serialize;

use crate::{
    network_config::{
        Connection, Direction, Homeostasis, NetworkConfig, Population, Region, Sense, Site,
    },
    neuron::{Input, Neuron, NeuronParams},
    plasticity::{ApicalRule, BasalRule, RewardRule, Synapse, Trace},
    task::{Decision, Task},
};

/// SplitMix64: small, fast and identical on every platform.
#[derive(Debug, Clone)]
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub(crate) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Poisson count, given exp(-mean).
    fn poisson(&mut self, exp_minus_mean: f64) -> u32 {
        let (mut count, mut product) = (0, self.unit());
        while product > exp_minus_mean {
            product *= self.unit();
            count += 1;
        }
        count
    }

    /// Move a random sample of `n` items to the front of `items`.
    fn sample<T>(&mut self, items: &mut [T], n: usize) {
        for i in 0..n {
            let j = i + (self.unit() * (items.len() - i) as f64) as usize;
            items.swap(i, j);
        }
    }
}

/// Open conductances on one compartment, in nS.
#[derive(Debug, Clone, Copy, Default)]
struct Conductance {
    excitatory: f64,
    inhibitory: f64,
}

/// What a synapse connects.
#[derive(Debug, Clone, Copy)]
pub struct Link {
    pub source: u32,
    pub target: u32,
    pub site: Site,
    pub plastic: bool,
    pub rewarded: bool,
    delay_steps: u32,
}

/// A neuron and everything only it changes, including its incoming synapses.
#[derive(Debug)]
struct Unit {
    neuron: Neuron,
    /// Soma, basal, apical.
    conductances: [Conductance; 3],
    spike_trace: Trace,
    /// Plastic basal synapses, then rewarded ones, then plastic apical ones
    /// sorted by position, then fixed ones.
    synapses: Vec<Synapse>,
    links: Vec<Link>,
    basal_end: usize,
    rewarded_end: usize,
    apical_end: usize,
    /// Synapses due to receive input, by step modulo its length.
    in_flight: Vec<Vec<u32>>,
    /// Own random stream, so results do not depend on the number of threads.
    rng: Rng,
    /// Steps at which it fired in the current block.
    fired: Vec<usize>,
    /// Potentials after each step of the current block, for probed neurons.
    potentials: Option<Vec<[f64; 3]>>,
    spikes_since_balance: u32,
    rate: f64,
    apical_budget: f64,
}

/// Neurons handed to a thread at a time.
const NEURONS_PER_TASK: usize = 100;

pub struct Network {
    config: NetworkConfig,
    pub inhibitory: Vec<bool>,
    units: Vec<Unit>,
    /// For each neuron, its (target, index in the target's synapses, delay).
    outgoing: Vec<Vec<(u32, u32, u32)>>,
    basal_rule: BasalRule,
    apical_rule: ApicalRule,
    reward_rule: Option<RewardRule>,
    task: Option<Task>,
    /// Steps within which no neuron can affect another.
    block: usize,
    step: usize,
}

#[derive(Debug, Serialize)]
pub struct ProbeRecord {
    pub neuron: usize,
    pub soma: Vec<f32>,
    pub basal: Vec<f32>,
    pub apical: Vec<f32>,
}

/// One stretch of the run in full. Times are ms from its start.
#[derive(Debug, Serialize)]
pub struct WindowRecord {
    pub start_s: f64,
    pub end_s: f64,
    pub spike_ms: Vec<f32>,
    pub spike_neuron: Vec<u32>,
    pub probes: Vec<ProbeRecord>,
}

#[derive(Debug, Serialize)]
pub struct BarRecord {
    pub moves_right: bool,
    pub width: f64,
    pub speed: f64,
    pub period_ms: f64,
    /// Region it is limited to, if any.
    pub region: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct RegionRecord {
    pub name: String,
    pub columns: [usize; 2],
    pub rows: [usize; 2],
    pub layers: [usize; 2],
}

/// Mean change of the rewarded weights between two regions, in percent, at
/// the start and after every `every` decisions.
#[derive(Debug, Serialize)]
pub struct Pathway {
    pub from: String,
    pub to: String,
    pub change: Vec<f32>,
}

#[derive(Debug, Serialize)]
pub struct TaskRecord {
    pub track: usize,
    pub sense_ms: f64,
    pub period_ms: f64,
    pub rewarded: bool,
    /// Regions that receive each sense, if the input names one.
    pub sense_left: Option<String>,
    pub sense_right: Option<String>,
    pub step_left: String,
    pub step_right: String,
    pub decisions: Vec<Decision>,
    pub pathway_every: usize,
    pub pathways: Vec<Pathway>,
}

/// Decisions between samples of the pathway weights.
const PATHWAY_EVERY: usize = 10;

#[derive(Debug, Serialize)]
pub struct Recording {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub duration_s: f64,
    pub synapses: usize,
    pub inhibitory: Vec<u32>,
    pub bar: Option<BarRecord>,
    pub probe_interval_ms: f64,
    pub windows: Vec<WindowRecord>,
    pub rate_bin_ms: f64,
    pub excitatory_hz: Vec<f32>,
    pub inhibitory_hz: Vec<f32>,
    /// Mean change of plastic basal weights in percent, by how many columns
    /// the target lies to the right of the source.
    pub learned: Vec<(i32, f64)>,
    /// The same, for the neurons of each layer.
    pub learned_by_layer: Vec<Vec<(i32, f64)>>,
    pub regions: Vec<RegionRecord>,
    pub task: Option<TaskRecord>,
}

fn site_index(site: Site) -> usize {
    match site {
        Site::Soma => 0,
        Site::Basal => 1,
        Site::Apical => 2,
    }
}

/// What every neuron reads while a block runs.
struct Shared<'a> {
    config: &'a NetworkConfig,
    inhibitory: &'a [bool],
    basal_rule: &'a BasalRule,
    apical_rule: &'a ApicalRule,
    reward_rule: Option<&'a RewardRule>,
    /// Fractions of the conductances left after one step.
    keep: Conductance,
}

/// One input source during one step.
struct ExternalInput<'a> {
    region: Option<&'a Region>,
    to: Population,
    site: usize,
    weight: f64,
    /// Probability that a neuron gets no event.
    none: f64,
    /// Columns it covers, if it is a bar.
    columns: Option<std::ops::Range<f64>>,
}

fn external_inputs(
    config: &NetworkConfig,
    step: usize,
    sensed: Option<Sense>,
) -> Vec<ExternalInput<'_>> {
    let dt = config.simulation.dt;
    let now = step as f64 * dt;
    config
        .input
        .iter()
        .filter(|input| input.when.is_none() || input.when == sensed)
        .map(|input| ExternalInput {
            region: input.region.as_deref().and_then(|name| config.region(name)),
            to: input.to,
            site: site_index(input.site),
            weight: input.weight,
            none: (-input.rate * dt / 1000.0).exp(),
            columns: input.bar.as_ref().map(|bar| {
                let left = bar.left_edge(config.topology.width, now);
                left..left + bar.width
            }),
        })
        .collect()
}

impl Unit {
    fn new(
        neuron: Neuron,
        mut incoming: Vec<(Link, Synapse)>,
        config: &NetworkConfig,
        rng: Rng,
    ) -> Self {
        let class = |l: &Link| match (l.plastic, l.site) {
            (true, Site::Basal) => 0,
            _ if l.rewarded => 1,
            (true, _) => 2,
            (false, _) => 3,
        };
        incoming.sort_by(|(la, a), (lb, b)| {
            (class(la).cmp(&class(lb))).then(a.position.total_cmp(&b.position))
        });
        let basal_end = incoming.partition_point(|(l, _)| class(l) < 1);
        let rewarded_end = incoming.partition_point(|(l, _)| class(l) < 2);
        let apical_end = incoming.partition_point(|(l, _)| class(l) < 3);
        let (links, synapses): (Vec<Link>, Vec<Synapse>) = incoming.into_iter().unzip();
        Unit {
            neuron,
            conductances: Default::default(),
            spike_trace: Trace::default(),
            apical_budget: synapses[rewarded_end..apical_end]
                .iter()
                .map(|s| s.weight)
                .sum(),
            synapses,
            links,
            basal_end,
            rewarded_end,
            apical_end,
            in_flight: Vec::new(),
            rng,
            fired: Vec::new(),
            potentials: None,
            spikes_since_balance: 0,
            rate: config.homeostasis.target_rate,
        }
    }

    /// Take in the spikes arriving at the start of `step`.
    fn receive(&mut self, step: usize, shared: &Shared) {
        let config = shared.config;
        let now = step as f64 * config.simulation.dt;
        let slot = step % self.in_flight.len();
        let mut due = std::mem::take(&mut self.in_flight[slot]);
        for id in due.drain(..) {
            let id = id as usize;
            let link = self.links[id];
            let g = &mut self.conductances[site_index(link.site)];
            if shared.inhibitory[link.source as usize] {
                g.inhibitory += self.synapses[id].weight;
            } else {
                g.excitatory += self.synapses[id].weight;
            }
            if id < self.basal_end {
                shared
                    .basal_rule
                    .on_input(&mut self.synapses[id], &self.spike_trace, now);
            } else if id < self.rewarded_end {
                if let Some(rule) = shared.reward_rule {
                    rule.on_input(&mut self.synapses[id], now);
                }
            } else if id < self.apical_end {
                let apical = &mut self.synapses[self.rewarded_end..self.apical_end];
                shared
                    .apical_rule
                    .on_input(apical, id - self.rewarded_end, now);
            }
        }
        // Hand the buffer back so its allocation is reused.
        self.in_flight[slot] = due;
    }

    fn receive_external(&mut self, inputs: &[ExternalInput], shared: &Shared, i: usize) {
        let (inhibitory, topology) = (shared.inhibitory[i], &shared.config.topology);
        let column = (i % topology.width) as f64;
        for input in inputs {
            let wanted = inhibitory == (input.to == Population::Inhibitory);
            let lit = input.columns.as_ref().is_none_or(|c| c.contains(&column));
            let inside = input.region.is_none_or(|r| r.contains(i, topology));
            if wanted && lit && inside {
                let events = self.rng.poisson(input.none);
                self.conductances[input.site].excitatory += events as f64 * input.weight;
            }
        }
    }

    /// Advance the membrane potentials through `step`.
    fn integrate(&mut self, step: usize, shared: &Shared, inhibitory: bool) {
        let (s, dt) = (&shared.config.synapse, shared.config.simulation.dt);
        let current = |g: &Conductance, v: f64| {
            g.excitatory * (s.e_excitatory - v) + g.inhibitory * (s.e_inhibitory - v)
        };
        let [soma, basal, apical] = &self.conductances;
        let input = Input {
            soma: current(soma, self.neuron.v_soma),
            basal: current(basal, self.neuron.v_basal),
            apical: current(apical, self.neuron.v_apical),
        };
        if self
            .neuron
            .step(params(shared.config, inhibitory), input, dt)
        {
            let now = (step + 1) as f64 * dt;
            shared.basal_rule.on_spike(
                &mut self.synapses[..self.basal_end],
                &mut self.spike_trace,
                now,
            );
            if let Some(rule) = shared.reward_rule {
                rule.on_spike(&mut self.synapses[self.basal_end..self.rewarded_end], now);
            }
            self.fired.push(step);
            self.spikes_since_balance += 1;
        }
        for g in &mut self.conductances {
            g.excitatory *= shared.keep.excitatory;
            g.inhibitory *= shared.keep.inhibitory;
        }
        if let Some(potentials) = &mut self.potentials {
            let n = &self.neuron;
            potentials.push([n.v_soma, n.v_basal, n.v_apical]);
        }
    }

    fn balance(&mut self, h: &Homeostasis, inhibitory: bool) {
        let rate = self.spikes_since_balance as f64 / h.interval;
        self.spikes_since_balance = 0;
        self.rate += (rate - self.rate) * h.interval / h.tau_rate;
        if !h.enabled || inhibitory {
            return;
        }
        let factor = (1.0 + h.gain * (1.0 - self.rate / h.target_rate)).clamp(0.5, 2.0);
        for s in &mut self.synapses[..self.rewarded_end] {
            s.weight = (s.weight * factor).min(s.max);
        }
        let apical = &mut self.synapses[self.rewarded_end..self.apical_end];
        let total: f64 = apical.iter().map(|s| s.weight).sum();
        if total > 0.0 {
            let ceiling: f64 = apical.iter().map(|s| s.max).sum();
            self.apical_budget = (self.apical_budget * factor).min(ceiling);
            let scale = self.apical_budget / total;
            for s in apical {
                s.weight = (s.weight * scale).min(s.max);
            }
        }
    }
}

impl Network {
    pub fn new(config: &NetworkConfig) -> Self {
        let t = &config.topology;
        let n = t.neurons();
        let mut rng = Rng(config.simulation.seed);

        let mut order: Vec<usize> = (0..n).collect();
        let inhibitory_count = (n as f64 * t.inhibitory_fraction).round() as usize;
        rng.sample(&mut order, inhibitory_count);
        let mut inhibitory = vec![false; n];
        for &i in &order[..inhibitory_count] {
            inhibitory[i] = true;
        }

        let mut units: Vec<Unit> = (0..n)
            .map(|target| {
                let incoming = config
                    .connection
                    .iter()
                    .flat_map(|c| connect(config, c, target, &inhibitory, &mut rng))
                    .collect();
                let neuron = Neuron::at_rest(params(config, inhibitory[target]));
                Unit::new(neuron, incoming, config, Rng(rng.next()))
            })
            .collect();
        for probe in &config.recording.probes {
            units[t.index(probe.place())].potentials = Some(Vec::new());
        }

        let mut outgoing = vec![Vec::new(); n];
        let (mut shortest, mut longest) = (u32::MAX, 0);
        for unit in &units {
            for (id, link) in unit.links.iter().enumerate() {
                outgoing[link.source as usize].push((link.target, id as u32, link.delay_steps));
                shortest = shortest.min(link.delay_steps);
                longest = longest.max(link.delay_steps);
            }
        }
        // A spike at the end of step s is felt in step s + 1 + delay. Without
        // connections any block length would do.
        let block = if longest == 0 {
            10
        } else {
            shortest as usize + 1
        };
        for unit in &mut units {
            unit.in_flight = vec![Vec::new(); block + longest as usize + 1];
        }

        Network {
            config: config.clone(),
            inhibitory,
            units,
            outgoing,
            basal_rule: BasalRule::new(&config.basal_plasticity),
            apical_rule: ApicalRule::new(&config.apical_plasticity),
            reward_rule: config.reward_plasticity.as_ref().map(RewardRule::new),
            task: config.task.as_ref().map(|t| Task::new(config, t)),
            block,
            step: 0,
        }
    }

    pub fn synapses(&self) -> impl Iterator<Item = (&Link, &Synapse)> {
        self.units
            .iter()
            .flat_map(|u| u.links.iter().zip(&u.synapses))
    }

    /// Advance by one block, but not beyond step `limit`. Returns the spikes as
    /// (step, neuron) in order.
    fn advance(&mut self, limit: usize) -> Vec<(usize, u32)> {
        let h = &self.config.homeostasis;
        let balance_every = (h.interval * 1000.0 / self.config.simulation.dt).round() as usize;
        let next_balance = (self.step / balance_every + 1) * balance_every;
        let next_event = self
            .task
            .as_ref()
            .map_or(limit, |t| t.next_event(self.step));
        let end = (self.step + self.block)
            .min(limit)
            .min(next_balance)
            .min(next_event);
        let steps = self.step..end;

        let sensed = self.task.as_ref().and_then(|t| t.sensed(self.step));
        let inputs: Vec<Vec<ExternalInput>> = steps
            .clone()
            .map(|step| external_inputs(&self.config, step, sensed))
            .collect();
        let (dt, s) = (self.config.simulation.dt, &self.config.synapse);
        let shared = Shared {
            config: &self.config,
            inhibitory: &self.inhibitory,
            basal_rule: &self.basal_rule,
            apical_rule: &self.apical_rule,
            reward_rule: self.reward_rule.as_ref(),
            keep: Conductance {
                excitatory: (-dt / s.tau_excitatory).exp(),
                inhibitory: (-dt / s.tau_inhibitory).exp(),
            },
        };
        self.units
            .par_iter_mut()
            .with_min_len(NEURONS_PER_TASK)
            .enumerate()
            .for_each(|(i, unit)| {
                unit.fired.clear();
                if let Some(potentials) = &mut unit.potentials {
                    potentials.clear();
                }
                let inhibitory = shared.inhibitory[i];
                for (step, inputs) in steps.clone().zip(&inputs) {
                    unit.receive(step, &shared);
                    unit.receive_external(inputs, &shared, i);
                    unit.integrate(step, &shared, inhibitory);
                }
            });

        let mut spikes = Vec::new();
        for i in 0..self.units.len() {
            for k in 0..self.units[i].fired.len() {
                let step = self.units[i].fired[k];
                spikes.push((step, i as u32));
                for &(target, id, delay) in &self.outgoing[i] {
                    let queue = &mut self.units[target as usize].in_flight;
                    let slot = (step + 1 + delay as usize) % queue.len();
                    queue[slot].push(id);
                }
            }
        }
        spikes.sort_unstable();

        self.step = end;
        if let Some(task) = &mut self.task {
            let excitatory = spikes.iter().filter(|(_, i)| !self.inhibitory[*i as usize]);
            task.count(excitatory.map(|&(_, i)| i as usize));
            let signal = task.finish(end);
            if let (Some(signal), Some(rule)) = (signal, &self.reward_rule) {
                let now = end as f64 * dt;
                self.units.par_iter_mut().for_each(|u| {
                    rule.on_reward(&mut u.synapses[u.basal_end..u.rewarded_end], signal, now)
                });
            }
        }
        if end == next_balance {
            for (unit, &inhibitory) in self.units.iter_mut().zip(&self.inhibitory) {
                unit.balance(&self.config.homeostasis, inhibitory);
            }
        }
        spikes
    }

    /// Mean change of plastic basal weights in percent, by column offset
    /// (target column - source column).
    pub fn learned_by_offset(&self) -> Vec<(i32, f64)> {
        self.learned_where(|_| true)
    }

    /// The same for only the target neurons that `wanted` accepts.
    pub fn learned_where(&self, wanted: impl Fn(usize) -> bool) -> Vec<(i32, f64)> {
        let width = self.config.topology.width as i32;
        let mut sums = vec![(0.0, 0usize); 2 * width as usize];
        for (link, s) in self.synapses() {
            if link.plastic && link.site == Site::Basal && wanted(link.target as usize) {
                let offset = link.target as i32 % width - link.source as i32 % width;
                let bin = &mut sums[(offset + width) as usize];
                bin.0 += s.weight / s.initial - 1.0;
                bin.1 += 1;
            }
        }
        sums.iter()
            .enumerate()
            .filter(|(_, (_, count))| *count > 0)
            .map(|(i, (sum, count))| (i as i32 - width, 100.0 * sum / *count as f64))
            .collect()
    }

    /// Mean change of the rewarded weights between each pair of regions.
    fn pathway_changes(&self) -> Vec<(usize, usize, f32)> {
        let (regions, topology) = (&self.config.region, &self.config.topology);
        let home = |neuron: u32| {
            regions
                .iter()
                .position(|r| r.contains(neuron as usize, topology))
        };
        let mut sums = vec![(0.0, 0usize); regions.len() * regions.len()];
        for (link, s) in self.synapses().filter(|(l, _)| l.rewarded) {
            if let (Some(from), Some(to)) = (home(link.source), home(link.target)) {
                let sum = &mut sums[from * regions.len() + to];
                sum.0 += s.weight / s.initial - 1.0;
                sum.1 += 1;
            }
        }
        sums.iter()
            .enumerate()
            .filter(|(_, (_, count))| *count > 0)
            .map(|(i, (sum, count))| {
                let percent = 100.0 * sum / *count as f64;
                (i / regions.len(), i % regions.len(), percent as f32)
            })
            .collect()
    }

    /// Run for the configured duration and record it.
    pub fn run(&mut self) -> Recording {
        let c = self.config.clone();
        let (dt, r) = (c.simulation.dt, &c.recording);
        let to_steps = |ms: f64| (ms / dt).round() as usize;
        let steps = to_steps(c.simulation.duration * 1000.0);
        let bin_steps = to_steps(r.rate_bin).max(1);
        let probe_steps = to_steps(r.probe_interval).max(1);
        let ranges: Vec<_> = r
            .windows
            .iter()
            .map(|[a, b]| to_steps(a * 1000.0)..to_steps(b * 1000.0))
            .collect();
        let mut windows: Vec<_> = r
            .windows
            .iter()
            .map(|&[start_s, end_s]| WindowRecord {
                start_s,
                end_s,
                spike_ms: Vec::new(),
                spike_neuron: Vec::new(),
                probes: r
                    .probes
                    .iter()
                    .map(|probe| ProbeRecord {
                        neuron: c.topology.index(probe.place()),
                        soma: Vec::new(),
                        basal: Vec::new(),
                        apical: Vec::new(),
                    })
                    .collect(),
            })
            .collect();

        let inhibitory_count = self.inhibitory.iter().filter(|i| **i).count();
        let excitatory_count = self.inhibitory.len() - inhibitory_count;
        let bin_s = bin_steps as f64 * dt / 1000.0;
        let to_hz =
            |spikes: usize, cells: usize| (spikes as f64 / bin_s / cells.max(1) as f64) as f32;
        let (mut excitatory_hz, mut inhibitory_hz) = (Vec::new(), Vec::new());
        let (mut excitatory_spikes, mut inhibitory_spikes) = (0, 0);

        let name = |i: usize| c.region[i].name.clone();
        let mut pathways: Vec<_> = self
            .pathway_changes()
            .into_iter()
            .map(|(from, to, change)| Pathway {
                from: name(from),
                to: name(to),
                change: vec![change],
            })
            .collect();
        let mut sampled = 0;

        let mut next_bin = bin_steps;
        while self.step < steps {
            let start = self.step;
            let spikes = self.advance(steps.min(next_bin));
            for &(_, i) in &spikes {
                if self.inhibitory[i as usize] {
                    inhibitory_spikes += 1;
                } else {
                    excitatory_spikes += 1;
                }
            }
            for (w, range) in windows.iter_mut().zip(&ranges) {
                for &(step, i) in spikes.iter().filter(|(step, _)| range.contains(step)) {
                    let elapsed = (step + 1 - range.start) as f64 * dt;
                    w.spike_ms.push((elapsed * 10.0).round() as f32 / 10.0);
                    w.spike_neuron.push(i);
                }
                for step in (start..self.step).filter(|step| {
                    range.contains(step) && (step - range.start).is_multiple_of(probe_steps)
                }) {
                    let round = |v: f64| (v * 10.0).round() as f32 / 10.0;
                    for p in &mut w.probes {
                        let potentials = self.units[p.neuron].potentials.as_ref();
                        let [soma, basal, apical] =
                            potentials.expect("probed neurons keep potentials")[step - start];
                        p.soma.push(round(soma));
                        p.basal.push(round(basal));
                        p.apical.push(round(apical));
                    }
                }
            }
            let made = self.task.as_ref().map_or(0, |t| t.decisions.len());
            if made / PATHWAY_EVERY > sampled {
                sampled = made / PATHWAY_EVERY;
                for (p, (_, _, change)) in pathways.iter_mut().zip(self.pathway_changes()) {
                    p.change.push(change);
                }
            }
            if self.step == next_bin {
                excitatory_hz.push(to_hz(excitatory_spikes, excitatory_count));
                inhibitory_hz.push(to_hz(inhibitory_spikes, inhibitory_count));
                (excitatory_spikes, inhibitory_spikes) = (0, 0);
                next_bin += bin_steps;
            }
        }

        Recording {
            width: c.topology.width,
            height: c.topology.height,
            depth: c.topology.depth,
            duration_s: c.simulation.duration,
            synapses: self.synapses().count(),
            inhibitory: (0..self.inhibitory.len() as u32)
                .filter(|&i| self.inhibitory[i as usize])
                .collect(),
            bar: c
                .input
                .iter()
                .find_map(|i| Some((i.bar.as_ref()?, &i.region)))
                .map(|(b, region)| BarRecord {
                    region: region.clone(),
                    moves_right: b.direction == Direction::Right,
                    width: b.width,
                    speed: b.speed,
                    period_ms: b.period,
                }),
            probe_interval_ms: probe_steps as f64 * dt,
            windows,
            rate_bin_ms: bin_steps as f64 * dt,
            excitatory_hz,
            inhibitory_hz,
            learned: self.learned_by_offset(),
            learned_by_layer: (0..c.topology.depth)
                .map(|layer| self.learned_where(|target| c.topology.place(target)[2] == layer))
                .collect(),
            regions: c
                .region
                .iter()
                .map(|r| RegionRecord {
                    name: r.name.clone(),
                    columns: r.columns,
                    rows: r.rows,
                    layers: r.layers.unwrap_or([0, c.topology.depth]),
                })
                .collect(),
            task: c
                .task
                .as_ref()
                .zip(self.task.as_ref())
                .map(|(t, task)| TaskRecord {
                    track: t.track,
                    sense_ms: t.sense_time,
                    period_ms: t.sense_time + t.pause,
                    rewarded: t.reward,
                    sense_left: sensing_region(&c, Sense::TargetLeft),
                    sense_right: sensing_region(&c, Sense::TargetRight),
                    step_left: t.step_left.clone(),
                    step_right: t.step_right.clone(),
                    decisions: task.decisions.clone(),
                    pathway_every: PATHWAY_EVERY,
                    pathways,
                }),
        }
    }
}

fn params(config: &NetworkConfig, inhibitory: bool) -> &NeuronParams {
    if inhibitory {
        &config.neuron.inhibitory
    } else {
        &config.neuron.excitatory
    }
}

fn sensing_region(config: &NetworkConfig, sense: Sense) -> Option<String> {
    let input = config.input.iter().find(|i| i.when == Some(sense))?;
    input.region.clone()
}

fn in_regions(config: &NetworkConfig, names: &[String], neuron: usize) -> bool {
    names.is_empty()
        || names
            .iter()
            .filter_map(|name| config.region(name))
            .any(|r| r.contains(neuron, &config.topology))
}

fn share_region(config: &NetworkConfig, a: usize, b: usize) -> bool {
    let t = &config.topology;
    config
        .region
        .iter()
        .any(|r| r.contains(a, t) && r.contains(b, t))
}

/// Draw one target neuron's inputs for one kind of connection.
fn connect(
    config: &NetworkConfig,
    c: &Connection,
    target: usize,
    inhibitory: &[bool],
    rng: &mut Rng,
) -> Vec<(Link, Synapse)> {
    if inhibitory[target] != (c.to == Population::Inhibitory)
        || !in_regions(config, &c.to_regions, target)
    {
        return Vec::new();
    }
    let t = &config.topology;
    let [tx, ty, tz] = t.place(target);
    let reach = c.max_distance.floor() as usize;
    let near = |i: usize, size: usize| i.saturating_sub(reach)..(i + reach + 1).min(size);
    let mut sources = Vec::new();
    for z in near(tz, t.depth) {
        for y in near(ty, t.height) {
            for x in near(tx, t.width) {
                let source = t.index([x, y, z]);
                let square = |a: usize, b: usize| (a.abs_diff(b) as f64).powi(2);
                let distance = (square(x, tx) + square(y, ty) + square(z, tz)).sqrt();
                let wanted = inhibitory[source] == (c.from == Population::Inhibitory);
                let allowed = in_regions(config, &c.from_regions, source)
                    && (!c.same_region || share_region(config, source, target));
                if source != target && wanted && allowed && distance <= c.max_distance {
                    sources.push((source, distance));
                }
            }
        }
    }
    let count = c.inputs.min(sources.len());
    rng.sample(&mut sources, count);
    sources.truncate(count);
    sources
        .into_iter()
        .map(|(source, distance)| {
            let delay = t.delay_base + distance * t.delay_per_site;
            let link = Link {
                source: source as u32,
                target: target as u32,
                site: c.site,
                plastic: c.plastic,
                rewarded: c.rewarded,
                delay_steps: (delay / config.simulation.dt).round() as u32,
            };
            let position = rng.unit() * t.apical_length;
            let max = c.weight * config.synapse.max_growth;
            (link, Synapse::new(c.weight, max, position))
        })
        .collect()
}
