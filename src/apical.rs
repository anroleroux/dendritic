//! Apical dendrite whose synapses learn from local coactivity: input arriving
//! close in space and time to input at a neighbour strengthens both synapses.
//! The neuron's own spikes play no part.

use serde::Deserialize;

use crate::synapse::SynapseParams;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApicalPlasticityParams {
    pub amplitude: f64,
    /// Distance at which neighbours stop interacting, in um.
    pub reach: f64,
    /// Decay time of the trace each input leaves for its neighbours.
    pub tau: f64,
}

#[derive(Debug, Clone)]
struct ApicalSynapse {
    weight: f64,
    trace: f64,
    /// Synapses within reach, with their proximity from 0 (at reach) to 1.
    neighbours: Vec<(usize, f64)>,
}

#[derive(Debug, Clone)]
pub struct ApicalDendrite {
    synapses: Vec<ApicalSynapse>,
    /// The dendrite is one compartment, so its synapses share a conductance.
    conductance: f64,
    keep_conductance: f64,
    keep_trace: f64,
}

impl ApicalDendrite {
    pub fn new(p: &SynapseParams, l: &ApicalPlasticityParams, positions: &[f64], dt: f64) -> Self {
        let neighbours = |i: usize| {
            let proximity = |x: f64| 1.0 - (x - positions[i]).abs() / l.reach;
            (0..positions.len())
                .filter(|&j| j != i)
                .map(|j| (j, proximity(positions[j])))
                .filter(|&(_, near)| near > 0.0)
                .collect()
        };
        ApicalDendrite {
            synapses: (0..positions.len())
                .map(|i| ApicalSynapse {
                    weight: p.weight,
                    trace: 0.0,
                    neighbours: neighbours(i),
                })
                .collect(),
            conductance: 0.0,
            keep_conductance: (-dt / p.tau_decay).exp(),
            keep_trace: (-dt / l.tau).exp(),
        }
    }

    pub fn weight(&self, i: usize) -> f64 {
        self.synapses[i].weight
    }

    pub fn decay(&mut self) {
        self.conductance *= self.keep_conductance;
        for s in &mut self.synapses {
            s.trace *= self.keep_trace;
        }
    }

    /// Input arrives at synapse `i`. Both members of each coactive pair
    /// change, so the result does not depend on which came first.
    pub fn on_input(&mut self, i: usize, p: &SynapseParams, l: &ApicalPlasticityParams) {
        self.conductance += self.synapses[i].weight;
        for n in 0..self.synapses[i].neighbours.len() {
            let (j, near) = self.synapses[i].neighbours[n];
            let change = p.weight * l.amplitude * near * self.synapses[j].trace;
            for k in [i, j] {
                let w = &mut self.synapses[k].weight;
                *w = (*w + change).min(p.weight_max);
            }
        }
        self.synapses[i].trace += 1.0;
    }

    /// Current into the dendrite at potential `v`.
    pub fn current(&self, p: &SynapseParams, v: f64) -> f64 {
        self.conductance * (p.e_reversal - v)
    }
}
