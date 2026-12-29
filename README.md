# dendritic

A spiking neuron simulator in which each neuron has a soma, a basal dendrite and
an apical dendrite, each with its own membrane-potential differential equation.
The two dendrites learn by different rules, following Wright, Hedrick and
Komiyama ([Science 2025](https://www.science.org/doi/10.1126/science.ads4706)):

- **Basal:** input paired with the neuron's own spikes (STDP).
- **Apical:** input paired with input to nearby synapses, regardless of spikes.

So far this is one neuron, run through two experiments:

```bash
cargo run --release -- configs/single_neuron.toml out
```

| Output | Shows |
|---|---|
| `stdp.svg`, `stdp.csv` | Basal change against input-spike timing |
| `compartments.svg`, `compartments.csv` | Both dendrites with spikes intact and blocked |
| `apical_distance.csv`, `apical_timing.csv` | Reach of the apical rule in space and time |

## Experiments

Each synapse's current (EPSC) is measured with the soma clamped, before and
after sixty repetitions at one per second.

1. **Spike timing.** A basal input is paired with a spike evoked by a current
   pulse. `cargo test` checks the curve against points read off the published
   figure (`data/stdp_reference.csv`).
2. **Compartments.** A basal synapse, an apical cluster and an isolated apical
   synapse receive input together just before the pulse, first normally and then
   with the neuron's spike mechanism removed.

## What this does and does not show

The learning rules are written in, with parameters chosen to match published
results. The experiments show that the neuron, synapses, timing and measurement
work together; they do not derive the rules from biology such as calcium dynamics.

Values without a published source here: the apical time window (`tau`) and
strength (`amplitude`). The apical rule only strengthens; it has no depression yet.
Synapse position affects learning only, since each dendrite is one compartment.
