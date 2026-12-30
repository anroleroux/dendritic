# dendritic

A spiking neuron simulator in which each neuron has a soma, a basal dendrite and
an apical dendrite, each with its own membrane-potential differential equation.
The two dendrites learn by different rules, following Wright, Hedrick and
Komiyama ([Science 2025](https://www.science.org/doi/10.1126/science.ads4706)):

- **Basal:** input paired with the neuron's own spikes (STDP). Input without a
  spike weakens the synapse slightly.
- **Apical:** input paired with input to nearby synapses, regardless of spikes.

## Networks

```bash
cargo run --release -- network configs/walker.toml site/walker
cargo run --release -- network configs/network_2d.toml site/motion
cargo run --release -- network configs/block_3d.toml site/block
cp web/index.html site/
python3 -m http.server -d site
```

Then open http://localhost:8000. CI does the same on every push and, on `main`,
publishes the result to GitHub Pages.

The configs set the sheet size and number of layers, named regions, who connects to whom and how far,
external input, the task, learning, balancing, and what is recorded. Neurons run
in parallel for as long as the shortest transmission delay, then exchange
spikes. The seed fixes the result, whatever the number of threads.

### Walker: senses, motors and reward

`configs/walker.toml` closes the loop between the network and a small world. A
walker on a track senses for 200 ms whether its target is to the left or right,
then steps towards whichever motor region fired more. Its step decides what it
senses next.

Connections from senses to motors start out equal. When input is followed by a
spike the synapse becomes eligible for change, and the reward signal (reward
minus the reward expected for that sense) then strengthens or weakens it.

Share of correct steps in the last sixth of 45 s runs:

| | Seeds | Correct |
|---|---|---|
| As configured | 6 | 84-100% |
| Motor regions swapped | 4 | 84-100% |
| No reward signal | 6 | 20-64% |

Each figure covers 25 steps. A walker that has learned nothing can score below
50%, because it gets stuck at one end with the target always on the other side.

The reward rule is a standard one, not from the paper below, which only notes that
such signals probably act alongside its two rules.

### Moving bar

`configs/network_2d.toml` is 2,000 neurons and about 230,000 synapses, with a bar
of input that sweeps across the sheet.

After 30 simulated seconds, connections pointing against the
bar's motion are clearly weaker than those pointing along it. Reversing the bar
reverses this, and without a bar there is no preference; `cargo test` checks both.

### Layers in 3D

`topology.depth` stacks sheets into a block, with distances measured in three
dimensions. `configs/block_3d.toml` has 2,880 neurons in six layers. Only the
bottom two see the bar. Each pair of layers connects up onto basal dendrites and
back down onto apical ones.

Strength of connections pointing with the bar minus those pointing against it, in
percentage points, averaged over each pair of layers (30 s runs):

| Layers | As configured (3 seeds) | No upward connections (1 seed) |
|---|---|---|
| Top | 7-9 | 0 |
| Middle | 20 | 0 |
| Input | 52-53 | 47 |

How far it spreads depends on the strength of the upward connections, which was
set by hand: at half the strength the top layers reach only 1. The layers are not
a model of real cortical layers.

**Balancing is an assumption.** Excitatory weights are scaled to hold each neuron
near a target rate, and a neuron's apical weights share a budget, so some shrink
as others grow. The paper below argues against upscaling in silenced neurons, so
treat this as an engineering choice.

## Single neuron

```bash
cargo run --release -- single configs/single_neuron.toml out
```

| Output | Shows |
|---|---|
| `stdp.svg`, `stdp.csv` | Basal change against input-spike timing |
| `compartments.svg`, `compartments.csv` | Both dendrites with spikes intact and blocked |
| `apical_distance.csv`, `apical_timing.csv` | Reach of the apical rule in space and time |

### Experiments

Each synapse's current (EPSC) is measured with the soma clamped, before and
after sixty repetitions at one per second.

1. **Spike timing.** A basal input is paired with a spike evoked by a current
   pulse. `cargo test` checks the curve against points read off the published
   figure (`data/stdp_reference.csv`).
2. **Compartments.** A basal synapse, an apical cluster and an isolated apical
   synapse receive input together just before the pulse, first normally and then
   with the neuron's spike mechanism removed.

### What this does and does not show

The learning rules are written in, with parameters chosen to match published
results. The experiments show that the neuron, synapses, timing and measurement
work together; they do not derive the rules from biology such as calcium dynamics.

Compared with the paper ([full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12906676/)):

- **Blocking spikes.** Apical plasticity was unaffected, as here. Basal
  strengthening was reduced and the share of weakening synapses doubled; here
  the one basal synapse goes from strengthening to slight weakening. The paper
  gives no strength for this, so `input_cost` is set from the right tail of the
  STDP figure.
- **Spike timing.** The paper found that input coinciding with spikes predicts
  basal strengthening, but saw no effect of their order, and notes its time
  resolution may be too low to tell. The STDP curve comes from other work.
- **Apical reach.** Coactivity between neighbours was raised within 20 um, and
  the growth analysis used neighbours within 10 um. The linear falloff to 20 um
  is our simplification.
- **Apical time window and strength** (`tau`, `amplitude`) are assumptions.
- **Apical weakening.** The paper found no activity pattern that predicts it, so
  the apical rule only strengthens for now.

Synapse position affects learning only, since each dendrite is one compartment.
