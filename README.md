# dendritic

A spiking neuron simulator in which each neuron has a soma, a basal dendrite and
an apical dendrite, each with its own membrane-potential differential equation.

The first milestone is one neuron with one plastic synapse, reproducing the
spike-timing curve for long-term potentiation and depression:

```bash
cargo run --release -- configs/stdp.toml out
```

This writes `out/stdp.csv` and `out/stdp.svg`. `cargo test` checks the simulated
curve against points read off the published figure (`data/stdp_reference.csv`).

## The experiment

1. Clamp the soma and measure the synaptic current (EPSC).
2. Sixty times, once per second, deliver a synaptic input and evoke a spike with
   a current pulse. Timing is measured from the spike that actually occurs.
3. Measure the EPSC again and report the change.

## What this does and does not show

The time windows of the learning rule are parameters fitted to the curve, so the
match shows that the neuron, synapse, timing and measurement work together. It
does not derive the curve from underlying biology such as calcium dynamics.

The apical dendrite has its potential but no synapses yet.
