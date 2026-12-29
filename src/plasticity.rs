//! Synapses and the two learning rules. Both the single-neuron experiments and
//! the network use these.
//!
//! Traces are advanced only when something happens to them, so a synapse costs
//! nothing between events.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraceParams {
    pub amplitude: f64,
    pub tau_rise: f64,
    pub tau_decay: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BasalPlasticityParams {
    /// Left by presynaptic input, read when the neuron spikes.
    pub ltp: TraceParams,
    /// Left by a postsynaptic spike, read when input arrives.
    pub ltd: TraceParams,
    /// Fraction of the initial weight lost with every input. A spike close
    /// after the input outweighs it; without one the synapse weakens.
    pub input_cost: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApicalPlasticityParams {
    pub amplitude: f64,
    /// Distance at which neighbours stop interacting, in um.
    pub reach: f64,
    /// Decay time of the trace each input leaves for its neighbours.
    pub tau: f64,
}

/// Basal learning that waits for a reward signal.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewardPlasticityParams {
    /// How closely a spike must follow input for the synapse to become
    /// eligible, and the largest change one pair can cause per unit of reward.
    pub pairing: TraceParams,
    /// How long a synapse stays eligible.
    pub tau_eligibility: f64,
}

impl RewardPlasticityParams {
    pub fn validate(&self) -> Result<(), String> {
        let t = &self.pairing;
        if !(t.tau_rise > 0.0 && t.tau_decay > t.tau_rise && t.tau_decay.is_finite()) {
            return Err("reward_plasticity.pairing: need 0 < tau_rise < tau_decay".into());
        }
        if !(self.tau_eligibility.is_finite() && self.tau_eligibility > 0.0) {
            return Err("reward_plasticity.tau_eligibility must be positive".into());
        }
        Ok(())
    }
}

impl BasalPlasticityParams {
    pub fn validate(&self) -> Result<(), String> {
        for (name, t) in [("ltp", &self.ltp), ("ltd", &self.ltd)] {
            if !(t.tau_rise > 0.0 && t.tau_decay > t.tau_rise && t.tau_decay.is_finite()) {
                return Err(format!(
                    "basal_plasticity.{name}: need 0 < tau_rise < tau_decay"
                ));
            }
        }
        if !(self.input_cost.is_finite() && self.input_cost >= 0.0) {
            return Err("basal_plasticity.input_cost must not be negative".into());
        }
        Ok(())
    }
}

impl ApicalPlasticityParams {
    pub fn validate(&self) -> Result<(), String> {
        if !(self.reach > 0.0 && self.tau > 0.0) {
            return Err("apical_plasticity: reach and tau must be positive".into());
        }
        Ok(())
    }
}

/// Two exponentials started together by each event, valid at time `at`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Trace {
    slow: f64,
    fast: f64,
    at: f64,
}

/// Difference of two decaying exponentials, scaled so one event peaks at 1.
#[derive(Debug, Clone)]
struct Kernel {
    rise: f64,
    decay: f64,
    scale: f64,
}

impl Kernel {
    fn new(p: &TraceParams) -> Self {
        let (r, d) = (p.tau_rise, p.tau_decay);
        let t_peak = (d / r).ln() * d * r / (d - r);
        Kernel {
            rise: r,
            decay: d,
            scale: 1.0 / ((-t_peak / d).exp() - (-t_peak / r).exp()),
        }
    }

    fn at(&self, t: &Trace, now: f64) -> (f64, f64) {
        let elapsed = now - t.at;
        (
            t.slow * (-elapsed / self.decay).exp(),
            t.fast * (-elapsed / self.rise).exp(),
        )
    }

    fn value(&self, t: &Trace, now: f64) -> f64 {
        let (slow, fast) = self.at(t, now);
        self.scale * (slow - fast)
    }

    fn bump(&self, t: &mut Trace, now: f64) {
        let (slow, fast) = self.at(t, now);
        *t = Trace {
            slow: slow + 1.0,
            fast: fast + 1.0,
            at: now,
        };
    }
}

#[derive(Debug, Clone)]
pub struct Synapse {
    /// Peak conductance added by one input.
    pub weight: f64,
    /// Initial weight; plasticity amplitudes are fractions of it.
    pub initial: f64,
    pub max: f64,
    /// Position along its dendrite, in um.
    pub position: f64,
    input: Trace,
    /// Change waiting for a reward signal, as it stood at the given time.
    eligibility: (f64, f64),
}

impl Synapse {
    pub fn new(weight: f64, max: f64, position: f64) -> Self {
        Synapse {
            weight,
            initial: weight,
            max,
            position,
            input: Trace::default(),
            eligibility: (0.0, 0.0),
        }
    }

    fn change(&mut self, fraction: f64) {
        self.weight = (self.weight + self.initial * fraction).clamp(0.0, self.max);
    }
}

/// Input paired with the neuron's own spikes.
#[derive(Debug, Clone)]
pub struct BasalRule {
    params: BasalPlasticityParams,
    ltp: Kernel,
    ltd: Kernel,
}

impl BasalRule {
    pub fn new(params: &BasalPlasticityParams) -> Self {
        BasalRule {
            ltp: Kernel::new(&params.ltp),
            ltd: Kernel::new(&params.ltd),
            params: params.clone(),
        }
    }

    /// Input arrives: pay the input cost, and depress further if the neuron
    /// fired recently.
    pub fn on_input(&self, s: &mut Synapse, spikes: &Trace, now: f64) {
        let recent = self.ltd.value(spikes, now);
        s.change(-self.params.input_cost - self.params.ltd.amplitude * recent);
        self.ltp.bump(&mut s.input, now);
    }

    /// The neuron fired: potentiate its synapses that had input recently.
    pub fn on_spike(&self, synapses: &mut [Synapse], spikes: &mut Trace, now: f64) {
        for s in synapses {
            let recent = self.ltp.value(&s.input, now);
            s.change(self.params.ltp.amplitude * recent);
        }
        self.ltd.bump(spikes, now);
    }
}

/// Input followed by a spike makes a synapse eligible; a reward signal then
/// strengthens (or, if negative, weakens) it in proportion.
#[derive(Debug, Clone)]
pub struct RewardRule {
    amplitude: f64,
    pairing: Kernel,
    tau_eligibility: f64,
}

impl RewardRule {
    pub fn new(params: &RewardPlasticityParams) -> Self {
        RewardRule {
            amplitude: params.pairing.amplitude,
            pairing: Kernel::new(&params.pairing),
            tau_eligibility: params.tau_eligibility,
        }
    }

    pub fn on_input(&self, s: &mut Synapse, now: f64) {
        self.pairing.bump(&mut s.input, now);
    }

    pub fn on_spike(&self, synapses: &mut [Synapse], now: f64) {
        for s in synapses {
            let added = self.amplitude * self.pairing.value(&s.input, now);
            s.eligibility = (self.eligibility(s, now) + added, now);
        }
    }

    pub fn on_reward(&self, synapses: &mut [Synapse], signal: f64, now: f64) {
        for s in synapses {
            s.change(signal * self.eligibility(s, now));
        }
    }

    fn eligibility(&self, s: &Synapse, now: f64) -> f64 {
        let (value, at) = s.eligibility;
        value * (-(now - at) / self.tau_eligibility).exp()
    }
}

/// Input paired with input to neighbouring synapses, regardless of spikes.
#[derive(Debug, Clone)]
pub struct ApicalRule {
    params: ApicalPlasticityParams,
}

impl ApicalRule {
    pub fn new(params: &ApicalPlasticityParams) -> Self {
        ApicalRule {
            params: params.clone(),
        }
    }

    /// Input arrives at synapse `i` of a dendrite whose synapses are sorted by
    /// position. Both members of each coactive pair change, so the result does
    /// not depend on which came first.
    pub fn on_input(&self, dendrite: &mut [Synapse], i: usize, now: f64) {
        let here = dendrite[i].position;
        let proximity = |s: &Synapse| 1.0 - (s.position - here).abs() / self.params.reach;
        let mut first = i;
        while first > 0 && proximity(&dendrite[first - 1]) > 0.0 {
            first -= 1;
        }
        let mut own = 0.0;
        for (j, s) in dendrite.iter_mut().enumerate().skip(first) {
            let near = proximity(s);
            if near <= 0.0 {
                break;
            }
            if j != i {
                let recent = self.trace(&s.input, now);
                let change = self.params.amplitude * near * recent;
                s.change(change);
                own += change;
            }
        }
        let s = &mut dendrite[i];
        s.change(own);
        s.input = Trace {
            slow: self.trace(&s.input, now) + 1.0,
            fast: 0.0,
            at: now,
        };
    }

    fn trace(&self, t: &Trace, now: f64) -> f64 {
        t.slow * (-(now - t.at) / self.params.tau).exp()
    }
}
