//! Three-compartment neuron: an adaptive exponential soma coupled to a passive
//! basal and a passive apical dendrite.
//!
//! C_s dV_s/dt = -g_L(V_s-E_L) + g_L D exp((V_s-V_T)/D) - w + g_b(V_b-V_s) + g_a(V_a-V_s) + I_s
//! C_d dV_d/dt = -g_L(V_d-E_L) + g_d(V_s-V_d) + I_d          for d in {basal, apical}
//! tau_w dw/dt = a(V_s-E_L) - w                              w += b on each spike

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SomaParams {
    pub capacitance: f64,
    pub g_leak: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DendriteParams {
    pub capacitance: f64,
    pub g_leak: f64,
    /// Coupling conductance to the soma.
    pub g_soma: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeuronParams {
    pub e_leak: f64,
    pub soma: SomaParams,
    pub basal: DendriteParams,
    pub apical: DendriteParams,
    pub v_threshold: f64,
    pub slope_factor: f64,
    pub v_detect: f64,
    pub v_peak: f64,
    pub v_reset: f64,
    pub spike_width: f64,
    pub refractory: f64,
    pub adapt_g: f64,
    pub adapt_jump: f64,
    pub tau_adapt: f64,
}

/// Current injected into each compartment, in pA.
#[derive(Debug, Clone, Copy, Default)]
pub struct Input {
    pub soma: f64,
    pub basal: f64,
    pub apical: f64,
}

#[derive(Debug, Clone)]
pub struct Neuron {
    pub v_soma: f64,
    pub v_basal: f64,
    pub v_apical: f64,
    pub adaptation: f64,
    /// Time since the last spike; infinite if it never fired.
    since_spike: f64,
}

impl NeuronParams {
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("soma.capacitance", self.soma.capacitance),
            ("basal.capacitance", self.basal.capacitance),
            ("apical.capacitance", self.apical.capacitance),
            ("slope_factor", self.slope_factor),
            ("tau_adapt", self.tau_adapt),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(format!("neuron.{name} must be positive, got {value}"));
            }
        }
        if self.refractory < self.spike_width {
            return Err("neuron.refractory must be at least neuron.spike_width".into());
        }
        Ok(())
    }

    /// The same membrane with its spike mechanism removed.
    pub fn without_spikes(&self) -> Self {
        NeuronParams {
            v_threshold: f64::INFINITY,
            v_detect: f64::INFINITY,
            ..self.clone()
        }
    }
}

impl Neuron {
    pub fn at_rest(p: &NeuronParams) -> Self {
        Neuron {
            v_soma: p.e_leak,
            v_basal: p.e_leak,
            v_apical: p.e_leak,
            adaptation: 0.0,
            since_spike: f64::INFINITY,
        }
    }

    /// Advance by `dt` (forward Euler). Returns true if the soma fired.
    pub fn step(&mut self, p: &NeuronParams, input: Input, dt: f64) -> bool {
        let v = self.v_soma;
        self.step_dendrites(p, input, dt);
        self.adaptation += dt * (p.adapt_g * (v - p.e_leak) - self.adaptation) / p.tau_adapt;

        self.since_spike += dt;
        // Half a step of slack keeps the phase lengths independent of rounding.
        if self.since_spike < p.refractory - 0.5 * dt {
            let peak = self.since_spike < p.spike_width - 0.5 * dt;
            self.v_soma = if peak { p.v_peak } else { p.v_reset };
            return false;
        }

        let spike_current =
            p.soma.g_leak * p.slope_factor * ((v - p.v_threshold) / p.slope_factor).exp();
        let current = -p.soma.g_leak * (v - p.e_leak) + spike_current - self.adaptation
            + p.basal.g_soma * (self.v_basal - v)
            + p.apical.g_soma * (self.v_apical - v)
            + input.soma;
        self.v_soma = v + dt * current / p.soma.capacitance;

        if self.v_soma >= p.v_detect {
            self.v_soma = p.v_peak;
            self.adaptation += p.adapt_jump;
            self.since_spike = 0.0;
            return true;
        }
        false
    }

    /// Advance the dendrites only, leaving the soma where it is (voltage clamp).
    pub fn step_dendrites(&mut self, p: &NeuronParams, input: Input, dt: f64) {
        let v_soma = self.v_soma;
        let advance = |v: f64, d: &DendriteParams, i: f64| {
            v + dt * (-d.g_leak * (v - p.e_leak) + d.g_soma * (v_soma - v) + i) / d.capacitance
        };
        self.v_basal = advance(self.v_basal, &p.basal, input.basal);
        self.v_apical = advance(self.v_apical, &p.apical, input.apical);
    }
}
