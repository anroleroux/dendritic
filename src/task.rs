//! The world outside the network: a walker on a track, chasing a target.

use serde::Serialize;

use crate::{
    network::Rng,
    network_config::{NetworkConfig, Region, Sense, TaskConfig, Topology},
};

#[derive(Debug, Clone, Serialize)]
pub struct Decision {
    /// When the step was taken, in ms.
    pub at_ms: f64,
    /// Places before the step.
    pub walker: usize,
    pub target: usize,
    /// Spikes in each motor region while sensing.
    pub left_spikes: usize,
    pub right_spikes: usize,
    /// -1 for left, 1 for right, 0 for a tie or the end of the track.
    pub step: i32,
    /// 1 if the step went towards the target, otherwise -1.
    pub reward: f64,
    /// Reward minus what was expected; this is what synapses learn from.
    pub signal: f64,
}

pub struct Task {
    config: TaskConfig,
    dt: f64,
    topology: Topology,
    left: Region,
    right: Region,
    sense_steps: usize,
    period_steps: usize,
    rng: Rng,
    walker: usize,
    target: usize,
    left_spikes: usize,
    right_spikes: usize,
    /// Expected reward when the target is on the left and on the right.
    expected: [f64; 2],
    pub decisions: Vec<Decision>,
}

impl Task {
    /// The config must have been validated, so that the motor regions exist.
    pub fn new(config: &NetworkConfig, task: &TaskConfig) -> Self {
        let dt = config.simulation.dt;
        let region = |name: &str| config.region(name).expect("validated region").clone();
        let sense_steps = (task.sense_time / dt).round() as usize;
        let mut new = Task {
            dt,
            topology: config.topology.clone(),
            left: region(&task.step_left),
            right: region(&task.step_right),
            sense_steps,
            period_steps: sense_steps + (task.pause / dt).round() as usize,
            // A stream of its own, apart from the network's.
            rng: Rng(!config.simulation.seed),
            walker: task.track / 2,
            target: 0,
            left_spikes: 0,
            right_spikes: 0,
            expected: [0.0; 2],
            decisions: Vec::new(),
            config: task.clone(),
        };
        new.place_target();
        new
    }

    fn place_target(&mut self) {
        // Any place but the walker's own, all equally likely.
        let place = (self.rng.unit() * (self.config.track - 1) as f64) as usize;
        self.target = if place >= self.walker {
            place + 1
        } else {
            place
        };
    }

    fn side(&self) -> Sense {
        if self.target < self.walker {
            Sense::TargetLeft
        } else {
            Sense::TargetRight
        }
    }

    /// What the walker senses from `step` until the next event.
    pub fn sensed(&self, step: usize) -> Option<Sense> {
        (step % self.period_steps < self.sense_steps).then(|| self.side())
    }

    /// The next step at which sensing starts or ends.
    pub fn next_event(&self, step: usize) -> usize {
        let phase = step % self.period_steps;
        let end = if phase < self.sense_steps {
            self.sense_steps
        } else {
            self.period_steps
        };
        step - phase + end
    }

    pub fn count(&mut self, spikes: impl Iterator<Item = usize>) {
        for i in spikes {
            self.left_spikes += self.left.contains(i, &self.topology) as usize;
            self.right_spikes += self.right.contains(i, &self.topology) as usize;
        }
    }

    /// Call when the simulation reaches `step`. If sensing just ended the
    /// walker moves, and the reward signal is returned if rewards are on.
    pub fn finish(&mut self, step: usize) -> Option<f64> {
        let phase = step % self.period_steps;
        if phase == 0 {
            // Spikes from the pause do not count towards the next step.
            (self.left_spikes, self.right_spikes) = (0, 0);
        }
        if phase != self.sense_steps {
            return None;
        }
        let wanted = if self.side() == Sense::TargetLeft {
            -1
        } else {
            1
        };
        let choice = (self.right_spikes as i32 - self.left_spikes as i32).signum();
        let reached = self
            .walker
            .saturating_add_signed(choice as isize)
            .min(self.config.track - 1);
        let reward = if choice == wanted { 1.0 } else { -1.0 };
        let expected = &mut self.expected[(wanted > 0) as usize];
        let signal = reward - *expected;
        *expected += self.config.expectation_rate * signal;
        self.decisions.push(Decision {
            at_ms: step as f64 * self.dt,
            walker: self.walker,
            target: self.target,
            left_spikes: self.left_spikes,
            right_spikes: self.right_spikes,
            step: reached as i32 - self.walker as i32,
            reward,
            signal,
        });
        self.walker = reached;
        if self.walker == self.target {
            self.place_target();
        }
        self.config.reward.then_some(signal)
    }
}
