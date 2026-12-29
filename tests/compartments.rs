use dendritic::{coactivity, config::Config};

fn config() -> Config {
    Config::parse(include_str!("../configs/single_neuron.toml")).unwrap()
}

/// Without postsynaptic spikes basal synapses weaken instead of strengthening,
/// while clustered apical synapses are unaffected. The paper reports the same
/// direction, but basal potentiation there was reduced rather than abolished.
#[test]
fn blocking_spikes_turns_basal_potentiation_into_weakening_but_spares_apical() {
    let c = config();
    let intact = coactivity::run_compartments(&c, false);
    let blocked = coactivity::run_compartments(&c, true);
    assert_eq!(intact.spikes, c.protocol.pairings);
    assert_eq!(blocked.spikes, 0);

    assert!(intact.basal > 30.0, "{intact:?}");
    assert!(blocked.basal < -0.5, "{blocked:?}");
    assert!(intact.apical_cluster > 30.0, "{intact:?}");
    assert!((intact.apical_cluster - blocked.apical_cluster).abs() < 1e-9);
}

/// An apical synapse with no neighbour in reach ignores both the spike and the
/// simultaneous activity further along the dendrite.
#[test]
fn isolated_apical_synapse_does_not_change() {
    let intact = coactivity::run_compartments(&config(), false);
    assert!(intact.apical_isolated.abs() < 1e-9, "{intact:?}");
}

#[test]
fn apical_effect_falls_with_distance_and_stops_at_reach() {
    let c = config();
    let curve = coactivity::separation_curve(&c);
    for pair in curve.windows(2) {
        assert!(pair[1].1 <= pair[0].1, "{pair:?}");
    }
    for (separation, change) in curve {
        assert_eq!(
            change > 1e-9,
            separation < c.apical_plasticity.reach,
            "at {separation} um"
        );
    }
}

#[test]
fn apical_effect_needs_close_timing_but_not_a_particular_order() {
    let c = config();
    let at = |lag| coactivity::run_pair(&c, 5.0, lag);
    assert!((at(10.0) - at(-10.0)).abs() < 1e-6);
    assert!(at(0.0) > at(10.0) && at(10.0) > at(30.0));
    assert!(at(100.0) < 0.02 * at(0.0));
}
