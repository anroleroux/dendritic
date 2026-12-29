use std::{error::Error, fmt::Write, fs, path::Path, time::Instant};

use dendritic::{
    coactivity, config::Config, network::Network, network_config::NetworkConfig, plot, stdp,
};

const USAGE: &str = "usage: dendritic <single|network> <config.toml> <output-dir>";

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [mode, config_path, out_dir] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let text = fs::read_to_string(config_path).map_err(|e| format!("{config_path}: {e}"))?;
    let out = Path::new(out_dir);
    let in_config = |e: String| format!("{config_path}: {e}");
    match mode.as_str() {
        "single" => single(&Config::parse(&text).map_err(in_config)?, out)?,
        "network" => network(&NetworkConfig::parse(&text).map_err(in_config)?, out)?,
        _ => return Err(USAGE.into()),
    }
    println!("results in {}", out.display());
    Ok(())
}

fn network(config: &NetworkConfig, out: &Path) -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    let mut network = Network::new(config);
    let recording = network.run();
    println!(
        "{} neurons, {} synapses, {} s simulated in {:.1} s",
        network.inhibitory.len(),
        recording.synapses,
        recording.duration_s,
        started.elapsed().as_secs_f64()
    );
    let bins_per_part = recording.excitatory_hz.len().div_ceil(8).max(1);
    let mean = |x: &[f32]| x.iter().sum::<f32>() / x.len() as f32;
    for (name, hz) in [
        ("excitatory", &recording.excitatory_hz),
        ("inhibitory", &recording.inhibitory_hz),
    ] {
        let parts: Vec<String> = hz
            .chunks(bins_per_part)
            .map(|c| format!("{:.1}", mean(c)))
            .collect();
        println!("{name} rate over the run (Hz): {}", parts.join(" "));
    }
    if let Some(task) = &recording.task {
        let parts: Vec<String> = task
            .decisions
            .chunks(task.decisions.len().div_ceil(8).max(1))
            .map(|c| {
                let good = c.iter().filter(|d| d.reward > 0.0).count();
                format!("{:.0}", 100.0 * good as f64 / c.len() as f64)
            })
            .collect();
        println!("steps towards the target (%): {}", parts.join(" "));
        for p in &task.pathways {
            let change = p.change.last().copied().unwrap_or_default();
            println!("{} -> {}: {change:+.0}%", p.from, p.to);
        }
    }
    fs::create_dir_all(out)?;
    fs::write(
        out.join("recording.json"),
        serde_json::to_string(&recording)?,
    )?;
    Ok(())
}

fn single(config: &Config, out: &Path) -> Result<(), Box<dyn Error>> {
    let points = stdp::run_curve(config)?;
    let mut csv = String::from("dt_ms,change_pct\n");
    for p in &points {
        writeln!(csv, "{:.3},{:.3}", p.dt_ms, p.change_pct)?;
    }
    let examples = [
        ("Input long before spike", -43.0),
        ("Input just before spike", -8.0),
        ("Input after spike", 14.0),
    ]
    .map(|(label, offset)| (label, offset, stdp::voltage_trace(config, offset)));
    let svg = plot::stdp_svg(&points, &stdp::reference_curve(), &examples);

    fs::create_dir_all(out)?;
    fs::write(out.join("stdp.csv"), csv)?;
    fs::write(out.join("stdp.svg"), svg)?;

    let intact = coactivity::run_compartments(config, false);
    let blocked = coactivity::run_compartments(config, true);
    let mut csv = String::from("spikes,basal_pct,apical_cluster_pct,apical_isolated_pct\n");
    for (name, o) in [("intact", &intact), ("blocked", &blocked)] {
        writeln!(
            csv,
            "{name},{:.3},{:.3},{:.3}",
            o.basal, o.apical_cluster, o.apical_isolated
        )?;
    }
    fs::write(out.join("compartments.csv"), csv)?;

    let separation = coactivity::separation_curve(config);
    let lag = coactivity::lag_curve(config);
    for (file, column, curve) in [
        ("apical_distance.csv", "separation_um", &separation),
        ("apical_timing.csv", "lag_ms", &lag),
    ] {
        let mut csv = format!("{column},change_pct\n");
        for (x, y) in curve {
            writeln!(csv, "{x:.3},{y:.3}")?;
        }
        fs::write(out.join(file), csv)?;
    }
    let svg = plot::compartments_svg(&intact, &blocked, &separation, &lag);
    fs::write(out.join("compartments.svg"), svg)?;
    Ok(())
}
