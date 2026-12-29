use std::{error::Error, fmt::Write, fs, path::Path};

use dendritic::{coactivity, config::Config, plot, stdp};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [config_path, out_dir] = args.as_slice() else {
        return Err("usage: dendritic <config.toml> <output-dir>".into());
    };
    let text = fs::read_to_string(config_path).map_err(|e| format!("{config_path}: {e}"))?;
    let config = Config::parse(&text).map_err(|e| format!("{config_path}: {e}"))?;

    let points = stdp::run_curve(&config)?;
    let mut csv = String::from("dt_ms,change_pct\n");
    for p in &points {
        writeln!(csv, "{:.3},{:.3}", p.dt_ms, p.change_pct)?;
    }
    let examples = [
        ("Input long before spike", -43.0),
        ("Input just before spike", -8.0),
        ("Input after spike", 14.0),
    ]
    .map(|(label, offset)| (label, offset, stdp::voltage_trace(&config, offset)));
    let svg = plot::stdp_svg(&points, &stdp::reference_curve(), &examples);

    let out = Path::new(out_dir);
    fs::create_dir_all(out)?;
    fs::write(out.join("stdp.csv"), csv)?;
    fs::write(out.join("stdp.svg"), svg)?;

    let intact = coactivity::run_compartments(&config, false);
    let blocked = coactivity::run_compartments(&config, true);
    let mut csv = String::from("spikes,basal_pct,apical_cluster_pct,apical_isolated_pct\n");
    for (name, o) in [("intact", &intact), ("blocked", &blocked)] {
        writeln!(
            csv,
            "{name},{:.3},{:.3},{:.3}",
            o.basal, o.apical_cluster, o.apical_isolated
        )?;
    }
    fs::write(out.join("compartments.csv"), csv)?;

    let separation = coactivity::separation_curve(&config);
    let lag = coactivity::lag_curve(&config);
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
    println!("results in {}", out.display());
    Ok(())
}
