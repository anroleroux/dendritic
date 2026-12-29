//! Renders the experiments as standalone SVGs.

use std::fmt::Write;

use crate::{coactivity::Outcome, stdp::Point};

const INK: &str = "#191919";
const MUTED: &str = "#666666";
const GRID: &str = "#e7e7e7";
const AXIS: &str = "#c2c2c2";
const MODEL: &str = "#257de0";
const TARGET: &str = "#f47230";

const W: f64 = 760.0;
const H: f64 = 640.0;
const LEFT: f64 = 70.0;
const RIGHT: f64 = 730.0;

fn scale(v: f64, from: (f64, f64), to: (f64, f64)) -> f64 {
    to.0 + (v - from.0) / (from.1 - from.0) * (to.1 - to.0)
}

fn path(points: impl Iterator<Item = (f64, f64)>) -> String {
    points.fold(String::new(), |mut d, (x, y)| {
        let _ = write!(d, "{}{x:.1} {y:.1}", if d.is_empty() { "M" } else { "L" });
        d
    })
}

fn text(s: &mut String, x: f64, y: f64, anchor: &str, fill: &str, body: &str) {
    let _ = writeln!(
        s,
        r##"<text x="{x:.1}" y="{y:.1}" text-anchor="{anchor}" fill="{fill}" stroke="#ffffff" stroke-width="4" paint-order="stroke">{body}</text>"##
    );
}

fn line(s: &mut String, a: (f64, f64), b: (f64, f64), stroke: &str) {
    let _ = writeln!(
        s,
        r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{stroke}"/>"#,
        a.0, a.1, b.0, b.1
    );
}

/// Label, input time relative to the pulse, and soma potential as (time, mV).
pub type Example<'a> = (&'a str, f64, Vec<(f64, f64)>);

/// `examples` are drawn as small multiples above the curve.
pub fn stdp_svg(points: &[Point], reference: &[(f64, f64)], examples: &[Example]) -> String {
    let mut s = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui, sans-serif" font-size="12">
<rect width="{W}" height="{H}" fill="#ffffff"/>
"##
    );
    let _ = writeln!(
        s,
        r#"<text x="{LEFT}" y="30" fill="{INK}" font-size="17" font-weight="600">Simulated spike-timing-dependent plasticity</text>"#
    );

    // Example soma traces.
    let width = (RIGHT - LEFT - 40.0) / examples.len() as f64;
    let (window, volts) = ((-60.0, 40.0), (-75.0, 25.0));
    for (i, (label, offset, trace)) in examples.iter().enumerate() {
        let x0 = LEFT + i as f64 * (width + 20.0);
        let xs = (x0, x0 + width);
        text(&mut s, x0, 58.0, "start", INK, label);
        let x_in = scale(*offset, window, xs);
        line(&mut s, (x_in, 70.0), (x_in, 160.0), TARGET);
        text(&mut s, x_in, 174.0, "middle", MUTED, "input");
        let d = path(
            trace
                .iter()
                .filter(|(t, _)| (window.0..=window.1).contains(t))
                .map(|&(t, v)| (scale(t, window, xs), scale(v, volts, (160.0, 70.0)))),
        );
        let _ = writeln!(
            s,
            r#"<path d="{d}" fill="none" stroke="{INK}" stroke-width="1.5"/>"#
        );
    }

    // Main chart.
    let (xr, yr) = ((-100.0, 100.0), (-60.0, 60.0));
    let (top, bottom) = (240.0, 580.0);
    let px = |x: f64| scale(x, xr, (LEFT, RIGHT));
    let py = |y: f64| scale(y, yr, (bottom, top));
    for i in 0..=6 {
        let y = -60.0 + 20.0 * i as f64;
        let stroke = if y == 0.0 { AXIS } else { GRID };
        line(&mut s, (LEFT, py(y)), (RIGHT, py(y)), stroke);
        text(
            &mut s,
            LEFT - 8.0,
            py(y) + 4.0,
            "end",
            MUTED,
            &format!("{y}%"),
        );
    }
    line(&mut s, (px(0.0), top), (px(0.0), bottom), AXIS);
    for i in 0..=10 {
        let x = -100.0 + 20.0 * i as f64;
        text(
            &mut s,
            px(x),
            bottom + 18.0,
            "middle",
            MUTED,
            &format!("{x}"),
        );
    }
    text(
        &mut s,
        (LEFT + RIGHT) / 2.0,
        bottom + 42.0,
        "middle",
        MUTED,
        "Input time minus spike time (ms)",
    );
    text(
        &mut s,
        LEFT,
        top - 14.0,
        "start",
        MUTED,
        "Change in EPSC amplitude",
    );

    let d = path(points.iter().map(|p| (px(p.dt_ms), py(p.change_pct))));
    let _ = writeln!(
        s,
        r#"<path d="{d}" fill="none" stroke="{MODEL}" stroke-width="2" stroke-linejoin="round"/>"#
    );
    for &(x, y) in reference {
        let _ = writeln!(
            s,
            r##"<circle cx="{:.1}" cy="{:.1}" r="4.5" fill="{TARGET}" stroke="#ffffff" stroke-width="2"><title>{x} ms: {y}%</title></circle>"##,
            px(x),
            py(y)
        );
    }

    // Legend.
    let _ = writeln!(
        s,
        r#"<path d="M520 262h22" stroke="{MODEL}" stroke-width="2"/>"#
    );
    text(&mut s, 550.0, 266.0, "start", INK, "Simulation");
    let _ = writeln!(s, r#"<circle cx="531" cy="282" r="4.5" fill="{TARGET}"/>"#);
    text(
        &mut s,
        550.0,
        286.0,
        "start",
        INK,
        "Target curve (read from figure)",
    );
    s.push_str("</svg>\n");
    s
}

/// Two outcomes side by side, then the distance and timing windows.
pub fn compartments_svg(
    intact: &Outcome,
    blocked: &Outcome,
    separation: &[(f64, f64)],
    lag: &[(f64, f64)],
) -> String {
    let mut s = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui, sans-serif" font-size="12">
<rect width="{W}" height="{H}" fill="#ffffff"/>
<text x="{LEFT}" y="30" fill="{INK}" font-size="17" font-weight="600">One neuron, two learning rules</text>
"##
    );

    // Bars: which synapses strengthen, with and without spikes.
    let (top, bottom) = (90.0, 300.0);
    let py = |y: f64| scale(y, (-20.0, 60.0), (bottom, top));
    text(
        &mut s,
        LEFT,
        62.0,
        "start",
        MUTED,
        "Change in EPSC amplitude",
    );
    for y in [-20.0, 0.0, 20.0, 40.0, 60.0] {
        line(
            &mut s,
            (LEFT, py(y)),
            (RIGHT, py(y)),
            if y == 0.0 { AXIS } else { GRID },
        );
        text(
            &mut s,
            LEFT - 8.0,
            py(y) + 4.0,
            "end",
            MUTED,
            &format!("{y}%"),
        );
    }
    let groups = [
        ("Basal synapse", intact.basal, blocked.basal),
        (
            "Apical, clustered",
            intact.apical_cluster,
            blocked.apical_cluster,
        ),
        (
            "Apical, isolated",
            intact.apical_isolated,
            blocked.apical_isolated,
        ),
    ];
    let group_width = (RIGHT - LEFT) / groups.len() as f64;
    for (i, (label, with, without)) in groups.into_iter().enumerate() {
        let centre = LEFT + (i as f64 + 0.5) * group_width;
        for (x, value, fill) in [
            (centre - 45.0, with, MODEL),
            (centre + 1.0, without, TARGET),
        ] {
            // Rounded at the data end, square at the zero line.
            let (zero, end) = (py(0.0), py(value));
            let r = (end - zero).abs().min(4.0).copysign(end - zero);
            if r != 0.0 {
                let (edge, rx) = (end - r, r.abs());
                let _ = writeln!(
                    s,
                    r#"<path d="M{x:.1} {zero:.1}V{edge:.1}q0 {r:.1} {rx:.1} {r:.1}H{:.1}q{rx:.1} 0 {rx:.1} {:.1}V{zero:.1}z" fill="{fill}"/>"#,
                    x + 44.0 - rx,
                    -r
                );
            }
            let label_y = if value < 0.0 { end + 16.0 } else { end - 6.0 };
            // Adding zero turns a rounded -0 into 0.
            let rounded = value.round() + 0.0;
            text(
                &mut s,
                x + 22.0,
                label_y,
                "middle",
                INK,
                &format!("{rounded}%"),
            );
        }
        text(&mut s, centre, bottom + 20.0, "middle", INK, label);
    }
    for (x, fill, label) in [
        (500.0, MODEL, "Spikes intact"),
        (615.0, TARGET, "Spikes blocked"),
    ] {
        let _ = writeln!(
            s,
            r#"<rect x="{x}" y="52" width="12" height="12" rx="2" fill="{fill}"/>"#
        );
        text(&mut s, x + 18.0, 62.0, "start", INK, label);
    }

    // Windows of the apical rule, sharing one y scale.
    let peak = separation
        .iter()
        .chain(lag)
        .fold(0.0, |m: f64, p| m.max(p.1));
    let y_max = (peak / 10.0).ceil().max(1.0) * 10.0;
    let (top, bottom) = (410.0, 580.0);
    let py = |y: f64| scale(y, (0.0, y_max), (bottom, top));
    let panels = [
        (
            "Apical pair: effect of distance",
            "Distance between synapses (µm)",
            separation,
            LEFT,
        ),
        (
            "Apical pair: effect of timing",
            "Delay between inputs (ms)",
            lag,
            LEFT + 350.0,
        ),
    ];
    for (title, axis, points, x0) in panels {
        let xs = (x0, x0 + 310.0);
        let range = (points[0].0, points[points.len() - 1].0);
        text(&mut s, x0, 388.0, "start", INK, title);
        for i in 0..=2 {
            let y = y_max * i as f64 / 2.0;
            line(
                &mut s,
                (xs.0, py(y)),
                (xs.1, py(y)),
                if i == 0 { AXIS } else { GRID },
            );
            if x0 == LEFT {
                text(
                    &mut s,
                    x0 - 8.0,
                    py(y) + 4.0,
                    "end",
                    MUTED,
                    &format!("{y:.0}%"),
                );
            }
        }
        for i in 0..=4 {
            let x = range.0 + (range.1 - range.0) * i as f64 / 4.0;
            text(
                &mut s,
                scale(x, range, xs),
                bottom + 18.0,
                "middle",
                MUTED,
                &format!("{x:.0}"),
            );
        }
        text(
            &mut s,
            (xs.0 + xs.1) / 2.0,
            bottom + 42.0,
            "middle",
            MUTED,
            axis,
        );
        let d = path(points.iter().map(|&(x, y)| (scale(x, range, xs), py(y))));
        let _ = writeln!(
            s,
            r#"<path d="{d}" fill="none" stroke="{MODEL}" stroke-width="2" stroke-linejoin="round"/>"#
        );
    }
    s.push_str("</svg>\n");
    s
}
