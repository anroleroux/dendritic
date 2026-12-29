//! Renders the experiment as a standalone SVG.

use std::fmt::Write;

use crate::stdp::Point;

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
        r#"<text x="{x:.1}" y="{y:.1}" text-anchor="{anchor}" fill="{fill}">{body}</text>"#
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
