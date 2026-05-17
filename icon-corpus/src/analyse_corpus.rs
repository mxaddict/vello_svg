//! For each SVG in `icon-corpus/svgs/`, parse with usvg and walk the
//! tree counting features that vello_svg either doesn't support or
//! supports only in a degraded form. Predicts likely render failures
//! before we wire up the GPU diff harness.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use serde::Serialize;
use usvg::{Node, Options, Tree};

#[derive(Default, Serialize, Clone)]
struct FeatureCounts {
    groups: u32,
    paths: u32,
    images: u32,
    text_nodes: u32,
    // Clip-paths broken down by complexity.
    clip_path_single_child: u32,
    clip_path_multi_child: u32,
    clip_path_with_nested_groups: u32,
    // Masks (vello_svg: unsupported).
    masks: u32,
    // Filters (vello_svg: unsupported).
    filters: u32,
    // Patterns (vello_svg: unsupported).
    patterns: u32,
    // Group opacity != 1.0 (added in vello_svg #61).
    non_default_opacity: u32,
    // Non-NormalOver blend modes.
    non_normal_blend: u32,
    // Group with non-identity transform AND multi-child clipPath
    // (the exact pattern that triggers the bbox-fallback layer bug).
    group_transform_with_complex_clip: u32,
}

impl FeatureCounts {
    fn likely_fail(&self) -> bool {
        self.clip_path_multi_child > 0
            || self.clip_path_with_nested_groups > 0
            || self.masks > 0
            || self.filters > 0
            || self.patterns > 0
            || self.group_transform_with_complex_clip > 0
    }

    fn fail_reasons(&self) -> Vec<&'static str> {
        let mut r = Vec::new();
        if self.clip_path_multi_child > 0 {
            r.push("multi-child clipPath");
        }
        if self.clip_path_with_nested_groups > 0 {
            r.push("clipPath contains nested groups");
        }
        if self.masks > 0 {
            r.push("mask");
        }
        if self.filters > 0 {
            r.push("filter");
        }
        if self.patterns > 0 {
            r.push("pattern fill");
        }
        if self.group_transform_with_complex_clip > 0 {
            r.push("transformed group with complex clipPath");
        }
        r
    }
}

fn count_features(tree: &Tree, counts: &mut FeatureCounts) {
    walk_group(tree.root(), counts);
}

fn walk_group(g: &usvg::Group, counts: &mut FeatureCounts) {
    counts.groups += 1;
    if !g.filters().is_empty() {
        counts.filters += 1;
    }
    if let Some(mask) = g.mask() {
        counts.masks += 1;
        walk_inner_group(mask.root(), counts);
    }
    if (g.opacity().get() - 1.0).abs() > f32::EPSILON {
        counts.non_default_opacity += 1;
    }
    if !matches!(g.blend_mode(), usvg::BlendMode::Normal) {
        counts.non_normal_blend += 1;
    }
    if let Some(cp) = g.clip_path() {
        let kids: Vec<_> = cp.root().children().iter().collect();
        let child_count = kids.len();
        let has_nested_group = kids.iter().any(|n| matches!(n, Node::Group(_)));
        if child_count <= 1 && !has_nested_group {
            counts.clip_path_single_child += 1;
        } else {
            counts.clip_path_multi_child += 1;
        }
        if has_nested_group {
            counts.clip_path_with_nested_groups += 1;
        }
        let has_xform = g.transform() != usvg::Transform::identity();
        if has_xform && (child_count > 1 || has_nested_group) {
            counts.group_transform_with_complex_clip += 1;
        }
        walk_inner_group(cp.root(), counts);
    }
    for child in g.children() {
        walk(child, counts);
    }
}

fn walk(node: &Node, counts: &mut FeatureCounts) {
    match node {
        Node::Group(g) => walk_group(g, counts),
        Node::Path(_) => counts.paths += 1,
        Node::Image(_) => counts.images += 1,
        Node::Text(_) => counts.text_nodes += 1,
    }
}

/// Recurse without counting the entry-Group itself as a top-level group.
fn walk_inner_group(g: &usvg::Group, counts: &mut FeatureCounts) {
    for child in g.children() {
        walk(child, counts);
    }
}

#[derive(Serialize)]
struct Report {
    name: String,
    path: PathBuf,
    features: FeatureCounts,
    likely_fail: bool,
    fail_reasons: Vec<String>,
}

fn main() -> anyhow::Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let svg_dir = root.join("svgs");
    let mut reports: Vec<Report> = Vec::new();

    for entry in fs::read_dir(&svg_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) != Some("svg") {
            continue;
        }
        let data = match fs::read(&path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skip {}: {e}", path.display());
                continue;
            }
        };
        let tree = match Tree::from_data(&data, &Options::default()) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("usvg parse failed for {}: {e}", path.display());
                continue;
            }
        };
        let mut counts = FeatureCounts::default();
        count_features(&tree, &mut counts);
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let likely_fail = counts.likely_fail();
        let fail_reasons = counts.fail_reasons().iter().map(|s| s.to_string()).collect();
        reports.push(Report {
            name,
            path: path.clone(),
            features: counts,
            likely_fail,
            fail_reasons,
        });
    }

    reports.sort_by_key(|r| (!r.likely_fail, r.name.clone()));

    // Summary table.
    println!(
        "{:30}  {:>3} {:>3} {:>3} {:>3} {:>3} {:>3}  fail_reasons",
        "name", "g", "p", "cps", "cpm", "msk", "flt"
    );
    println!("{}", "-".repeat(100));
    let mut likely = 0;
    let mut totals: BTreeMap<&str, u32> = BTreeMap::new();
    for r in &reports {
        let c = &r.features;
        let marker = if r.likely_fail { "X" } else { " " };
        println!(
            "{} {:28}  {:>3} {:>3} {:>3} {:>3} {:>3} {:>3}  {}",
            marker,
            truncate(&r.name, 28),
            c.groups,
            c.paths,
            c.clip_path_single_child,
            c.clip_path_multi_child,
            c.masks,
            c.filters,
            r.fail_reasons.join(", "),
        );
        if r.likely_fail {
            likely += 1;
        }
        for reason in &r.fail_reasons {
            *totals.entry(reason.as_str()).or_insert(0) += 1;
        }
    }
    println!();
    println!("Total icons:   {}", reports.len());
    println!("Likely fail:   {}", likely);
    println!();
    println!("Failure-reason distribution (icon counts):");
    for (k, v) in &totals {
        println!("  {:40} {:>3}", k, v);
    }

    fs::write(
        root.join("analysis.json"),
        serde_json::to_string_pretty(&reports)?,
    )?;
    println!("\nDetail -> {}", root.join("analysis.json").display());
    Ok(())
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n - 1).chain(['…']).collect()
    }
}
