//! Walk installed .desktop files, resolve each Icon= to an SVG path via
//! freedesktop-icons, and copy unique SVGs into `icon-corpus/svgs/`.
//!
//! Writes a `manifest.json` mapping icon-name -> source-path so we can
//! re-run analysis without re-resolving.

use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

use serde::Serialize;

#[derive(Serialize)]
struct Entry {
    name: String,
    source: PathBuf,
    bytes: u64,
}

fn desktop_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![PathBuf::from("/usr/share/applications")];
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        dirs.push(home.join(".local/share/applications"));
        dirs.push(home.join(".local/share/flatpak/exports/share/applications"));
    }
    dirs.push(PathBuf::from(
        "/var/lib/flatpak/exports/share/applications",
    ));
    dirs.into_iter().filter(|p| p.is_dir()).collect()
}

fn extract_icon_names() -> Vec<String> {
    let mut names = Vec::new();
    for dir in desktop_dirs() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("desktop") {
                continue;
            }
            let Ok(file) = fs::File::open(&path) else {
                continue;
            };
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                if let Some(val) = line.strip_prefix("Icon=") {
                    let v = val.trim();
                    if !v.is_empty() {
                        names.push(v.to_string());
                    }
                    break;
                }
            }
        }
    }
    names.sort();
    names.dedup();
    names
}

fn resolve_svg(name: &str) -> Option<PathBuf> {
    // Absolute path with .svg extension passes through.
    if name.starts_with('/') {
        let p = PathBuf::from(name);
        if p.extension().and_then(|s| s.to_str()) == Some("svg") && p.exists() {
            return Some(p);
        }
        return None;
    }
    // Try default theme + a few common ones at scalable sizes.
    let themes = ["Adwaita", "Papirus", "breeze", "hicolor"];
    let try_lookup = |theme: Option<&str>| -> Option<PathBuf> {
        let mut q = freedesktop_icons::lookup(name).with_size(48).with_scale(1);
        if let Some(t) = theme {
            q = q.with_theme(t);
        }
        q.find().filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("svg")
        })
    };
    if let Some(p) = try_lookup(None) {
        return Some(p);
    }
    themes.iter().find_map(|t| try_lookup(Some(t)))
}

fn main() -> std::io::Result<()> {
    let out_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("svgs");
    fs::create_dir_all(&out_root)?;

    let names = extract_icon_names();
    println!("found {} icon names", names.len());

    let mut manifest: BTreeMap<String, Entry> = BTreeMap::new();
    let mut svg_count = 0;
    let mut miss_count = 0;
    let mut non_svg = 0;

    for name in names {
        match resolve_svg(&name) {
            Some(src) => {
                // Sanitise name for filename use.
                let safe = name.replace(['/', ' '], "_");
                let dest = out_root.join(format!("{safe}.svg"));
                fs::copy(&src, &dest)?;
                let bytes = fs::metadata(&dest)?.len();
                manifest.insert(
                    name.clone(),
                    Entry {
                        name: name.clone(),
                        source: src,
                        bytes,
                    },
                );
                svg_count += 1;
            }
            None => {
                // Was it resolvable as a non-svg (png) we're skipping?
                if !name.starts_with('/')
                    && freedesktop_icons::lookup(&name).with_size(48).find().is_some()
                {
                    non_svg += 1;
                } else {
                    miss_count += 1;
                }
            }
        }
    }

    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )?;

    println!(
        "copied {svg_count} SVGs, skipped {non_svg} non-svg hits, {miss_count} unresolved"
    );
    println!("manifest -> {}", manifest_path.display());
    Ok(())
}
