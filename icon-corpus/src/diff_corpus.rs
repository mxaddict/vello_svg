//! Render each corpus SVG twice — once via vello_svg (GPU, headless) and
//! once via resvg (CPU, reference) — at the same size and stitch them
//! side-by-side into `outputs/<name>.png` for visual inspection.
//!
//! Also computes a per-icon mean absolute pixel difference and writes
//! `diff_report.json` sorted by divergence so the worst offenders rise
//! to the top.

use std::{fs, num::NonZeroUsize, path::Path, sync::Arc};

use anyhow::{Result, anyhow, bail};
use serde::Serialize;
use vello::{
    AaConfig, RendererOptions, Scene,
    kurbo::Affine,
    peniko::{Color, color::palette},
    util::{RenderContext, block_on_wgpu},
    wgpu::{
        self, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Extent3d,
        TexelCopyBufferInfo, TextureDescriptor, TextureFormat, TextureUsages,
    },
};

const SIZE: u32 = 1024;

struct VelloEngine {
    context: RenderContext,
    device_id: usize,
}

impl VelloEngine {
    async fn new() -> Result<Self> {
        let mut context = RenderContext::new();
        let device_id = context
            .device(None)
            .await
            .ok_or_else(|| anyhow!("no compatible wgpu device"))?;
        Ok(Self { context, device_id })
    }

    async fn render(&mut self, scene: &Scene) -> Result<Vec<u8>> {
        let dev = &mut self.context.devices[self.device_id];
        let device = &dev.device;
        let queue = &dev.queue;
        let mut renderer = vello::Renderer::new(
            device,
            RendererOptions {
                use_cpu: false,
                num_init_threads: NonZeroUsize::new(1),
                antialiasing_support: std::iter::once(AaConfig::Area).collect(),
                pipeline_cache: None,
            },
        )
        .or_else(|_| bail!("renderer init failed"))?;

        let params = vello::RenderParams {
            base_color: palette::css::TRANSPARENT,
            width: SIZE,
            height: SIZE,
            antialiasing_method: AaConfig::Area,
        };
        let extent = Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        };
        let target = device.create_texture(&TextureDescriptor {
            label: Some("target"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        renderer
            .render_to_texture(device, queue, scene, &view, &params)
            .or_else(|_| bail!("render_to_texture failed"))?;

        let padded = (SIZE * 4).next_multiple_of(256);
        let buf = device.create_buffer(&BufferDescriptor {
            label: Some("readback"),
            size: padded as u64 * SIZE as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        enc.copy_texture_to_buffer(
            target.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: None,
                },
            },
            extent,
        );
        queue.submit([enc.finish()]);

        let slice = buf.slice(..);
        let (tx, rx) = futures_intrusive::channel::shared::oneshot_channel();
        slice.map_async(wgpu::MapMode::Read, move |v| tx.send(v).unwrap());
        if let Some(r) = block_on_wgpu(device, rx.receive()) {
            r?;
        } else {
            bail!("readback channel closed");
        }
        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity((SIZE * SIZE * 4) as usize);
        for row in 0..SIZE {
            let s = (row * padded) as usize;
            out.extend_from_slice(&data[s..s + (SIZE * 4) as usize]);
        }
        Ok(out)
    }
}

fn render_resvg(svg_path: &Path) -> Result<Vec<u8>> {
    let data = fs::read(svg_path)?;
    let tree = resvg::usvg::Tree::from_data(&data, &resvg::usvg::Options::default())?;
    let sz = tree.size();
    let scale = SIZE as f32 / sz.width().max(sz.height());
    let mut pixmap = resvg::tiny_skia::Pixmap::new(SIZE, SIZE)
        .ok_or_else(|| anyhow!("pixmap alloc"))?;
    let xform = resvg::tiny_skia::Transform::from_scale(scale, scale);
    resvg::render(&tree, xform, &mut pixmap.as_mut());
    Ok(pixmap.data().to_vec())
}

fn render_vello(engine: &mut VelloEngine, svg_path: &Path) -> Result<Vec<u8>> {
    let data = fs::read(svg_path)?;
    let tree = usvg::Tree::from_data(&data, &usvg::Options::default())?;
    let mut scene = Scene::new();
    let sz = tree.size();
    let scale = SIZE as f32 / sz.width().max(sz.height());
    let xform = Affine::scale(scale as f64);
    let inner = vello_svg::render_tree(&tree);
    scene.append(&inner, Some(xform));
    pollster::block_on(engine.render(scene_ref(&scene)))
}

fn scene_ref(s: &Scene) -> &Scene {
    s
}

fn write_png(path: &Path, pixels: &[u8], width: u32, height: u32) -> Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    let f = fs::File::create(path)?;
    let mut enc = png::Encoder::new(f, width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header()?;
    w.write_image_data(pixels)?;
    Ok(())
}

fn stitch_side_by_side(left: &[u8], right: &[u8]) -> Vec<u8> {
    // Two SIZE×SIZE RGBA into one (2*SIZE)×SIZE RGBA, left | right.
    let mut out = vec![0u8; (SIZE * 2 * SIZE * 4) as usize];
    for y in 0..SIZE {
        let lrow = &left[(y * SIZE * 4) as usize..((y + 1) * SIZE * 4) as usize];
        let rrow = &right[(y * SIZE * 4) as usize..((y + 1) * SIZE * 4) as usize];
        let drow_start = (y * SIZE * 2 * 4) as usize;
        out[drow_start..drow_start + (SIZE * 4) as usize].copy_from_slice(lrow);
        out[drow_start + (SIZE * 4) as usize..drow_start + (SIZE * 8) as usize]
            .copy_from_slice(rrow);
    }
    out
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let sum: u64 = a.iter().zip(b.iter()).map(|(x, y)| x.abs_diff(*y) as u64).sum();
    sum as f64 / n as f64
}

fn fraction_transparent(rgba: &[u8]) -> f64 {
    let mut t = 0usize;
    let n = rgba.len() / 4;
    for px in rgba.chunks_exact(4) {
        if px[3] < 8 {
            t += 1;
        }
    }
    t as f64 / n as f64
}

#[derive(Serialize)]
struct DiffRow {
    name: String,
    mean_abs_diff: f64,
    vello_transparent_frac: f64,
    resvg_transparent_frac: f64,
    vello_failure: Option<String>,
}

fn main() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let svg_dir = root.join("svgs");
    let out_dir = root.join("outputs");
    fs::create_dir_all(&out_dir)?;

    let mut engine = pollster::block_on(VelloEngine::new())?;

    let mut rows: Vec<DiffRow> = Vec::new();
    let mut svgs: Vec<_> = fs::read_dir(&svg_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("svg"))
        .collect();
    svgs.sort();

    for path in svgs {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let resvg_px = match render_resvg(&path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("resvg fail {name}: {e}");
                continue;
            }
        };
        let vello_px = match render_vello(&mut engine, &path) {
            Ok(p) => p,
            Err(e) => {
                rows.push(DiffRow {
                    name: name.clone(),
                    mean_abs_diff: f64::INFINITY,
                    vello_transparent_frac: 1.0,
                    resvg_transparent_frac: fraction_transparent(&resvg_px),
                    vello_failure: Some(e.to_string()),
                });
                eprintln!("vello fail {name}: {e}");
                continue;
            }
        };
        let mad = mean_abs_diff(&vello_px, &resvg_px);
        let v_t = fraction_transparent(&vello_px);
        let r_t = fraction_transparent(&resvg_px);
        rows.push(DiffRow {
            name: name.clone(),
            mean_abs_diff: mad,
            vello_transparent_frac: v_t,
            resvg_transparent_frac: r_t,
            vello_failure: None,
        });

        // Side-by-side: vello | resvg.
        let stitched = stitch_side_by_side(&vello_px, &resvg_px);
        write_png(&out_dir.join(format!("{name}.png")), &stitched, SIZE * 2, SIZE)?;
    }

    // Sort worst-first.
    rows.sort_by(|a, b| b.mean_abs_diff.partial_cmp(&a.mean_abs_diff).unwrap());

    println!("{:30} {:>10} {:>8} {:>8}", "name", "mean_diff", "v_trans", "r_trans");
    println!("{}", "-".repeat(70));
    for r in &rows {
        println!(
            "{:30} {:>10.2} {:>8.2} {:>8.2}{}",
            truncate(&r.name, 30),
            r.mean_abs_diff,
            r.vello_transparent_frac,
            r.resvg_transparent_frac,
            r.vello_failure
                .as_deref()
                .map(|e| format!("  ERR: {e}"))
                .unwrap_or_default(),
        );
    }

    fs::write(
        root.join("diff_report.json"),
        serde_json::to_string_pretty(&rows)?,
    )?;
    println!(
        "\nSide-by-side PNGs -> {}\nReport -> {}",
        out_dir.display(),
        root.join("diff_report.json").display()
    );
    Ok(())
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n - 1).chain(['…']).collect()
    }
}
