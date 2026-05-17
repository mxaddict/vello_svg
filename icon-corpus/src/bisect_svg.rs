//! Bisector — for a single SVG, generate variants by removing one
//! top-level child at a time, render each via vello_svg and resvg,
//! and report which child(ren) account for the divergence.
//!
//! Usage:
//!   cargo run -p icon-corpus --bin bisect-svg --release -- <svg-path>

use std::{env, fs, num::NonZeroUsize, path::Path};

use anyhow::{Result, anyhow, bail};
use vello::{
    AaConfig, RendererOptions, Scene,
    kurbo::Affine,
    peniko::color::palette,
    util::{RenderContext, block_on_wgpu},
    wgpu::{
        self, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Extent3d,
        TexelCopyBufferInfo, TextureDescriptor, TextureFormat, TextureUsages,
    },
};

const SIZE: u32 = 64;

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
            .ok_or_else(|| anyhow!("no wgpu device"))?;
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
        .or_else(|_| bail!("renderer init"))?;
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
            label: Some("t"),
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
            .or_else(|_| bail!("render"))?;
        let padded = (SIZE * 4).next_multiple_of(256);
        let buf = device.create_buffer(&BufferDescriptor {
            label: None,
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
        block_on_wgpu(device, rx.receive()).ok_or_else(|| anyhow!("rx closed"))??;
        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity((SIZE * SIZE * 4) as usize);
        for row in 0..SIZE {
            let s = (row * padded) as usize;
            out.extend_from_slice(&data[s..s + (SIZE * 4) as usize]);
        }
        Ok(out)
    }
}

fn render_resvg(data: &[u8]) -> Result<Vec<u8>> {
    let tree = usvg::Tree::from_data(data, &usvg::Options::default())?;
    let sz = tree.size();
    let scale = SIZE as f32 / sz.width().max(sz.height());
    let mut pixmap =
        tiny_skia::Pixmap::new(SIZE, SIZE).ok_or_else(|| anyhow!("pixmap alloc"))?;
    let xform = tiny_skia::Transform::from_scale(scale, scale);
    resvg::render(&tree, xform, &mut pixmap.as_mut());
    Ok(pixmap.data().to_vec())
}

fn render_vello(engine: &mut VelloEngine, data: &[u8]) -> Result<Vec<u8>> {
    let tree = usvg::Tree::from_data(data, &usvg::Options::default())?;
    let mut scene = Scene::new();
    let sz = tree.size();
    let scale = SIZE as f32 / sz.width().max(sz.height());
    let inner = vello_svg::render_tree(&tree);
    scene.append(&inner, Some(Affine::scale(scale as f64)));
    pollster::block_on(engine.render(&scene))
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    let n = a.len().min(b.len()).max(1);
    let s: u64 = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y) as u64).sum();
    s as f64 / n as f64
}

/// Naive top-level child stripper. Counts <path|rect|circle|ellipse|polyline|
/// polygon|line|g> children of <svg>. For each, produces a variant with
/// THAT child removed, returning (label, modified-bytes).
fn variants_remove_one(svg: &str) -> Vec<(String, String)> {
    // Find the depth-1 child element ranges inside <svg>. Very simple
    // scanner that respects basic XML — no CDATA / processing-instr. Good
    // enough for hand-authored icon files.
    let bytes = svg.as_bytes();
    let mut idx = 0;
    // Find the end of the opening <svg ...> tag.
    let svg_open_end = match memmem(bytes, b"<svg") {
        Some(s) => {
            let after = &bytes[s..];
            after
                .iter()
                .position(|&b| b == b'>')
                .map(|o| s + o + 1)
                .unwrap_or(0)
        }
        None => 0,
    };
    idx = svg_open_end;

    // Locate </svg>.
    let svg_close = memmem(bytes, b"</svg>").unwrap_or(bytes.len());

    // Collect ranges of depth-1 elements.
    let mut depth: i32 = 0;
    let mut ranges: Vec<(usize, usize, String)> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_name: String = String::new();

    while idx < svg_close {
        if bytes[idx] == b'<' {
            // Skip comments and PIs.
            if bytes[idx..].starts_with(b"<!--") {
                if let Some(end) = memmem(&bytes[idx..], b"-->") {
                    idx += end + 3;
                    continue;
                }
            }
            if bytes[idx..].starts_with(b"</") {
                // Closing tag.
                let end = bytes[idx..]
                    .iter()
                    .position(|&b| b == b'>')
                    .map(|o| idx + o + 1)
                    .unwrap_or(bytes.len());
                if depth == 1 {
                    if let Some(s) = cur_start.take() {
                        ranges.push((s, end, cur_name.clone()));
                        cur_name.clear();
                    }
                }
                depth -= 1;
                idx = end;
                continue;
            }
            // Opening tag.
            let tag_end = bytes[idx..]
                .iter()
                .position(|&b| b == b'>')
                .map(|o| idx + o + 1)
                .unwrap_or(bytes.len());
            let self_closing = bytes[tag_end.saturating_sub(2)] == b'/';
            // Extract element name.
            let mut p = idx + 1;
            let name_start = p;
            while p < tag_end && !bytes[p].is_ascii_whitespace() && bytes[p] != b'>' && bytes[p] != b'/' {
                p += 1;
            }
            let name = String::from_utf8_lossy(&bytes[name_start..p]).to_string();
            depth += 1;
            if depth == 1 {
                cur_start = Some(idx);
                cur_name = name.clone();
                if self_closing {
                    ranges.push((idx, tag_end, name.clone()));
                    cur_start = None;
                    cur_name.clear();
                    depth -= 1;
                }
            } else if depth > 1 && self_closing {
                depth -= 1;
            }
            idx = tag_end;
            continue;
        }
        idx += 1;
    }

    // Build variants: original SVG with each range deleted.
    ranges
        .into_iter()
        .enumerate()
        .map(|(i, (s, e, name))| {
            let mut buf = String::with_capacity(svg.len());
            buf.push_str(&svg[..s]);
            buf.push_str(&svg[e..]);
            (format!("drop_{i}_{name}"), buf)
        })
        .collect()
}

fn memmem(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
}

fn main() -> Result<()> {
    let svg_path: String = env::args().nth(1).ok_or_else(|| anyhow!("usage: bisect-svg <path>"))?;
    let svg_path = Path::new(&svg_path);
    let svg = fs::read_to_string(svg_path)?;
    let mut engine = pollster::block_on(VelloEngine::new())?;

    let base_v = render_vello(&mut engine, svg.as_bytes())?;
    let base_r = render_resvg(svg.as_bytes())?;
    let base_mad = mean_abs_diff(&base_v, &base_r);
    println!("baseline mad: {base_mad:.2}\n");

    let variants = variants_remove_one(&svg);
    println!("{} top-level children\n", variants.len());

    let mut results: Vec<(String, f64, f64)> = Vec::new();
    for (label, body) in &variants {
        let v = render_vello(&mut engine, body.as_bytes())?;
        let r = render_resvg(body.as_bytes())?;
        let mad = mean_abs_diff(&v, &r);
        let delta = base_mad - mad;
        results.push((label.clone(), mad, delta));
    }
    results.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());

    println!("{:30}  {:>8}  {:>8}", "variant", "mad", "Δmad");
    println!("{}", "-".repeat(54));
    for (lbl, mad, delta) in &results {
        println!("{:30}  {:>8.2}  {:>+8.2}", lbl, mad, delta);
    }
    println!("\nHigher Δmad = removing this child removed more divergence = closer to bug source.");
    Ok(())
}
