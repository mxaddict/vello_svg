//! Print usvg's view of a parsed SVG — transforms, gradients, etc.
//! Used to verify which transforms usvg pre-composes vs leaves raw.

fn walk(node: &usvg::Node, depth: usize) {
    let pad = "  ".repeat(depth);
    match node {
        usvg::Node::Group(g) => {
            println!("{pad}Group abs={:?} self={:?}", g.abs_transform(), g.transform());
            for c in g.children() {
                walk(c, depth + 1);
            }
        }
        usvg::Node::Path(p) => {
            println!("{pad}Path abs={:?}", p.abs_transform());
            if let Some(fill) = p.fill() {
                match fill.paint() {
                    usvg::Paint::Color(_) => {}
                    usvg::Paint::LinearGradient(gr) => {
                        println!(
                            "{pad}  LinearGradient xform={:?} x1={} y1={} x2={} y2={}",
                            gr.transform(),
                            gr.x1(),
                            gr.y1(),
                            gr.x2(),
                            gr.y2()
                        );
                    }
                    usvg::Paint::RadialGradient(gr) => {
                        println!(
                            "{pad}  RadialGradient xform={:?} cx={} cy={} r={}",
                            gr.transform(),
                            gr.cx(),
                            gr.cy(),
                            gr.r()
                        );
                    }
                    usvg::Paint::Pattern(_) => {}
                }
            }
        }
        _ => {}
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: probe <svg>");
    let data = std::fs::read(&path).unwrap();
    let tree = usvg::Tree::from_data(&data, &usvg::Options::default()).unwrap();
    for c in tree.root().children() {
        walk(c, 0);
    }
}
