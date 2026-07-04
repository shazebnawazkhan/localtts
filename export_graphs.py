r"""
Export each Chatterbox ONNX model to a standalone, scrollable & zoomable HTML graph.

For every `.onnx` file under `models/`, this builds a Graphviz DOT of the operator
graph (via onnx's built-in net_drawer -- no system Graphviz binary required, since we
only serialize DOT text) and embeds it in an HTML page that renders it in the browser
with viz.js (Graphviz compiled to WebAssembly) and pans/zooms via svg-pan-zoom.

Output: ./graphs/<model>.html  plus  ./graphs/index.html

Note: the HTML loads viz.js + svg-pan-zoom from a CDN (jsDelivr), so opening the files
needs internet on first load. Everything else is embedded in the file.

Usage:
    .\.venv\Scripts\python.exe export_graphs.py
    .\.venv\Scripts\python.exe export_graphs.py --models-dir models --out-dir graphs
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import onnx
from onnx.tools.net_drawer import GetOpNodeProducer, GetPydotGraph

# CDN assets (loaded by the generated HTML in a normal browser).
VIZ_JS = "https://cdn.jsdelivr.net/npm/@viz-js/viz@3.6.0/lib/viz-standalone.js"
SVG_PAN_ZOOM_JS = "https://cdn.jsdelivr.net/npm/svg-pan-zoom@3.6.2/dist/svg-pan-zoom.min.js"

# Above this op-node count, in-browser Graphviz layout is too heavy to run
# automatically (it can freeze the tab), so we render only on explicit request.
MAX_AUTO_NODES = 6000


def build_dot(model_path: Path) -> tuple[str, int, int]:
    """Return (dot_source, num_nodes, num_edges) for an ONNX model.

    load_external_data=False keeps us from reading the multi-GB weight blobs -- we only
    need the graph topology (op types + tensor names), not the tensor values.
    """
    model = onnx.load(str(model_path), load_external_data=False)
    graph = model.graph
    pydot_graph = GetPydotGraph(
        graph,
        name=graph.name or model_path.stem,
        rankdir="TB",
        node_producer=GetOpNodeProducer(
            embed_docstring=False,
            style="filled",
            shape="box",
            fillcolor="#e8f0fe",
            color="#4285f4",
            fontname="Segoe UI, Helvetica, Arial, sans-serif",
        ),
    )
    dot = pydot_graph.to_string()
    return dot, len(pydot_graph.get_nodes()), len(pydot_graph.get_edges())


def render_page(title: str, dot: str, n_nodes: int, n_edges: int) -> str:
    # Embed DOT in a non-JS <script> block so the browser won't parse it; JS reads it
    # back via textContent. Escape only the sequence that could close the tag.
    safe_dot = dot.replace("</script>", "<\\/script>")
    auto_render = n_nodes <= MAX_AUTO_NODES
    heavy_notice = (
        f"This graph has {n_nodes:,} op nodes — too many to lay out automatically "
        f"without freezing the browser. Click below to render anyway (can take minutes)."
    )
    initial_status = "Rendering graph… (large models can take a few seconds)" if auto_render else heavy_notice
    render_button = "" if auto_render else (
        '<button id="renderBtn" style="margin-top:14px">Render anyway (may be very slow)</button>'
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} — ONNX graph</title>
<style>
  :root {{ color-scheme: light dark; }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; height: 100%; font-family: "Segoe UI", system-ui, sans-serif; }}
  body {{ display: flex; flex-direction: column; background: #0f1115; color: #e6e6e6; }}
  header {{
    padding: 10px 16px; background: #171a21; border-bottom: 1px solid #2a2f3a;
    display: flex; gap: 16px; align-items: center; flex-wrap: wrap;
  }}
  header h1 {{ font-size: 15px; margin: 0; font-weight: 600; }}
  .meta {{ font-size: 12px; color: #9aa4b2; }}
  .toolbar {{ margin-left: auto; display: flex; gap: 6px; }}
  button {{
    background: #232834; color: #e6e6e6; border: 1px solid #3a4150; border-radius: 6px;
    padding: 5px 10px; font-size: 13px; cursor: pointer;
  }}
  button:hover {{ background: #2c3340; }}
  a.back {{ color: #6ea8fe; text-decoration: none; font-size: 13px; }}
  #stage {{ flex: 1; overflow: hidden; position: relative; }}
  #graph {{ width: 100%; height: 100%; }}
  #status {{
    position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
    font-size: 14px; color: #9aa4b2; text-align: center; padding: 20px;
  }}
  svg {{ width: 100%; height: 100%; }}
</style>
</head>
<body>
<header>
  <a class="back" href="index.html">&larr; all graphs</a>
  <h1>{html.escape(title)}</h1>
  <span class="meta">{n_nodes} op nodes &middot; {n_edges} edges</span>
  <div class="toolbar">
    <button id="zin">+</button>
    <button id="zout">&minus;</button>
    <button id="fit">Fit</button>
    <button id="reset">Reset</button>
  </div>
</header>
<div id="stage">
  <div id="graph"></div>
  <div id="status">{html.escape(initial_status)}{render_button}</div>
</div>

<script type="text/vnd.graphviz" id="dot">{safe_dot}</script>
<script src="{VIZ_JS}"></script>
<script src="{SVG_PAN_ZOOM_JS}"></script>
<script>
  const AUTO_RENDER = {str(auto_render).lower()};
  const dot = document.getElementById("dot").textContent;
  const statusEl = document.getElementById("status");
  const graphEl = document.getElementById("graph");
  let panZoom = null;

  function renderGraph() {{
    statusEl.textContent = "Laying out graph… this can take a while for large models.";
    // Defer so the status text paints before the (blocking) WASM layout runs.
    setTimeout(() => {{
      Viz.instance().then(viz => {{
        let svg;
        try {{
          svg = viz.renderSVGElement(dot);
        }} catch (err) {{
          statusEl.textContent = "Failed to render graph: " + err;
          return;
        }}
        svg.id = "svg";
        graphEl.appendChild(svg);
        statusEl.remove();
        panZoom = svgPanZoom(svg, {{
          zoomEnabled: true, controlIconsEnabled: false, fit: true, center: true,
          minZoom: 0.02, maxZoom: 50, zoomScaleSensitivity: 0.3,
        }});
        window.addEventListener("resize", () => {{ panZoom.resize(); panZoom.fit(); panZoom.center(); }});
      }}).catch(err => {{ statusEl.textContent = "Could not load viz.js (need internet on first load): " + err; }});
    }}, 50);
  }}

  if (AUTO_RENDER) renderGraph();
  const rb = document.getElementById("renderBtn");
  if (rb) rb.onclick = renderGraph;

  document.getElementById("zin").onclick   = () => panZoom && panZoom.zoomIn();
  document.getElementById("zout").onclick  = () => panZoom && panZoom.zoomOut();
  document.getElementById("fit").onclick   = () => panZoom && (panZoom.fit(), panZoom.center());
  document.getElementById("reset").onclick = () => panZoom && panZoom.reset();
</script>
</body>
</html>
"""


def render_index(entries: list[dict]) -> str:
    cards = "\n".join(
        f"""  <a class="card" href="{html.escape(e['html'])}">
    <div class="name">{html.escape(e['name'])}</div>
    <div class="sub">{e['nodes']} op nodes &middot; {e['edges']} edges &middot; {e['size']}</div>
  </a>"""
        for e in entries
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chatterbox ONNX graphs</title>
<style>
  :root {{ color-scheme: light dark; }}
  html, body {{ margin: 0; font-family: "Segoe UI", system-ui, sans-serif; background: #0f1115; color: #e6e6e6; }}
  .wrap {{ max-width: 860px; margin: 0 auto; padding: 32px 20px; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; }}
  p.lead {{ color: #9aa4b2; margin: 0 0 24px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px; }}
  .card {{
    display: block; padding: 16px; background: #171a21; border: 1px solid #2a2f3a;
    border-radius: 10px; text-decoration: none; color: inherit; transition: border-color .15s;
  }}
  .card:hover {{ border-color: #4285f4; }}
  .name {{ font-size: 15px; font-weight: 600; margin-bottom: 4px; }}
  .sub {{ font-size: 12px; color: #9aa4b2; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Chatterbox Multilingual v3 — ONNX operator graphs</h1>
  <p class="lead">Interactive Netron-style graphs. Scroll / pinch to zoom, drag to pan.</p>
  <div class="grid">
{cards}
  </div>
</div>
</body>
</html>
"""


def human_size(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024 or unit == "GB":
            return f"{nbytes:.0f} {unit}" if unit == "B" else f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} GB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--out-dir", default="graphs")
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    onnx_files = sorted(p for p in models_dir.rglob("*.onnx"))
    if not onnx_files:
        print(f"No .onnx files found under {models_dir}/ — run the benchmark once to download them.")
        return

    entries = []
    for path in onnx_files:
        name = path.stem
        print(f"[graph] {name} …", end="", flush=True)
        try:
            dot, n_nodes, n_edges = build_dot(path)
        except Exception as e:
            print(f" FAILED: {e}")
            continue
        html_name = f"{name}.html"
        (out_dir / html_name).write_text(render_page(name, dot, n_nodes, n_edges), encoding="utf-8")
        # weight-blob size (external data) for context
        data = path.with_suffix(path.suffix + "_data")
        size = human_size(data.stat().st_size) if data.exists() else human_size(path.stat().st_size)
        entries.append({"name": name, "html": html_name, "nodes": n_nodes, "edges": n_edges, "size": size})
        print(f" {n_nodes} nodes, {n_edges} edges -> {out_dir/html_name}")

    (out_dir / "index.html").write_text(render_index(entries), encoding="utf-8")
    print(f"\nWrote {len(entries)} graph page(s) + index to {out_dir}/  (open {out_dir/'index.html'})")


if __name__ == "__main__":
    main()
