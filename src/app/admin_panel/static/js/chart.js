/**
 * One daily-count chart, drawn as inline SVG.
 *
 * Hand-rolled because the panel has no build step and no dependencies, and a
 * charting library would be the first of either. What is actually needed here
 * is a line, an area wash, a hairline grid and a hover readout, which is less
 * code than the loader for a library would be.
 *
 * DELIBERATELY ONE SERIES PER CHART. Inquiries run in the hundreds a day and
 * tickets in the single digits. Sharing a y-axis flattens tickets onto the
 * baseline; giving them separate y-axes on one plot is worse, because the
 * alignment of the two scales would be arbitrary and the chart would imply a
 * correlation the data does not contain. Two charts, one x-axis each, read
 * together.
 *
 * Rendered at real pixel size rather than scaled from a fixed viewBox: scaling
 * a viewBox stretches the 2px stroke and the 11px tick labels along with the
 * geometry, so the same chart would have different typography at different
 * window widths.
 */

const NS = "http://www.w3.org/2000/svg";

// Room for the y tick labels on the left and the date labels underneath. The
// bottom band is part of the box we ask for, not something drawn past it --
// an axis outside the container is what gives a card its own scrollbar.
const PAD = { top: 12, right: 12, bottom: 26, left: 42 };
const HEIGHT = 168;
const MIN_WIDTH = 320;

function el(name, attrs = {}) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

/**
 * Axis ticks at a round interval.
 *
 * Counts are whole numbers, so a max of 3 must produce 0/1/2/3 and never
 * 0/0.75/1.5. The step is forced to at least 1 and snapped up to the next
 * 1/2/5 x 10^n.
 */
function niceTicks(max, target = 4) {
  if (max <= 0) return [0, 1];

  const rough = max / target;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const normalised = rough / magnitude;
  const step = Math.max(1, (normalised > 5 ? 10 : normalised > 2 ? 5 : normalised > 1 ? 2 : 1) * magnitude);

  const ticks = [];
  for (let value = 0; value <= max + step / 2; value += step) ticks.push(value);
  return ticks;
}

const DAY_LABEL = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" });

function shortDay(iso) {
  // Parsed as UTC on purpose: the server buckets by UTC day, so reading the
  // string in local time would shift every label by a day for anyone west of
  // Greenwich and label the wrong bar.
  return DAY_LABEL.format(new Date(`${iso}T00:00:00Z`));
}

/**
 * Draw one series into `host`.
 *
 * @param {HTMLElement} host
 * @param {{day: string, value: number}[]} points  one entry per day, gaps already filled with zeros
 * @param {{color: string, label: string}} options
 */
export function drawChart(host, points, { color, label }) {
  // The server pads every day in the window, so this only happens if a request
  // came back empty. Say so rather than throwing on points[0] and blanking the
  // rest of the page along with the chart.
  if (!points.length) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = "No data for this period.";
    host.replaceChildren(empty);
    return;
  }

  const width = Math.max(MIN_WIDTH, host.clientWidth || MIN_WIDTH);
  const plotW = width - PAD.left - PAD.right;
  const plotH = HEIGHT - PAD.top - PAD.bottom;

  const svg = el("svg", {
    width,
    height: HEIGHT,
    viewBox: `0 0 ${width} ${HEIGHT}`,
    class: "chart",
    role: "img",
    "aria-label": `${label}. The same figures are in the table below.`,
  });

  const values = points.map((p) => p.value);
  const max = Math.max(...values, 0);
  const ticks = niceTicks(max);
  const top = ticks[ticks.length - 1];

  const x = (i) => (points.length <= 1 ? plotW / 2 : (i / (points.length - 1)) * plotW) + PAD.left;
  const y = (value) => PAD.top + plotH - (top === 0 ? 0 : (value / top) * plotH);

  // --- Grid. Hairline, solid, one step off the surface: it has to be
  // readable without competing with the line for attention.
  const grid = el("g", { class: "chart-grid" });
  for (const tick of ticks) {
    grid.append(el("line", { x1: PAD.left, x2: PAD.left + plotW, y1: y(tick), y2: y(tick) }));
    const text = el("text", { x: PAD.left - 8, y: y(tick) + 4, class: "chart-tick", "text-anchor": "end" });
    text.textContent = tick.toLocaleString();
    grid.append(text);
  }
  svg.append(grid);

  // --- The series.
  const line = points.map((p, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(p.value).toFixed(1)}`).join(" ");
  const base = PAD.top + plotH;

  svg.append(el("path", {
    d: `${line} L${x(points.length - 1).toFixed(1)},${base} L${x(0).toFixed(1)},${base} Z`,
    fill: color,
    "fill-opacity": "0.1",
    stroke: "none",
  }));
  svg.append(el("path", {
    d: line,
    fill: "none",
    stroke: color,
    "stroke-width": "2",
    "stroke-linejoin": "round",
    "stroke-linecap": "round",
  }));

  // --- Date labels. Only the ends and the middle: one label per day would
  // overlap into a grey smear at 30 points and be unreadable at 365.
  const marks = points.length > 2 ? [0, Math.floor((points.length - 1) / 2), points.length - 1] : [0];
  for (const i of new Set(marks)) {
    const text = el("text", {
      x: x(i),
      y: HEIGHT - 8,
      class: "chart-tick",
      "text-anchor": i === 0 ? "start" : i === points.length - 1 ? "end" : "middle",
    });
    text.textContent = shortDay(points[i].day);
    svg.append(text);
  }

  // --- Hover: a crosshair, a ringed dot and a readout. An enhancement only --
  // every one of these numbers is also in the table under the charts.
  const hover = el("g", { class: "chart-hover", opacity: "0" });
  const rule = el("line", { y1: PAD.top, y2: base, class: "chart-rule" });
  const dot = el("circle", { r: "4.5", fill: color, stroke: "#ffffff", "stroke-width": "2" });
  hover.append(rule, dot);
  svg.append(hover);

  const readout = document.createElement("div");
  readout.className = "chart-readout";
  readout.hidden = true;

  function show(index) {
    const point = points[index];
    hover.setAttribute("opacity", "1");
    rule.setAttribute("x1", x(index));
    rule.setAttribute("x2", x(index));
    dot.setAttribute("cx", x(index));
    dot.setAttribute("cy", y(point.value));

    readout.hidden = false;
    readout.textContent = `${shortDay(point.day)} — ${point.value.toLocaleString()} ${point.value === 1 ? label.replace(/s$/, "") : label}`;
    // Kept inside the host: at the right-hand end the readout would otherwise
    // hang off the card and be clipped by the page.
    const half = readout.offsetWidth / 2;
    const left = Math.min(Math.max(x(index), half + 4), width - half - 4);
    readout.style.left = `${left}px`;
  }

  function hide() {
    hover.setAttribute("opacity", "0");
    readout.hidden = true;
  }

  // The whole plot is the hit area, and the nearest point wins. Aiming at a
  // 9px dot would fail the 24px minimum many times over.
  const capture = el("rect", {
    x: PAD.left,
    y: PAD.top,
    width: plotW,
    height: plotH,
    fill: "transparent",
    class: "chart-capture",
  });
  capture.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    const ratio = (event.clientX - box.left - PAD.left) / plotW;
    const index = Math.round(ratio * (points.length - 1));
    show(Math.min(Math.max(index, 0), points.length - 1));
  });
  capture.addEventListener("pointerleave", hide);
  svg.append(capture);

  // Keyboard reaches the same readout as the pointer, so the values are not
  // gated behind a mouse.
  svg.setAttribute("tabindex", "0");
  let focused = points.length - 1;
  svg.addEventListener("focus", () => show(focused));
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    focused = Math.min(Math.max(focused + (event.key === "ArrowRight" ? 1 : -1), 0), points.length - 1);
    show(focused);
  });

  host.replaceChildren(svg, readout);
}
