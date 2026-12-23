import { useEffect, useRef, useState } from "react";
import { domains, unit } from "../cost.js";
import { dateTime, runName } from "../ui.jsx";
import { metrics } from "../explore.js";
import { panelsFor, scale, hardware, spread, hardwareComparison } from "../scatter.js";
import { formatMetric, loadName, Preview } from "./RunComparison.jsx";
import "../charts.css";

const series = {
  cdac: ["#2256d6", "M-4 0a4 4 0 1 0 8 0a4 4 0 1 0-8 0"],
  intel: ["#00836c", "M0 -5L5 0 0 5 -5 0Z"],
  adani: ["#c35312", "M-3.5 -3.5H3.5V3.5H-3.5Z"],
  ryzen: ["#8e49b7", "M0 -5L5 4H-5Z"],
};
const choices = {
  hardware: "Hardware",
  p95: metrics.p95,
  rate: metrics.rate,
  date: "Date (IST)",
  load: "Load",
  first: metrics.first,
  tpot: metrics.tpot,
  wer: "WER",
  cer: "CER",
};
function label(key, panel, log) {
  const units = {
    rate: unit(panel.domain)[2],
    p95: "s",
    first: "s",
    tpot: "ms",
    wer: "%",
    cer: "%",
    load: panel.axis,
  };
  return choices[key] + (units[key] ? " (" + units[key] + ")" : "") + (log ? " · log scale" : "");
}
function detail(point, key) {
  if (key === "date") return dateTime(point.run.started);
  if (key === "load") return loadName(point);
  return formatMetric(point, key);
}

function Mark({ site, partial }) {
  const [color, shape] = series[site];
  return (
    <path
      d={shape}
      fill={partial ? "white" : color}
      stroke={partial ? color : "white"}
      strokeWidth={partial ? 1.7 : 0.7}
      opacity={partial ? 0.95 : 0.82}
    />
  );
}

function Plot({ panel, x, y, focus, open, picks, compare }) {
  const container = useRef(null);
  const [width, setWidth] = useState(540);
  const [hover, setHover] = useState(null);
  const lastPoint = useRef(null);
  useEffect(() => {
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) =>
      setWidth(Math.max(220, Math.floor(entry.contentRect.width))),
    );
    observer.observe(container.current);
    return () => observer.disconnect();
  }, []);
  const { dots, domain, model } = panel;
  const categorical = x === "hardware";
  const { points: matches, matched } = hardwareComparison(dots, y);
  const title = model === "Unknown" ? "Unidentified model" : model;
  const height = width > 700 ? 355 : 226;
  const left = 49,
    right = width - (categorical ? 6 : x === "date" ? 32 : 25),
    top = 14,
    bottom = height - 46;
  const sx = scale(
    dots.map((d) => d.x),
    x,
    Math.max(2, Math.floor((right - left) / (x === "date" ? 90 : 62))),
  );
  const sy = scale(
    dots.map((d) => d.y),
    y,
    5,
  );
  const cx = (v) => left + sx.position(v) * (right - left);
  const cy = (v) => bottom - sy.position(v) * (bottom - top);
  const offsets = categorical ? spread(dots, cy, (right - left) / sx.ticks.length) : [];
  const dotX = (i) => cx(dots[i].x) + (offsets[i] || 0);
  const index = hover == null ? -1 : dots.findIndex((d) => d.point.key === hover);
  const active = dots[index];
  const xlabel = label(x, panel, sx.log),
    ylabel = label(y, panel, sy.log);
  const tip = active && active.point;
  function nearest(e) {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left,
      py = e.clientY - rect.top;
    let nearest = -1,
      distance = e.pointerType === "touch" ? 22 : 13;
    dots.forEach((d, i) => {
      const gap = Math.hypot(px - dotX(i), py - cy(d.y));
      if (gap < distance) {
        distance = gap;
        nearest = i;
      }
    });
    return nearest;
  }
  function keyboard(e) {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      lastPoint.current = hover;
      open(dots, index < 0 ? 0 : index);
      return;
    }
    if (e.key === "Escape") {
      setHover(null);
      return;
    }
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowDown: -1, ArrowUp: 1 }[e.key];
    if (step) {
      e.preventDefault();
      setHover(dots[(Math.max(0, index) + step + dots.length) % dots.length].point.key);
    }
  }
  return (
    <div className="sheet scatter">
      <div className="title">
        <h3>
          {title} <span>{domains[domain]}</span>{" "}
          <span>
            {dots.length} {dots.length === 1 ? "point" : "points"}
          </span>
        </h3>
        <div className="tools">
          {matches.length > 1 && (
            <button className="plain" onClick={() => compare(matches)}>
              {matched ? "Compare matched" : y === "rate" ? "Compare peaks" : "Compare lows"}
            </button>
          )}
          {focus && (
            <button
              className="plain"
              onClick={focus}
              aria-label={"Focus on " + title + " " + domains[domain]}
            >
              Focus <span aria-hidden="true">↗</span>
            </button>
          )}
        </div>
      </div>
      <div className="axis-title">{ylabel}</div>
      <div className="plot" ref={container}>
        <svg
          width="100%"
          height={height}
          tabIndex={0}
          role="group"
          aria-label={
            title +
            " " +
            domains[domain] +
            ", " +
            ylabel +
            " by " +
            xlabel +
            ". Use arrow keys to browse points and Enter to preview."
          }
          onKeyDown={keyboard}
          onFocus={(e) => {
            if (e.currentTarget.matches(":focus-visible")) setHover(lastPoint.current || dots[0].point.key);
          }}
          onBlur={() => setHover(null)}
          onPointerMove={(e) => setHover(dots[nearest(e)]?.point.key ?? null)}
          onPointerLeave={() => setHover(null)}
          onClick={(e) => {
            const i = nearest(e);
            if (i !== -1) {
              lastPoint.current = dots[i].point.key;
              setHover(null);
              open(dots, i);
            }
          }}
        >
          {sx.ticks.map((v) => (
            <g key={v}>
              <line x1={cx(v)} x2={cx(v)} y1={top} y2={bottom} />
              <text
                x={cx(v)}
                y={bottom + 19}
                textAnchor="middle"
                className={categorical ? "site-label" : undefined}
              >
                {sx.label(v)}
              </text>
              {categorical && (
                <text x={cx(v)} y={bottom + 36} textAnchor="middle">
                  {dots.filter((d) => d.x === v).length === 1
                    ? "1 point"
                    : dots.filter((d) => d.x === v).length + " points"}
                </text>
              )}
            </g>
          ))}
          {sy.ticks.map((v) => (
            <g key={v}>
              <line x1={left} x2={right} y1={cy(v)} y2={cy(v)} />
              <text x={left - 11} y={cy(v) + 4} textAnchor="end">
                {sy.label(v)}
              </text>
            </g>
          ))}
          {!categorical && (
            <text x={(left + right) / 2} y={height - 3} textAnchor="middle" className="axis-title">
              {xlabel}
            </text>
          )}
          {dots.map(({ point, y: b }, i) => (
            <g key={point.key} transform={"translate(" + dotX(i) + "," + cy(b) + ")"}>
              <Mark site={point.run.machine} partial={point.run.status === "partial"} />
              {picks.includes(point) && <circle r="7" fill="none" stroke="currentColor" strokeWidth="1.5" />}
            </g>
          ))}
          {active && (
            <circle
              cx={dotX(index)}
              cy={cy(active.y)}
              r="8"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
            />
          )}
        </svg>
        {tip && (
          <div
            className="point-info"
            role="status"
            style={{
              left: Math.max(0, Math.min(width - 235, dotX(index) - 115)),
              top: cy(active.y) > 115 ? cy(active.y) - 10 : cy(active.y) + 10,
              transform: cy(active.y) > 115 ? "translateY(-100%)" : undefined,
            }}
          >
            <strong>{runName(tip.run)}</strong>
            <div>
              {tip.trial.model} · {loadName(tip)}
            </div>
            <div>
              {detail(tip, y)} ·{" "}
              {categorical ? (tip.load.gpus ? tip.load.gpus + " GPU" : "GPUs unknown") : detail(tip, x)}
            </div>
            <div>
              {hardware[tip.run.machine]} ·{" "}
              {tip.run.status === "partial"
                ? "Partial"
                : tip.run.status === "done"
                  ? "Complete"
                  : "Status unknown"}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default function RunCharts({ points, filters, change, picks, pick, byRun, compare }) {
  const [preview, setPreview] = useState(null);
  const x = Object.hasOwn(choices, filters.x) ? filters.x : "hardware";
  const y =
    Object.hasOwn(metrics, filters.y) && filters.y !== "unitCost" && filters.y !== x
      ? filters.y
      : x === "rate"
        ? "p95"
        : "rate";
  const panels = panelsFor(points, x, y);
  const shown = panels.flatMap((panel) => panel.dots);
  const sites = new Set(shown.map((d) => d.point.run.machine));
  const measured = points.filter((p) => p.trial.loads?.length);
  const current = preview?.dots[preview.index]?.point;
  const focusPanel = (panel) => {
    change({ model: panel.model, domain: panel.domain, page: null }, false);
    window.scrollTo(0, 0);
  };
  const open = (dots, index) => setPreview({ dots, index });
  function axis(key, value) {
    return (
      <label>
        {key.toUpperCase()}
        <select
          aria-label={key.toUpperCase() + " axis"}
          value={value}
          onChange={(e) => {
            const v = e.target.value;
            const swap = key === "x" && v === y;
            change({ [key]: v, ...(swap ? { y: v === "rate" ? "p95" : "rate" } : {}) });
          }}
        >
          {Object.entries(choices)
            .filter(([k]) => key === "x" || !["hardware", "date", "load", x].includes(k))
            .map(([k, title]) => (
              <option key={k} value={k}>
                {title}
              </option>
            ))}
        </select>
      </label>
    );
  }
  return (
    <div className="charts">
      <div className="title chart-bar">
        <div className="tools">
          {axis("x", x)}
          {axis("y", y)}
        </div>
        <div className="legend">
          {Object.keys(series)
            .filter((site) => sites.has(site))
            .map((site) => (
              <span key={site}>
                <svg aria-hidden="true" width="16" height="16" viewBox="-8 -8 16 16">
                  <Mark site={site} />
                </svg>
                {hardware[site]}
              </span>
            ))}
          {shown.some((d) => d.point.run.status === "partial") && <span>○ Partial</span>}
        </div>
      </div>
      <div className="subline" aria-live="polite">
        <span>
          <strong>
            {shown.length} of {measured.length} measurements
          </strong>{" "}
          · {new Set(shown.map((d) => d.point.run.id)).size} runs
        </span>
        <span>Each point is one load. Select a point to preview or compare.</span>
      </div>
      {!panels.length ? (
        <div className="sheet empty">
          <h2>No points for these axes</h2>
          <p>Choose another metric or widen the filters.</p>
          <button onClick={() => change({ x: null, y: null })}>Reset axes</button>
        </div>
      ) : (
        <div className="plot-grid">
          {panels.map((panel) => (
            <Plot
              key={[panel.id, x, y].join(":")}
              panel={panel}
              x={x}
              y={y}
              picks={picks}
              open={open}
              compare={compare}
              focus={!filters.domain || !filters.model ? () => focusPanel(panel) : null}
            />
          ))}
        </div>
      )}
      <p className="chart-note">
        Each plot has its own scales. Missing values and token estimates are omitted. Measurements can use
        different GPU counts and settings. Compare matched uses the same criteria as Best runs. When settings
        differ, Compare peaks or Compare lows shows the best eligible value per machine for a common dataset.
      </p>
      {current && (
        <Preview
          key={current.key}
          point={current}
          options={byRun.get(current.run.id)}
          picks={picks}
          onPick={pick}
          close={() => setPreview(null)}
          move={{
            previous: preview.index > 0 ? () => open(preview.dots, preview.index - 1) : null,
            next:
              preview.index + 1 < preview.dots.length ? () => open(preview.dots, preview.index + 1) : null,
          }}
        />
      )}
    </div>
  );
}
