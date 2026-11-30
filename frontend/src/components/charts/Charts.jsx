import React, { useState } from "react";

const PALETTE = ["#1D4ED8", "#0D9488", "#15803D", "#D97706", "#6366F1", "#BE123C"];

export function HorizontalBarChart({
  title,
  subtitle,
  items = [],
  valueFormatter = (v) => `${v}`,
  maxVal = null,
}) {
  if (!items || items.length === 0) return null;
  const computedMax =
    maxVal != null
      ? maxVal
      : Math.max(...items.map((i) => Math.abs(i.value || 0)), 1e-6);

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
      {(title || subtitle) && (
        <div>
          {title && <h4 className="text-xs font-semibold text-slate-900">{title}</h4>}
          {subtitle && <p className="text-[11px] text-slate-500">{subtitle}</p>}
        </div>
      )}
      <div className="space-y-2.5">
        {items.map((item, idx) => {
          const val = Number(item.value ?? 0);
          const pct = Math.max(0, Math.min(100, (Math.abs(val) / computedMax) * 100));
          const color = item.color || PALETTE[idx % PALETTE.length];
          return (
            <div key={`${item.label}-${idx}`} className="space-y-1">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="truncate font-medium text-slate-700" title={item.label}>
                  {item.label}
                </span>
                <span className="shrink-0 font-mono text-[11px] font-medium text-slate-900">
                  {valueFormatter(val, item)}
                </span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{ width: `${Math.max(pct, val > 0 ? 2 : 0)}%`, backgroundColor: color }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function VerticalColumnChart({
  title,
  subtitle,
  items = [],
  valueFormatter = (v) => String(v),
  height = 175,
}) {
  const [hoverIdx, setHoverIdx] = useState(null);
  if (!items || items.length === 0) return null;

  const maxV = Math.max(...items.map((d) => Number(d.value ?? 0)), 1e-6);
  const w = 520;
  const padL = 38;
  const padR = 16;
  const padT = 18;
  const padB = 40;
  const plotW = w - padL - padR;
  const plotH = height - padT - padB;
  const barStep = plotW / items.length;
  const barW = Math.min(48, Math.max(18, barStep * 0.56));

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-2">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          {title && <h4 className="text-xs font-semibold text-slate-900">{title}</h4>}
          {subtitle && <p className="text-[11px] text-slate-500">{subtitle}</p>}
        </div>
        {hoverIdx != null && items[hoverIdx] && (
          <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-800">
            {items[hoverIdx].label}: {valueFormatter(items[hoverIdx].value)}
          </span>
        )}
      </div>

      <svg viewBox={`0 0 ${w} ${height}`} className="w-full overflow-visible">
        {[0, 0.5, 1].map((frac) => {
          const y = padT + (1 - frac) * plotH;
          return (
            <g key={frac}>
              <line
                x1={padL}
                y1={y}
                x2={w - padR}
                y2={y}
                stroke="#E2E8F0"
                strokeDasharray={frac === 0 ? undefined : "3,3"}
                strokeWidth="1"
              />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="9.5" fill="#64748B">
                {valueFormatter(maxV * frac)}
              </text>
            </g>
          );
        })}

        {items.map((d, idx) => {
          const v = Math.max(0, Number(d.value ?? 0));
          const bh = (v / maxV) * plotH;
          const x = padL + idx * barStep + (barStep - barW) / 2;
          const y = padT + plotH - bh;
          const fill = d.color || PALETTE[idx % PALETTE.length];
          const shortLabel =
            String(d.label).length > 14 ? `${String(d.label).slice(0, 12)}…` : String(d.label);
          return (
            <g
              key={`${d.label}-${idx}`}
              onMouseEnter={() => setHoverIdx(idx)}
              onMouseLeave={() => setHoverIdx(null)}
              className="cursor-pointer"
            >
              <rect
                x={x}
                y={y}
                width={barW}
                height={Math.max(bh, 1)}
                rx="4"
                fill={fill}
                opacity={hoverIdx === null || hoverIdx === idx ? 0.92 : 0.55}
              />
              <text
                x={x + barW / 2}
                y={Math.max(padT + 9, y - 5)}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight="600"
                fill="#0F172A"
              >
                {valueFormatter(v)}
              </text>
              <text
                x={x + barW / 2}
                y={height - 16}
                textAnchor="middle"
                fontSize="9.5"
                fill="#475569"
              >
                {shortLabel}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function MultiLineChart({
  title,
  subtitle,
  series = [],
  xLabel = "",
  yLabel = "",
  yMin = null,
  yMax = null,
  xFormat = (x) => String(x),
  yFormat = (y) => Number(y).toFixed(2),
  referenceLine = null,
  diagonalBaseline = false,
  height = 205,
}) {
  const [hoverXIdx, setHoverXIdx] = useState(null);
  const validSeries = (series || []).filter((s) => s.points && s.points.length > 0);
  if (validSeries.length === 0) return null;

  const allPts = validSeries.flatMap((s) => s.points);
  const xs = allPts.map((p) => Number(p.x));
  const ys = allPts.map((p) => Number(p.y));

  const minX = Math.min(...xs);
  const maxX = Math.max(...xs, minX + 1e-6);
  const rawMinY = yMin != null ? yMin : Math.min(...ys);
  const rawMaxY = yMax != null ? yMax : Math.max(...ys);
  const padY = yMin != null && yMax != null ? 0 : Math.max((rawMaxY - rawMinY) * 0.12, 0.05);
  const lowY = yMin != null ? yMin : rawMinY - padY;
  const highY = yMax != null ? yMax : rawMaxY + padY;

  const w = 560;
  const padL = 46;
  const padR = 16;
  const padT = 16;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = height - padT - padB;

  const xPos = (x) =>
    maxX === minX ? padL + plotW / 2 : padL + ((x - minX) / (maxX - minX)) * plotW;
  const yPos = (y) =>
    highY === lowY ? padT + plotH / 2 : padT + plotH - ((y - lowY) / (highY - lowY)) * plotH;

  const primaryPts = validSeries[0].points;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-2.5">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          {title && <h4 className="text-xs font-semibold text-slate-900">{title}</h4>}
          {subtitle && <p className="text-[11px] text-slate-500">{subtitle}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-600">
          {validSeries.map((s, idx) => (
            <span key={s.name} className="flex items-center gap-1.5">
              <span
                className="inline-block h-2 w-2 rounded-full"
                style={{ backgroundColor: s.color || PALETTE[idx % PALETTE.length] }}
              />
              {s.name}
            </span>
          ))}
        </div>
      </div>

      {hoverXIdx != null && primaryPts[hoverXIdx] && (
        <div className="text-[11px] text-slate-600">
          <span className="font-medium text-slate-800">
            {xLabel || "x"}: {xFormat(primaryPts[hoverXIdx].x)}
          </span>
          {" • "}
          {validSeries.map((s, i) => {
            const pt = s.points[Math.min(hoverXIdx, s.points.length - 1)];
            return (
              <span key={s.name} className="mr-3">
                {s.name}: <strong>{pt ? yFormat(pt.y) : "—"}</strong>
                {i < validSeries.length - 1 ? " " : ""}
              </span>
            );
          })}
        </div>
      )}

      <svg viewBox={`0 0 ${w} ${height}`} className="w-full overflow-visible">
        {[0, 0.5, 1].map((frac) => {
          const val = lowY + (highY - lowY) * frac;
          const y = yPos(val);
          return (
            <g key={frac}>
              <line
                x1={padL}
                y1={y}
                x2={w - padR}
                y2={y}
                stroke={frac === 0 ? "#CBD5E1" : "#E2E8F0"}
                strokeDasharray={frac === 0 ? undefined : "3,3"}
                strokeWidth="1"
              />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="9.5" fill="#64748B">
                {yFormat(val)}
              </text>
            </g>
          );
        })}

        <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#CBD5E1" strokeWidth="1" />

        {diagonalBaseline && (
          <line
            x1={xPos(minX)}
            y1={yPos(lowY)}
            x2={xPos(maxX)}
            y2={yPos(highY)}
            stroke="#94A3B8"
            strokeDasharray="4,4"
            strokeWidth="1.25"
          />
        )}

        {referenceLine && (
          <g>
            <line
              x1={padL}
              y1={yPos(referenceLine.y)}
              x2={w - padR}
              y2={yPos(referenceLine.y)}
              stroke={referenceLine.color || "#B45309"}
              strokeDasharray="5,4"
              strokeWidth="1.5"
            />
            {referenceLine.label && (
              <text
                x={w - padR}
                y={yPos(referenceLine.y) - 4}
                textAnchor="end"
                fontSize="9"
                fill={referenceLine.color || "#B45309"}
              >
                {referenceLine.label}
              </text>
            )}
          </g>
        )}

        {validSeries.map((s, sIdx) => {
          const color = s.color || PALETTE[sIdx % PALETTE.length];
          const polylinePts = s.points
            .map((p) => `${xPos(Number(p.x))},${yPos(Number(p.y))}`)
            .join(" ");
          return (
            <g key={s.name}>
              <polyline
                fill="none"
                stroke={color}
                strokeWidth={s.dashed ? "2" : "2.4"}
                strokeDasharray={s.dashed ? "5,4" : undefined}
                points={polylinePts}
              />
              {s.points.length <= 25 &&
                s.points.map((p, pIdx) => (
                  <circle
                    key={pIdx}
                    cx={xPos(Number(p.x))}
                    cy={yPos(Number(p.y))}
                    r="3.2"
                    fill={color}
                    stroke="#FFFFFF"
                    strokeWidth="1.2"
                  />
                ))}
            </g>
          );
        })}

        {/* Hover targets aligned with primary points */}
        {primaryPts.map((p, idx) => (
          <circle
            key={idx}
            cx={xPos(Number(p.x))}
            cy={yPos(Number(p.y))}
            r="8"
            fill="transparent"
            className="cursor-pointer"
            onMouseEnter={() => setHoverXIdx(idx)}
            onMouseLeave={() => setHoverXIdx(null)}
          />
        ))}

        <text x={padL} y={height - 10} fontSize="9.5" fill="#64748B">
          {xFormat(minX)}
        </text>
        {xLabel && (
          <text x={padL + plotW / 2} y={height - 10} textAnchor="middle" fontSize="9.5" fill="#64748B">
            {xLabel}
          </text>
        )}
        <text x={w - padR} y={height - 10} textAnchor="end" fontSize="9.5" fill="#64748B">
          {xFormat(maxX)}
        </text>
        {yLabel && (
          <text x={4} y={padT + 4} fontSize="9" fill="#64748B">
            {yLabel}
          </text>
        )}
      </svg>
    </div>
  );
}

export function ConfusionMatrixHeatmap({ cm }) {
  if (!cm) return null;
  const total = cm.tn + cm.fp + cm.fn + cm.tp || 1;
  const cells = [
    { title: `True Negative`, sub: `Actual ${cm.labels[0]}`, val: cm.tn, good: true },
    { title: `False Positive`, sub: `Flagged in error`, val: cm.fp, good: false },
    { title: `False Negative`, sub: `Missed ${cm.labels[1]}`, val: cm.fn, good: false },
    { title: `True Positive`, sub: `Correctly flagged`, val: cm.tp, good: true },
  ];
  const maxCell = Math.max(cm.tn, cm.fp, cm.fn, cm.tp, 1);

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
      <div>
        <h4 className="text-xs font-semibold text-slate-900">Confusion Matrix Heatmap</h4>
        <p className="text-[11px] text-slate-500">
          Prediction accuracy breakdown across {total.toLocaleString()} holdout records
        </p>
      </div>
      <div className="grid grid-cols-2 gap-2.5 text-center">
        {cells.map((c) => {
          const intensity = 0.12 + 0.38 * (c.val / maxCell);
          const bg = c.good
            ? `rgba(13, 148, 136, ${intensity.toFixed(2)})`
            : `rgba(217, 119, 6, ${(intensity * 0.75).toFixed(2)})`;
          return (
            <div
              key={c.title}
              className="rounded-lg border border-slate-200 p-3"
              style={{ backgroundColor: bg }}
            >
              <div className="text-[11px] font-medium text-slate-700">{c.title}</div>
              <div className="mt-0.5 text-lg font-bold text-slate-900">{c.val}</div>
              <div className="text-[10px] text-slate-600">
                {c.sub} ({((c.val / total) * 100).toFixed(1)}%)
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function ConfidenceIntervalChart({
  primary,
  cuped,
  plainLanguage = false,
  takeaway = "",
}) {
  if (!primary) return null;
  const intervals = [];
  if (primary.hypothesis_test?.confidence_interval) {
    intervals.push({
      label: plainLanguage ? "Estimated Gain Range" : "Newcombe 95% CI",
      ci: primary.hypothesis_test.confidence_interval,
      point: primary.lift?.absolute_lift ?? 0,
      color: "#1D4ED8",
    });
  }
  if (!plainLanguage && primary.bootstrap?.confidence_interval) {
    intervals.push({
      label: "Bootstrap 95% CI",
      ci: primary.bootstrap.confidence_interval,
      point: primary.bootstrap.observed_lift ?? primary.lift?.absolute_lift ?? 0,
      color: "#0D9488",
    });
  }
  if (cuped?.adjusted_ci) {
    intervals.push({
      label: plainLanguage ? "Precision-Adjusted Range" : "CUPED Adjusted CI",
      ci: cuped.adjusted_ci,
      point: cuped.adjusted_effect ?? 0,
      color: "#15803D",
    });
  }
  if (intervals.length === 0) return null;

  const allVals = intervals.flatMap((i) => [i.ci[0], i.ci[1], i.point, 0]);
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const pad = Math.max((rawMax - rawMin) * 0.15, 0.005);
  const minX = rawMin - pad;
  const maxX = rawMax + pad;
  const toPct = (v) => ((v - minX) / (maxX - minX)) * 100;
  const zeroPct = toPct(0);

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-xs font-semibold text-slate-900">
            {plainLanguage
              ? "Range of Improvement Supported by the Data"
              : "Conversion Lift & 95% Confidence Intervals"}
          </h4>
          <p className="text-[11px] text-slate-500">
            {takeaway ||
              (plainLanguage
                ? "The dashed line marks 0% change—ranges entirely to the right support positive improvement."
                : "Dashed vertical line marks 0.00 pp (no difference between versions)")}
          </p>
        </div>
      </div>
      <div className="relative space-y-3.5 py-2">
        <div
          className="pointer-events-none absolute top-0 bottom-0 border-l border-dashed border-slate-400"
          style={{ left: `${zeroPct}%` }}
        />
        {intervals.map((item) => {
          const left = toPct(item.ci[0]);
          const right = toPct(item.ci[1]);
          const center = toPct(item.point);
          return (
            <div key={item.label} className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="font-medium text-slate-700">{item.label}</span>
                <span className="font-mono text-[11px] text-slate-900">
                  {(item.point * 100).toFixed(2)} pp [
                  {(item.ci[0] * 100).toFixed(2)}%,{" "}
                  {(item.ci[1] * 100).toFixed(2)}%]
                </span>
              </div>
              <div className="relative h-4 w-full rounded-full bg-slate-100">
                <div
                  className="absolute top-1.5 h-1 rounded-full"
                  style={{
                    left: `${left}%`,
                    width: `${Math.max(right - left, 1)}%`,
                    backgroundColor: item.color,
                  }}
                />
                <div
                  className="absolute top-0.5 h-3 w-3 -translate-x-1/2 rounded-full border-2 border-white shadow-sm"
                  style={{
                    left: `${center}%`,
                    backgroundColor: item.color,
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
