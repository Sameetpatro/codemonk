import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ChartSpec } from "../api";

interface ChartRendererProps {
  spec: ChartSpec;
}

const PALETTE = [
  "#2563eb",
  "#059669",
  "#d97706",
  "#7c3aed",
  "#dc2626",
  "#0891b2",
  "#db2777",
];

function formatAxisLabel(col: string): string {
  return col.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function formatCompactTick(val: unknown): string {
  if (typeof val === "number" && Number.isFinite(val)) {
    if (Math.abs(val) >= 1000) {
      return new Intl.NumberFormat("en-IN", {
        notation: "compact",
        maximumFractionDigits: 1,
      }).format(val);
    }
    return String(val);
  }
  const str = String(val ?? "");
  return str.length > 16 ? `${str.slice(0, 15)}…` : str;
}

function formatTooltipValue(val: unknown): string {
  if (typeof val === "number" && Number.isFinite(val)) {
    return new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 }).format(val);
  }
  return String(val ?? "");
}

/**
 * Maps validated backend ChartSpec JSON strictly onto approved Recharts components.
 * Never evaluates model-generated HTML, JSX, or JavaScript.
 */
export function ChartRenderer({ spec }: ChartRendererProps) {
  const xLabel = formatAxisLabel(spec.x_axis);
  const yLabel = formatAxisLabel(spec.y_axis);

  return (
    <section
      aria-label={`Chart: ${spec.title}`}
      className="mt-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs"
    >
      <div className="mb-3 flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <h4 className="break-words text-sm font-semibold leading-snug text-slate-900">
            {spec.title}
          </h4>
          <p className="mt-0.5 break-words text-[11px] text-slate-500">
            {xLabel} vs. {yLabel} · Evidence:{" "}
            {spec.evidence_ids.map((id) => `[${id}]`).join(" ")}
          </p>
        </div>
        <span className="shrink-0 rounded-full bg-slate-100 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-700">
          {spec.type}
        </span>
      </div>

      <div className="h-80 w-full">
        <ResponsiveContainer width="100%" height={320} minWidth={220}>
          {spec.type === "bar" ? (
            <BarChart
              data={spec.data}
              margin={{ top: 14, right: 20, left: 16, bottom: 52 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey={spec.x_axis}
                interval={0}
                angle={-25}
                textAnchor="end"
                height={58}
                tickFormatter={(v) => formatCompactTick(v)}
                tick={{ fontSize: 11, fill: "#475569" }}
              />
              <YAxis
                width={68}
                tickFormatter={(v) => formatCompactTick(v)}
                tick={{ fontSize: 11, fill: "#475569" }}
              />
              <Tooltip formatter={(val) => formatTooltipValue(val)} />
              <Legend verticalAlign="top" height={28} />
              <Bar
                dataKey={spec.y_axis}
                name={yLabel}
                fill="#2563eb"
                radius={[4, 4, 0, 0]}
              />
            </BarChart>
          ) : spec.type === "line" ? (
            <LineChart
              data={spec.data}
              margin={{ top: 14, right: 20, left: 16, bottom: 52 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey={spec.x_axis}
                interval={0}
                angle={-25}
                textAnchor="end"
                height={58}
                tickFormatter={(v) => formatCompactTick(v)}
                tick={{ fontSize: 11, fill: "#475569" }}
              />
              <YAxis
                width={68}
                tickFormatter={(v) => formatCompactTick(v)}
                tick={{ fontSize: 11, fill: "#475569" }}
              />
              <Tooltip formatter={(val) => formatTooltipValue(val)} />
              <Legend verticalAlign="top" height={28} />
              <Line
                type="monotone"
                dataKey={spec.y_axis}
                name={yLabel}
                stroke="#2563eb"
                strokeWidth={2.5}
                dot={{ r: 3 }}
              />
            </LineChart>
          ) : spec.type === "pie" ? (
            <PieChart margin={{ top: 10, right: 20, left: 20, bottom: 10 }}>
              <Tooltip formatter={(val) => formatTooltipValue(val)} />
              <Legend />
              <Pie
                data={spec.data}
                dataKey={spec.y_axis}
                nameKey={spec.x_axis}
                cx="50%"
                cy="48%"
                outerRadius={92}
                label={({ name }) => formatCompactTick(name)}
              >
                {spec.data.map((_, idx) => (
                  <Cell key={idx} fill={PALETTE[idx % PALETTE.length]} />
                ))}
              </Pie>
            </PieChart>
          ) : (
            <ScatterChart margin={{ top: 14, right: 20, left: 16, bottom: 32 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                type="number"
                dataKey={spec.x_axis}
                name={xLabel}
                tickFormatter={(v) => formatCompactTick(v)}
                tick={{ fontSize: 11, fill: "#475569" }}
              />
              <YAxis
                type="number"
                dataKey={spec.y_axis}
                name={yLabel}
                width={68}
                tickFormatter={(v) => formatCompactTick(v)}
                tick={{ fontSize: 11, fill: "#475569" }}
              />
              <Tooltip
                cursor={{ strokeDasharray: "3 3" }}
                formatter={(val) => formatTooltipValue(val)}
              />
              <Legend verticalAlign="top" height={28} />
              <Scatter
                name={`${yLabel} vs ${xLabel}`}
                data={spec.data}
                fill="#2563eb"
              />
            </ScatterChart>
          )}
        </ResponsiveContainer>
      </div>

      {spec.annotations.length > 0 && (
        <ul className="mt-2 space-y-1 border-t border-slate-100 pt-2 text-[11px] text-slate-600">
          {spec.annotations.map((note, idx) => (
            <li key={idx}>• {note}</li>
          ))}
        </ul>
      )}
    </section>
  );
}
