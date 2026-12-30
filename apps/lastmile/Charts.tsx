import { useEffect, useRef, useState } from "react";
import { label, meters, percent } from "./api";
const colors = [
  "#8495aa",
  "#87a5af",
  "#167e78",
  "#6556c5",
  "#5084ce",
  "#ca7937",
];
export function Chart({
  names,
  values,
  suffix = "",
  lo,
  hi,
}: {
  names: string[];
  values: number[];
  suffix?: string;
  lo?: number[];
  hi?: number[];
}) {
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = host.current!;
    let cleanup = () => {},
      cancelled = false;
    import("plotly.js-basic-dist-min").then(({ default: P }) => {
      if (cancelled) return;
      const error =
        lo && hi
          ? {
              type: "data",
              array: hi.map((n, i) => n - values[i]),
              arrayminus: lo.map((n, i) => values[i] - n),
              symmetric: false,
              color: "#233e4e",
              thickness: 1.5,
              width: 4,
            }
          : undefined;
      P.react(
        el,
        [
          {
            type: "bar",
            orientation: "h",
            x: values,
            y: names,
            error_x: error,
            marker: { color: colors },
            text: values.map((v) => +v.toFixed(1) + suffix),
            textposition: "outside",
            cliponaxis: false,
            hovertemplate: "%{y} · %{x:.2f}" + suffix + "<extra></extra>",
          },
        ],
        {
          height: Math.max(140, names.length * 40 + 20),
          margin: { l: 10, r: 60, b: 10, t: 10 },
          font: {
            family: "Inter Variable, sans-serif",
            color: "#3d5464",
            size: 12,
          },
          bargap: 0.52,
          xaxis: {
            showticklabels: false,
            gridcolor: "#eff2f4",
            zerolinecolor: "#94a4ad",
          },
          yaxis: {
            autorange: "reversed",
            automargin: true,
            ticklen: 7,
            tickcolor: "white",
          },
          paper_bgcolor: "transparent",
          plot_bgcolor: "transparent",
        },
        { displayModeBar: false, responsive: true, scrollZoom: false },
      );
      cleanup = () => P.purge(el);
    });
    return () => {
      cancelled = true;
      cleanup();
    };
  }, [JSON.stringify([names, values, suffix, lo, hi])]);
  return (
    <div
      ref={host}
      role="img"
      aria-label={names
        .map((n, i) => n + " " + values[i].toFixed(1) + suffix)
        .join(", ")}
    />
  );
}
export function Distance({ trace: t }: { trace: any }) {
  return (
    <section className="panel pad">
      <h2>Distance comparison</h2>
      <p>Pickup to gate · missing intervals excluded from GPS length</p>
      <Chart
        names={
          t.audit.matched_m == null
            ? ["GPS fixes", "Cleaned"]
            : ["Planned", "GPS fixes", "Cleaned", "HMM matched"]
        }
        values={
          t.audit.matched_m == null
            ? [t.observed_m, t.audit.cleaned_m]
            : [
                t.audit.planned_m,
                t.observed_m,
                t.audit.cleaned_m,
                t.audit.matched_m,
              ]
        }
        suffix=" m"
      />
      <small>
        Observation coverage {percent(t.coverage)} · Missing{" "}
        {+(t.audit.duration_s - t.audit.observed_s).toFixed(1)} s · Distance in
        gaps unknown
      </small>
    </section>
  );
}
export function Bench({ b }: { b: any }) {
  const [noise, setNoise] = useState("noise_6_m");
  const rank = b.entrance_ranking.test_ranking,
    rows: any[] = Object.values(rank).filter((r: any) => r.top1_interval);
  const pin = b.pin_mismatch.overall,
    r = b.routing,
    tracking = b.tracking[noise];
  return (
    <>
      <div className="notice">
        {b.statement} Seed {b.seed} · {b.vehicles_evaluated.join(", ")}.
        Real-world comparison unavailable.
      </div>
      <div className="two">
        <section className="panel pad">
          <h2>Entrance accuracy</h2>
          <p>
            Top 1 · {rows[0].decisions} held-out deliveries at {rows[0].sites}{" "}
            sites · 95% intervals
          </p>
          <Chart
            names={[
              "Reachable",
              "Shortest",
              "Rules",
              "Linear",
              "Boosted trees",
            ]}
            values={rows.map((t) => 100 * t.top1)}
            lo={rows.map((t) => 100 * t.top1_interval[0])}
            hi={rows.map((t) => 100 * t.top1_interval[1])}
            suffix="%"
          />
          <small>
            Nearest pin ignoring access ·{" "}
            {percent(rank.nearest_to_pin_ignoring_access.top1)}. Learned models
            evaluated offline only.
          </small>
        </section>
        <section className="panel pad">
          <h2>Incorrect pin detection</h2>
          <p>
            {pin.cases} simulated cases · F1 derived from published precision
            and recall
          </p>
          <Chart
            names={["Precision", "Recall", "F1"]}
            values={[
              pin.precision,
              pin.recall,
              (2 * pin.precision * pin.recall) / (pin.precision + pin.recall),
            ].map((n) => n * 100)}
            suffix="%"
          />
          {Object.keys(b.pin_mismatch)
            .filter((k) => k.startsWith("displaced"))
            .map((k) => (
              <div className="line" key={k}>
                {label(k)}
                <b>{percent(b.pin_mismatch[k].recall)} recall</b>
              </div>
            ))}
        </section>
        <section className="panel pad">
          <div className="row">
            <h2>GPS error</h2>
            <select
              aria-label="GPS noise"
              value={noise}
              onChange={(e) => setNoise(e.target.value)}
            >
              {Object.keys(b.tracking).map((n) => (
                <option key={n} value={n}>
                  {label(n)}
                </option>
              ))}
            </select>
          </div>
          <p>
            {tracking.trips} trips · {tracking.raw_error_m.count} samples ·
            distribution summary
          </p>
          {["raw_error_m", "filtered_error_m"].map((k) => (
            <div key={k}>
              <h3>{k === "raw_error_m" ? "Raw GPS" : "Kalman filter"}</h3>
              <div className="line">
                {["mean", "p50", "p95", "max"].map((q) => (
                  <span key={q}>
                    {label(q)} <b>{tracking[k][q].toFixed(1)} m</b>
                  </span>
                ))}
              </div>
            </div>
          ))}
        </section>
        <section className="panel pad">
          <h2>Routing constraints</h2>
          <p>{r.graphs} synthetic graphs</p>
          {[
            "routes_found",
            "no_permitted_route",
            "prohibited_traversals",
            "rules_forced_a_longer_route",
          ].map((k) => (
            <div className="line" key={k}>
              {label(k)}
              <b>{r[k]}</b>
            </div>
          ))}
        </section>
        <section className="panel pad">
          <h2>Mean distance error</h2>
          <p>
            Reference {meters(b.distance_audit.true_distance_m)} · signed metres
          </p>
          <div className="line">
            <b>Noise / step</b>
            <b>Raw · Clean · HMM</b>
          </div>
          {Object.keys(b.distance_audit)
            .filter((k) => k.startsWith("noise"))
            .map((k) => {
              const d = b.distance_audit[k];
              return (
                <div key={k} className="line">
                  <span>
                    {label(k).replace("Noise ", "")} (n={d.trips})
                  </span>
                  <b>
                    {Object.values<number>(d.mean_error_m)
                      .map((n) => n.toFixed(1))
                      .join(" · ")}
                  </b>
                </div>
              );
            })}
        </section>
        <section className="panel pad">
          <h2>CPU processing latency</h2>
          <p>
            Median / p95 in ms · {b.environment.machine} · recorded benchmark
          </p>
          {Object.entries<any>(b.performance.timings).map(([k, d]) => (
            <div key={k} className="line">
              <span>
                {label(k)} ({d.calls} calls)
              </span>
              <b>
                {d.p50_ms.toFixed(2)} / {d.p95_ms.toFixed(2)}
              </b>
            </div>
          ))}
        </section>
      </div>
    </>
  );
}
