import { useState, useEffect, useRef } from "react";
import { Play, Pause, Trash2 } from "lucide-react";
import {
  currencySign,
  minorPerUnit,
  type Result,
  type Inputs,
  type Layer,
  type Frame,
  label,
  meters,
  money,
  percent,
} from "./api";
import { GeoMap } from "./Map";
import { Distance } from "./Charts";
type Props = {
  result: Result;
  i: Inputs;
  patch: (v: Partial<Inputs>) => void;
  priv: boolean;
};
export function Signal({ i, patch }: Props) {
  return (
    <label>
      Signal simulation
      <select
        value={i.signal}
        onChange={(e) => patch({ signal: e.target.value })}
      >
        {Object.entries({
          clean: "Normal signal",
          jump: "GPS jump",
          drift: "Gradual drift",
          outage: "Network outage",
          gps_gap: "GPS gap",
        }).map(([k, v]) => (
          <option key={k} value={k}>
            {v}
          </option>
        ))}
      </select>
    </label>
  );
}
export function Playback({ result, priv }: { result: Result; priv: boolean }) {
  const frames: Frame[] = result.data.trace.frames;
  const [idx, set] = useState(0),
    [playing, play] = useState(false),
    [layer, choose] = useState<Layer>("raw");
  const frame = frames[idx] || frames[0];
  useEffect(() => {
    set(0);
    play(false);
  }, [frames]);
  useEffect(() => {
    if (!playing) return;
    if (idx >= frames.length - 1) {
      play(false);
      return;
    }
    const timer = setTimeout(
      () => set((k) => k + 1),
      Math.min(900, Math.max(80, (frames[idx + 1].t - frame.t) * 100)),
    );
    return () => clearTimeout(timer);
  }, [idx, playing, frames]);
  const gap = idx > 0 && frames[idx - 1] && frame.t - frames[idx - 1].t > 20;
  return (
    <div>
      <GeoMap
        result={result}
        frames={frames}
        index={idx}
        layer={layer}
        privateTrip={priv}
      />
      <div className="panel pad">
        <div className="tabs">
          {(["raw", "clean", "kalman", "matched"] as Layer[]).map((k, n) => (
            <button
              key={k}
              disabled={!frames.some((f) => f[k])}
              aria-pressed={k === layer}
              onClick={() => choose(k)}
            >
              {["Raw GPS", "Cleaned", "Kalman", "HMM"][n]}
            </button>
          ))}
        </div>
        <div className="player">
          <button
            className="primary"
            aria-label={playing ? "Pause" : "Play"}
            onClick={() => {
              if (idx === frames.length - 1) set(0);
              play(!playing);
            }}
          >
            {playing ? <Pause /> : <Play />}
          </button>
          <input
            aria-label="Trip position"
            type="range"
            min="0"
            max={frames.length - 1}
            value={idx}
            onChange={(e) => {
              set(+e.target.value);
              play(false);
            }}
          />
          <b>{frame.t} s</b>
        </div>
        <small>
          {frame.at} ·{" "}
          {frame[layer]
            ? layer === "raw"
              ? "GPS radius " + meters(frame.accuracy)
              : layer === "kalman"
                ? "Estimated radius " + meters(frame.uncertainty)
                : layer === "matched"
                  ? "Estimated road position"
                  : "Retained fix"
            : "No position"}
          {frame.offline ? " · Network offline, device still recording" : ""}
        </small>
        {gap && (
          <div className="notice">
            Skipped {frame.t - frames[idx - 1].t} seconds without observations.
          </div>
        )}
      </div>
    </div>
  );
}
export function Lab(
  props: Props & { load: (r: Result | null) => void; allowed: boolean },
) {
  const { i, priv, result, load, allowed } = props,
    t = result.data.trace;
  const [msg, set] = useState("");
  const token = useRef<HTMLInputElement>(null),
    file = useRef<HTMLInputElement>(null),
    consent = useRef<HTMLInputElement>(null);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => {
    const cancel = () => pending.current?.abort();
    window.addEventListener("pagehide", cancel);
    return () => {
      cancel();
      window.removeEventListener("pagehide", cancel);
    };
  }, []);
  async function upload() {
    if (pending.current) return;
    const data = file.current?.files?.[0];
    if (
      !consent.current?.checked ||
      !data ||
      !token.current?.value ||
      data.size > 524288
    ) {
      set("Check consent, access token and file size.");
      return;
    }
    const controller = new AbortController();
    pending.current = controller;
    set("Processing…");
    try {
      const fmt = data.name.split(".").pop()?.toLowerCase();
      if (!["csv", "gpx", "geojson"].includes(fmt || "")) throw Error();
      const res = await fetch("/api/upload/" + fmt, {
        method: "POST",
        body: data,
        headers: {
          Authorization: "Bearer " + token.current.value,
          "X-Trip-Consent": "distance_audit",
          "X-Rate-Card": JSON.stringify(i.card),
        },
        signal: AbortSignal.any([
          controller.signal,
          AbortSignal.timeout(23000),
        ]),
      });
      if (res.status === 429) {
        set("Workers are busy. Please retry shortly.");
        return;
      }
      if (!res.ok) throw Error();
      const response = await res.json();
      if (controller.signal.aborted) return;
      load(response);
      set("");
    } catch {
      set("Unable to load trip. Check access, format and timestamps.");
    } finally {
      pending.current = null;
      if (token.current) token.current.value = "";
      if (file.current) file.current.value = "";
    }
  }
  return (
    <div className="split">
      <div>
        {t ? (
          <Playback result={result} priv={priv} />
        ) : (
          <div className="notice">
            No confirmed delivery to simulate. Reset or choose another scenario.
          </div>
        )}
      </div>
      <div>
        <section className="panel pad">
          <h2>Tracking laboratory</h2>
          {!priv && <Signal {...props} />}
          {i.signal === "outage" && !priv && (
            <p>
              Network offline from 30 to 70 seconds. Device GPS remains
              available. Playback shows the device view.
            </p>
          )}
          {t && (
            <>
              <div className="line">
                Fixes<b>{t.frames.length}</b>
              </div>
              <div className="line">
                GPS coverage<b>{percent(t.coverage)}</b>
              </div>
              {t.audit.missing.map((g: any, n: number) => (
                <p key={n}>
                  Missing from {g.start} to {g.end}. Distance unknown.
                </p>
              ))}
            </>
          )}
          <p>
            Playback steps through fixes and skips gaps. Kalman and HMM
            positions are estimates. The route line represents the plan.
          </p>
        </section>
        <section className="panel pad">
          <h2>Trip files</h2>
          {!allowed ? (
            <p>
              Uploads are disabled on this public demo. Consented GPX, CSV and
              GeoJSON files require a private deployment.
            </p>
          ) : priv ? (
            <button onClick={() => load(null)}>
              <Trash2 />
              Clear private trip
            </button>
          ) : (
            <>
              <label>
                Private access token
                <input type="password" ref={token} autoComplete="off" />
              </label>
              <label>
                Trip file · 512 KiB max
                <input type="file" ref={file} accept=".csv,.gpx,.geojson" />
              </label>
              <label>
                <input type="checkbox" ref={consent} /> I have consent for trip
                playback and distance auditing.
              </label>
              <button disabled={msg === "Processing…"} onClick={upload}>
                Process in memory
              </button>
              <p role="status">{msg}</p>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
export function Audit(props: Props) {
  const { result, i, patch, priv } = props,
    t = result.data.trace,
    p = t?.payout;
  const [draft, set] = useState(i.card);
  const currency: string = p?.currency ?? "INR",
    sign = currencySign(currency);
  const names = {
    base: `Base fee ${sign}`,
    threshold_m: "Slab limit (m)",
    first: `First slab ${sign}/km`,
    next: `After limit ${sign}/km`,
    wait_rate: `Waiting ${sign}/min`,
    wait_s: "Wait (seconds)",
    incentive: `Incentive ${sign}`,
    reported: `Reported ${sign}`,
  };
  return (
    <div className="two">
      <div>
        {t ? (
          <>
            <Distance trace={t} />
            <section className="panel pad">
              <h2>Payment comparison</h2>
              {["expected", "reported", "difference"].map((k) => (
                <div className="line" key={k}>
                  {label(k)}
                  <b>
                    {money(
                      k === "reported" ? i.card.reported : p[k + "_minor"],
                      currency,
                    )}
                  </b>
                </div>
              ))}
              <p>
                {label(p.status)} ·{" "}
                {p.reasons.map(label).join(", ") ||
                  "Expected minus reported, using " + label(t.basis)}
                . A difference alone does not establish wrongdoing.
              </p>
              {p.items?.map((x: any, n: number) => (
                <div className="line" key={n}>
                  {label(x.item)} · {x.detail}
                  <b>{money(x.amount_minor, currency)}</b>
                </div>
              ))}
              <p>
                Matched time {t.audit.matched_s.toFixed(1)} s · Inferred on
                roads {meters(t.audit.matched_inferred_m)} · Cleaned distance
                uncertainty {meters(t.audit.uncertainty_m)}
              </p>
            </section>
          </>
        ) : (
          <p className="notice">
            No delivery trace is available for this plan.
          </p>
        )}
      </div>
      <section className="panel pad">
        <h2>Illustrative rate card</h2>
        <p>
          Delivery leg only · 95% minimum coverage · amounts sent in whole minor
          units of {currency}
        </p>
        {priv ? (
          <p>
            Private trips use cleaned GPS. Clear this trip and update the card
            before uploading again.
          </p>
        ) : (
          <>
            <Signal {...props} />
            <form
              onSubmit={(e) => {
                e.preventDefault();
                patch({ card: draft });
              }}
            >
              <label>
                Distance basis
                <select
                  value={draft.basis}
                  onChange={(e) => set({ ...draft, basis: e.target.value })}
                >
                  <option value="matched_network">HMM matched</option>
                  <option value="cleaned_gps">Cleaned GPS</option>
                </select>
              </label>
              <div className="fields">
                {Object.entries(names).map(([key, name]) => {
                  const unit =
                    key === "wait_s" || key === "threshold_m"
                      ? 1
                      : minorPerUnit(currency);
                  return (
                    <label key={key}>
                      {name}
                      <input
                        type="number"
                        required
                        min={key === "threshold_m" ? 1 : 0}
                        max={key === "threshold_m" ? 50000 : 10000000 / unit}
                        step={1 / unit}
                        defaultValue={
                          Number(i.card[key as keyof typeof i.card]) / unit
                        }
                        onChange={(e) =>
                          set({
                            ...draft,
                            [key]: Math.round(+e.target.value * unit),
                          })
                        }
                      />
                    </label>
                  );
                })}
              </div>
              <button className="primary">Recalculate payout</button>
            </form>
          </>
        )}
      </section>
    </div>
  );
}
