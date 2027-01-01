import { useContext, useMemo, useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  Route,
  MapPin,
  LayoutDashboard,
  Navigation,
  RadioTower,
  Wallet,
  ChartColumn,
  BookOpen,
  Database,
  ArrowRight,
  ChevronRight,
  RotateCcw,
  ShieldCheck,
  Store,
  Flag,
  Building2,
  Footprints,
  ScanLine,
  CheckCircle2,
  Menu,
  X,
  GitFork,
  Waypoints,
  MapPinned,
  AlertTriangle,
} from "lucide-react";
import "@fontsource-variable/inter";
import "./style.css";
import { GeoMap } from "./Map";
import { Bench, Distance, MapBench } from "./Charts";
import { Lab, Audit } from "./Lab";
import {
  request,
  defaults,
  type Inputs,
  type Operation,
  type Result,
  type Site,
  type Basemap,
  PlaceContext,
  label,
  named,
  meters,
  percent,
} from "./api";

const pages = [
  "Overview",
  "Pin intelligence",
  "Route planner",
  "Navigation",
  "GPS laboratory",
  "Payout auditor",
  "ML benchmarks",
];
const icons = [
  LayoutDashboard,
  MapPin,
  Route,
  Navigation,
  RadioTower,
  Wallet,
  ChartColumn,
];
const ops: Operation[] = [
  "plan_route",
  "validate_pin",
  "plan_route",
  "rank_entrances",
  "process_trace",
  "audit_trip",
  "benchmark",
];
const scenarios = {
  base: "Standard delivery",
  u_turn_blocked: "Blocked U-turn",
  conflicting_address: "Conflicting address",
  expired_gate_report: "Expired gate report",
  u_turn_blocked_expired_report: "Blocked turn + stale report",
  lift_outage: "Lift outage",
  tower_c: "Unknown interior",
};
const modes = {
  scooter: "Scooter",
  motorcycle: "Motorcycle",
  car: "Car",
  walking: "Walking",
};
const docs =
  "https://github.com/vrajpatell/opentrace-ml/blob/feature/huggingface-lastmile-dashboard/docs/LAST_MILE_APP.md";
type Props = { result: Result; i: Inputs; patch: (v: Partial<Inputs>) => void };
function Kpis({ result }: { result: Result }) {
  const { plan: p, trace: t } = result.data;
  const vals = [
    [
      Route,
      "Delivery distance",
      meters(p.delivery_path?.distance_m),
      p.delivery_path ? "Pickup to gate" : "No confirmed ride",
    ],
    [
      RadioTower,
      "GPS coverage",
      percent(t?.coverage),
      t ? t.frames.length + " simulated fixes" : "No recording",
    ],
    [
      ShieldCheck,
      "Gate decision",
      p.dropoff?.selected ? label(p.dropoff.status) : "Review",
      p.dropoff?.selected ? named(p.dropoff.selected) : "No gate selected",
    ],
    [
      ScanLine,
      "Distance difference",
      t && t.audit.matched_m != null
        ? (t.audit.matched_m >= t.audit.planned_m ? "+" : "") +
          meters(t.audit.matched_m - t.audit.planned_m)
        : "—",
      "HMM minus plan",
    ],
  ] as const;
  return (
    <div className="kpis">
      {vals.map(([Icon, title, v, desc], idx) => (
        <div className="panel stat" key={title}>
          <div className="row">
            <span>{title}</span>
            <div className={"square tone" + idx}>
              <Icon />
            </div>
          </div>
          <strong>{v}</strong>
          <small>{desc}</small>
        </div>
      ))}
    </div>
  );
}
function Steps({ result, go }: { result: Result; go?: (p: number) => void }) {
  const { site } = useContext(PlaceContext);
  const p = result.data.plan,
    gate = p.dropoff?.selected,
    walk = p.walking_path;
  const steps = [
    [
      Store,
      site ? "Example pickup" : "Restaurant pickup",
      p.pickup?.selected ? named(p.pickup.selected) : "No approved door",
      p.pickup_path,
    ],
    [
      Flag,
      "Society entrance",
      gate ? named(gate) : "Check access",
      p.delivery_path,
    ],
    [
      Footprints,
      "Internal walk",
      walk
        ? walk.portions.some((v: any) => v.edge_id.startsWith("stairs"))
          ? "Via stairs"
          : walk.portions.some((v: any) => v.edge_id.startsWith("lift"))
            ? "Via lift"
            : site
              ? "On mapped paths"
              : "Walk to lobby"
        : "No verified path",
      walk,
    ],
    [
      Building2,
      "Handoff",
      gate?.walk_target
        ? label(gate.walk_target)
            .replace("Tower b 4", "Tower B · Floor 4")
            .replace("Tower a", "Tower A")
        : site && walk
          ? "Agree the last steps with the customer"
          : gate
            ? "Stop at gate"
            : "Pending confirmation",
      null,
    ],
  ] as const;
  return (
    <section className="panel steps pad">
      <div className="row">
        <h2>Delivery steps</h2>
        <span className={"badge " + (result.status === "ok" ? "good" : "warn")}>
          {result.status === "ok" ? (
            <>
              <CheckCircle2 />
              Permitted
            </>
          ) : (
            "Review"
          )}
        </span>
      </div>
      <ol>
        {steps.map(([Icon, title, desc, path], n) => (
          <li key={title}>
            <div className={"square tone" + [3, 0, 1, 2][n]}>
              <Icon />
            </div>
            <div>
              <b>{title}</b>
              <small>{desc}</small>
            </div>
            <b>{path && meters(path.distance_m)}</b>
          </li>
        ))}
      </ol>
      {go ? (
        <button className="primary" onClick={() => go(2)}>
          Explore routes <ArrowRight />
        </button>
      ) : (
        <p>
          {result.data.gate_check_at
            ? "Gate checked for " +
              result.data.gate_check_at.slice(11, 16) +
              " IST using assumed speeds."
            : site
              ? "Gate hours are not mapped here."
              : "Gate timing unavailable."}{" "}
          No reliable ETA.
        </p>
      )}
    </section>
  );
}
function Decisions({ result }: { result: Result }) {
  const p = result.data.plan;
  return (
    <section className="panel pad">
      <h2>Access evidence</h2>
      <p>
        Confidence comes from the access rules. No calibrated entrance
        probability is available.
      </p>
      {[p.pickup, p.dropoff].map(
        (d, n) =>
          d && (
            <div key={n}>
              <h3>
                {n ? "Drop-off" : "Pickup"} · {label(d.status)}
              </h3>
              {[...d.ranked, ...d.unconfirmed, ...d.eliminated].map(
                (x: any) => (
                  <div key={x.entrance_id} className="line">
                    <span>
                      {named(x)}
                      {x.ride_m != null && " · " + meters(x.ride_m)}
                    </span>
                    <b>{x.reasons.map(label).join(", ") || label(x.state)}</b>
                  </div>
                ),
              )}
            </div>
          ),
      )}
      <p>{p.dropoff?.reasons.map(label).join(" · ")}</p>
    </section>
  );
}
function Pin({
  result,
  i,
  patch,
  addresses,
}: Props & { addresses: Record<string, string> }) {
  const { site } = useContext(PlaceContext);
  const d = result.data,
    c = d.plan.pin_check;
  const [text, set] = useState(addresses[i.address_id] || addresses.en || ""),
    [warning, warn] = useState("");
  useEffect(() => {
    set(
      addresses[i.address_id] ||
        addresses[site?.scenario_address[i.scenario] ?? ""] ||
        addresses[
          i.scenario === "conflicting_address"
            ? "conflict"
            : i.scenario === "tower_c"
              ? "c"
              : "en"
        ] ||
        "",
    );
  }, [addresses, site, i.scenario, i.address_id]);
  function submit() {
    const found = Object.keys(addresses).find(
      (k) => addresses[k].toLowerCase() === text.trim().toLowerCase(),
    );
    if (!found)
      warn(
        "No exact fixture match. Confirm the address or select an example. Free text stays in your browser.",
      );
    else warn("");
    patch({ address_id: found || "unknown" });
  }
  return (
    <>
      <div className="split">
        <GeoMap result={result} onPin={(position) => patch({ position })} />
        <section className="panel pad">
          <h2>Check a pin</h2>
          <p>
            Tap the map to place a test pin.{" "}
            {site
              ? "The pin is never moved. Dashed circles are places to offer the customer."
              : "Use fictional addresses only."}
          </p>
          <label>
            Written address
            <textarea
              rows={3}
              value={text}
              maxLength={200}
              onChange={(e) => set(e.target.value)}
            />
          </label>
          <div className="tabs">
            {Object.entries({
              en: "English",
              hi: "हिन्दी",
              gu: "ગુજરાતી",
              conflict: "Conflict",
            }).map(([k, v]) => (
              <button
                key={k}
                onClick={() => {
                  set(addresses[k]);
                  warn("");
                  patch({ address_id: k });
                }}
              >
                {v}
              </button>
            ))}
          </div>
          <label>
            68% uncertainty radius · {i.accuracy_m} m
            <input
              type="range"
              min="1"
              max="160"
              value={i.accuracy_m}
              onChange={(e) => patch({ accuracy_m: +e.target.value })}
            />
          </label>
          <button className="primary" onClick={submit}>
            Check address
          </button>
          {warning && <p role="alert">{warning}</p>}
          <h3>{label(c.status)}</h3>
          <small>
            {d.pin.map((x: number) => x.toFixed(6)).join(", ")} · lon, lat
          </small>
          <p>
            {[
              meters(c.distance_m) + " outside resolved footprint",
              ...c.reasons.map(label),
            ].join(" · ")}
          </p>
          {d.wrong_probability != null && (
            <p>
              Chance the customer meant another place{" "}
              <b>{percent(d.wrong_probability)}</b>. Tuned on simulated pins.
            </p>
          )}
          {d.address && (
            <p>
              Address read as{" "}
              {[d.address.locality, d.address.postal_code]
                .filter(Boolean)
                .join(", ") || "no known place"}
              .
            </p>
          )}
          {c.requires_confirmation && (
            <div className="notice">
              Please confirm the pin and entrance with the customer before
              proceeding.
            </div>
          )}
        </section>
      </div>
      <Decisions result={result} />
    </>
  );
}
const fixturePickups = {
  auto: "Tawa Junction · automatic",
  "tawa-service-door": "Service door",
  "tawa-dining-door": "Dining door",
};
const fixtureDestinations = {
  auto: "Neelkamal · best gate",
  "east-gate": "East gate",
  "west-gate": "West gate",
};
const options = (choices: Record<string, string>) =>
  Object.entries(choices).map(([k, v]) => (
    <option value={k} key={k}>
      {v}
    </option>
  ));
// What a permission rests on. Most Indian streets carry no access tag.
function RoadEvidence({ plan }: { plan: any }) {
  const ride = plan.delivery_path;
  return (
    <section className="panel pad">
      <h2>Road evidence</h2>
      {ride ? (
        <>
          <div className="line">
            Along<b>{ride.streets.join(", ") || "Unnamed streets"}</b>
          </div>
          <div className="line">
            Access stated on the map
            <b>{meters(ride.permission_basis_m.tagged ?? 0)}</b>
          </div>
          <div className="line">
            Assumed from the road type
            <b>{meters(ride.permission_basis_m.class_default ?? 0)}</b>
          </div>
          <div className="line">
            Road pieces to confirm<b>{ride.unconfirmed}</b>
          </div>
          <div className="line">
            Stopping concerns
            <b>{ride.stop_concerns.map(label).join(", ") || "None mapped"}</b>
          </div>
          <p>
            Turn bans are only partly mapped. Road signs and riders on the spot
            always come first.
          </p>
        </>
      ) : (
        <p>No permitted ride is known, so none is shown.</p>
      )}
    </section>
  );
}
function Routes({ result, i, patch }: Props) {
  const { site } = useContext(PlaceContext);
  const d = result.data;
  const [alt, set] = useState(false);
  useEffect(() => set(false), [i]);
  return (
    <>
      <div className="split">
        <GeoMap result={result} detailed alternate={alt} />
        <section className="panel pad">
          <h2>Route comparison</h2>
          <label>
            Pickup
            <select
              value={i.pickup}
              onChange={(e) => patch({ pickup: e.target.value })}
            >
              {options(site?.pickups ?? fixturePickups)}
            </select>
          </label>
          <label>
            Destination
            <select
              value={i.destination}
              onChange={(e) => patch({ destination: e.target.value })}
            >
              {options(site?.destinations ?? fixtureDestinations)}
            </select>
          </label>
          <div className="modes">
            {Object.entries(modes).map(([k, v]) => (
              <button
                key={k}
                aria-pressed={i.mode === k}
                onClick={() => patch({ mode: k })}
              >
                {v}
                <b>
                  {meters(d.modes[k].distance_m) === "—"
                    ? "No route"
                    : meters(d.modes[k].distance_m)}
                </b>
              </button>
            ))}
          </div>
          {!site && (
            <div className="line">
              Unrestricted graph<b>{meters(d.unrestricted_m)}</b>
            </div>
          )}
          <div className="line">
            Shortest permitted ride
            <b>{meters(d.plan.delivery_path?.distance_m)}</b>
          </div>
          {d.alternatives.length > 0 && (
            <button aria-pressed={alt} onClick={() => set(!alt)}>
              {alt ? "Hide" : "Show"} alternate ·{" "}
              {meters(d.alternatives[0].distance_m)}
            </button>
          )}
          <p>
            {!site && "Unrestricted length ignores access and turns. "}
            Red dashes mark prohibited {site ? "streets" : "edges"}. No measured
            speeds for an ETA.
          </p>
        </section>
      </div>
      <div className="two">
        <Decisions result={result} />
        {site ? (
          <RoadEvidence plan={d.plan} />
        ) : (
          <section className="panel pad">
            <h2>Rejected movements</h2>
            <p>
              Lotus Flyover crosses above Banyan Road without a junction. Mill
              Road has a U-turn ban.
            </p>
            {d.blocked.map((x: any, n: number) => (
              <div key={n} className="line">
                {label(x.edge_id)}
                <b>{label(x.reason)}</b>
              </div>
            ))}
          </section>
        )}
      </div>
    </>
  );
}
function App() {
  const [page, nav] = useState(0),
    [i, change] = useState(defaults),
    [menu, toggle] = useState(false);
  const [config, configure] = useState<any>({ addresses: {} }),
    [answer, save] = useState<Result | null>(null),
    [secret, load] = useState<Result | null>(null),
    [base, draw] = useState<Basemap | null>(null);
  const site: Site | null = config.site ?? null;
  const place = useMemo(() => ({ site, base }), [site, base]);
  const [loadedPage, mark] = useState(-1);
  const [busy, wait] = useState(true),
    [err, error] = useState(""),
    [revision, retry] = useState(0);
  const priv = !!secret;
  function go(n: number) {
    toggle(false);
    if (n !== 4 && n !== 5) load(null);
    nav(n);
    window.scrollTo(0, 0);
  }
  function patch(v: Partial<Inputs>) {
    change({ ...i, ...v });
  }
  useEffect(() => {
    fetch("/api/config")
      .then((r) => r.json())
      .then(configure)
      .catch(() => {
        error("Settings unavailable.");
        wait(false);
      });
  }, [revision]);
  useEffect(() => {
    if (!site) return;
    fetch("/api/basemap")
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then(draw)
      .catch(() => error("Street background unavailable."));
  }, [site?.dataset_id]);
  useEffect(() => {
    if (!secret) return;
    const clear = () => load(null),
      timer = setTimeout(clear, 300000);
    window.addEventListener("pagehide", clear);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("pagehide", clear);
    };
  }, [secret]);
  useEffect(() => {
    if (priv) {
      wait(false);
      return;
    }
    // The settings decide which map a request is about.
    if (!config.engine) return;
    const abort = new AbortController();
    wait(true);
    error("");
    const timer = setTimeout(
      () =>
        request(ops[page], i, abort.signal, site?.dataset_id)
          .then((r) => {
            if (!abort.signal.aborted) {
              mark(page);
              save(r);
            }
          })
          .catch((e) => {
            if (!abort.signal.aborted) error(e.message);
          })
          .finally(() => {
            if (!abort.signal.aborted) wait(false);
          }),
      100,
    );
    return () => {
      clearTimeout(timer);
      abort.abort();
    };
  }, [page, i, revision, priv, config.engine, site?.dataset_id]);
  const result = secret || answer,
    d = result?.data;
  const props = { result: result!, i, patch, priv };
  const ok = priv || (loadedPage === page && !err && result);
  return (
    <PlaceContext.Provider value={place}>
      <div className="shell">
        <aside className={menu ? "open" : ""}>
          <div className="brand">
            <Waypoints />
            OpenTrace <span>ML</span>
            <button onClick={() => toggle(false)} aria-label="Close menu">
              <X />
            </button>
          </div>
          <small>Workspace</small>
          <nav>
            {pages.map((name, n) => {
              const Icon = icons[n];
              return (
                <button
                  key={n}
                  onClick={() => go(n)}
                  aria-current={page === n ? "page" : undefined}
                >
                  <Icon />
                  {name}
                </button>
              );
            })}
          </nav>
          <div className="asideFoot">
            <div>
              <Database />
              <div>
                <b>
                  {priv ? "Private trip" : site ? "Real map" : "Synthetic data"}
                </b>
                <small>
                  {priv
                    ? "Memory only"
                    : site
                      ? "Simulated trips"
                      : "Vadodara fixture"}
                </small>
              </div>
            </div>
            <a href={docs} target="_blank" rel="noreferrer">
              <BookOpen />
              Documentation
            </a>
          </div>
        </aside>
        <div className="workspace">
          <header>
            <div>
              <button aria-label="Menu" onClick={() => toggle(true)}>
                <Menu />
              </button>
              <MapPinned />
              Last-mile intelligence
              <ChevronRight />
              <b>{pages[page]}</b>
            </div>
            <span className="badge good">
              <i />
              {priv ? "Private session" : (site?.badge ?? "Synthetic demo")}
            </span>
          </header>
          <main aria-busy={busy}>
            <div className="heading row">
              <div>
                <h1>{page === 0 ? "Delivery overview" : pages[page]}</h1>
                <p>
                  {priv
                    ? "Consented trip · cleared after five minutes"
                    : page === 6
                      ? site
                        ? "Run now on the real map with simulated deliveries"
                        : "Offline evaluation · last_mile_synthetic.json"
                      : (site?.place ??
                        "Vadodara, Gujarat · Fictional neighbourhood")}
                </p>
              </div>
              {priv ? (
                <button onClick={() => load(null)}>Clear private trip</button>
              ) : (
                page !== 6 && (
                  <div className="tools">
                    <select
                      aria-label="Delivery scenario"
                      value={i.scenario}
                      onChange={(e) =>
                        change({ ...defaults, scenario: e.target.value })
                      }
                    >
                      {options(site?.scenarios ?? scenarios)}
                    </select>
                    <button
                      title="Reset demo"
                      aria-label="Reset demo"
                      onClick={() => change({ ...defaults })}
                    >
                      <RotateCcw />
                    </button>
                  </div>
                )
              )}
            </div>
            {!priv && err && (
              <div role="alert" className="notice">
                {err} <button onClick={() => retry(revision + 1)}>Retry</button>
              </div>
            )}
            {!priv && busy && !ok && (
              <div role="status" className="loading">
                Computing with OpenTrace ML…
              </div>
            )}
            {ok && result && d && (
              <>
                {result.warnings.length > 0 && (
                  <div className="notice">
                    {result.warnings
                      .map((w) => w.replace(/\.$/, "") + ".")
                      .join(" ")}
                  </div>
                )}
                {!priv && d.plan?.questions.length > 0 && (
                  <div className="notice">
                    <AlertTriangle />
                    {d.plan.questions.map(label).join(" · ")}.{" "}
                    {d.plan.final_stop?.complete === false
                      ? "Stop at the gate."
                      : "Check the scenario and available evidence."}
                  </div>
                )}
                {!priv &&
                ((page !== 6 && !d.plan) ||
                  (page === 6 && !d.entrance_ranking && !d.suites)) ? (
                  <section className="panel pad">
                    <h2>{label(result.status)}</h2>
                    <p>
                      Detailed dashboard fields are unavailable for this
                      backend.
                    </p>
                    <pre>{JSON.stringify(result, null, 2)}</pre>
                  </section>
                ) : (
                  <>
                    {page === 0 && (
                      <>
                        <Kpis result={result} />
                        <div className="split">
                          <GeoMap result={result} />
                          <Steps result={result} go={go} />
                        </div>
                        <div className="split">
                          {d.trace ? (
                            <Distance trace={d.trace} />
                          ) : (
                            <Decisions result={result} />
                          )}
                          <section className="panel pad">
                            <h2>Data & models</h2>
                            <div className="line">
                              Street graph<b>{site?.graph ?? "Neelkamal v1"}</b>
                            </div>
                            <div className="line">
                              Entrance ranking<b>Access rules</b>
                            </div>
                            <div className="line">
                              Tracking<b>Kalman + HMM</b>
                            </div>
                            <button onClick={() => go(6)}>
                              View benchmarks <ArrowRight />
                            </button>
                          </section>
                        </div>
                      </>
                    )}
                    {page === 1 && (
                      <Pin {...props} addresses={config.addresses} />
                    )}
                    {page === 2 && <Routes {...props} />}
                    {page === 3 && (
                      <>
                        <div className="split">
                          <GeoMap result={result} />
                          <Steps result={result} />
                        </div>
                        <div className="two">
                          {site ? (
                            <section className="panel pad">
                              <h2>After the gate</h2>
                              <div className="line">
                                Walk on mapped paths
                                <b>{meters(d.plan.walking_path?.distance_m)}</b>
                              </div>
                              <p>
                                {d.plan.walking_path
                                  ? "Paths inside the society are mapped but not confirmed as open to riders. Ask at the gate."
                                  : "No path beyond this point is known. Stop at the gate and ask the customer."}{" "}
                                No floor, lift or flat is mapped.
                              </p>
                            </section>
                          ) : (
                            <section className="panel pad">
                              <h2>Inside Neelkamal</h2>
                              <div className="tabs">
                                {["A", "B", "C"].map((x) => (
                                  <button
                                    key={x}
                                    onClick={() =>
                                      change({
                                        ...defaults,
                                        scenario:
                                          x === "C" ? "tower_c" : "base",
                                        address_id: x === "A" ? "a" : "fixture",
                                      })
                                    }
                                  >
                                    Tower {x}
                                  </button>
                                ))}
                              </div>
                              <p>
                                East gate hours 06:00–23:00 IST. No separate
                                wing data.
                              </p>
                              {d.plan.walking_path?.portions.map((v: any) => (
                                <div key={v.edge_id} className="line">
                                  {label(v.edge_id)}
                                  <b>{meters(v.end_m - v.start_m)}</b>
                                </div>
                              )) || (
                                <p>
                                  Interior unavailable. Ask for directions at a
                                  confirmed gate.
                                </p>
                              )}
                            </section>
                          )}
                          <Decisions result={result} />
                        </div>
                      </>
                    )}
                    {page === 4 && (
                      <Lab {...props} allowed={config.private} load={load} />
                    )}
                    {page === 5 && (
                      <Audit
                        key={JSON.stringify([i.card, i.scenario, priv])}
                        {...props}
                      />
                    )}
                    {page === 6 &&
                      (d.suites ? <MapBench b={d.suites} /> : <Bench b={d} />)}
                  </>
                )}
                <footer>
                  <GitFork />
                  {result.provenance.source} ·{" "}
                  {priv ? "No persistent storage" : "Field accuracy unknown"}
                </footer>
              </>
            )}
          </main>
        </div>
      </div>
    </PlaceContext.Provider>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
