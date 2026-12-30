import { useContext, useEffect, useRef, useState } from "react";
import {
  Crosshair,
  Layers,
  Maximize2,
  Minimize2,
  Store,
  Flag,
  Building2,
  Ban,
  MapPin,
  Navigation2,
} from "lucide-react";
import { renderToStaticMarkup } from "react-dom/server";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import {
  type Result,
  type Frame,
  type Point,
  type Layer,
  type Basemap,
  PlaceContext,
  label,
  meters,
} from "./api";

const latlng = ([x, y]: number[]): L.LatLngTuple => [y, x];
const xy = (x: number, y: number): L.LatLngTuple => [
  22.3 + y / 111195,
  73.2 + x / 102880,
];
const colors = {
  to_pickup: "#ec8825",
  delivery: "#007e73",
  walking: "#7456cb",
  alternate: "#607c9b",
  raw: "#cb5429",
  clean: "#008374",
  kalman: "#8543be",
  matched: "#2268cc",
};
const icons = {
  pickup: Store,
  gate: Flag,
  stop: Building2,
  closed: Ban,
  pin: MapPin,
  start: Navigation2,
};
type MapProps = {
  result: Result;
  onPin?: (point: Point) => void;
  detailed?: boolean;
  frames?: Frame[];
  index?: number;
  layer?: Layer;
  alternate?: boolean;
  privateTrip?: boolean;
};

// Original decorative land cover in the demo's metric frame. No tile requests.
function backdrop(map: L.Map) {
  const pane = map.createPane("illustration");
  pane.style.zIndex = "210";
  pane.style.pointerEvents = "none";
  const canvas = L.DomUtil.create("canvas", "", pane);
  const ctx = canvas.getContext("2d")!;
  const draw = () => {
    const size = map.getSize(),
      origin = map.containerPointToLayerPoint([0, 0]);
    L.DomUtil.setPosition(canvas, origin);
    canvas.width = size.x * 2;
    canvas.height = size.y * 2;
    canvas.style.width = size.x + "px";
    canvas.style.height = size.y + "px";
    const at = map.latLngToContainerPoint(xy(0, 0)),
      scale = 2 ** map.getZoom() / 144830;
    ctx.setTransform(2 * scale, 0, 0, 2 * scale, 2 * at.x, 2 * at.y);
    function rect(
      x: number,
      y: number,
      w: number,
      h: number,
      fill: string,
      r = 3,
    ) {
      ctx.beginPath();
      ctx.roundRect(x, -y - h, w, h, r);
      ctx.fillStyle = fill;
      ctx.fill();
    }
    function park(x: number, y: number, w: number, h: number) {
      rect(x, y, w, h, "#cde7ce", 10);
      for (let k = 0; k < Math.floor((w * h) / 500); k++) {
        ctx.beginPath();
        ctx.arc(
          x + 9 + ((k * 47) % (w - 16)),
          -y - 9 - ((k * k * 127) % (h - 16)),
          4 + (k % 5),
          0,
          Math.PI * 2,
        );
        ctx.fillStyle = k % 2 ? "#b7dcbe" : "#b1d7b6";
        ctx.fill();
      }
    }
    for (let x = -1000; x < 1000; x += 100)
      for (let y = -600; y < 1200; y += 100) {
        if (x === -100 || x === 0 || x === 100 || x === -200) continue;
        rect(x + 4, y + 4, 90, 90, "#e4e6df", 6);
        for (let k = 0; k < 6; k++)
          rect(
            x + 10 + (k % 3) * 27,
            y + 10 + Math.floor(k / 3) * 41,
            17 + ((x + y + k * 7) % 7),
            25 + (k % 2) * 9,
            "#d7dbd4",
          );
      }
    for (const [a, b] of [
      [-195, -20],
      [20, 50],
      [70, 136],
      [165, 194],
    ]) {
      for (let y = -100; y < 800; y += 50)
        for (let x = a; x < b - 12; x += 34) {
          if (
            y === 200 ||
            y === 500 ||
            y === 350 ||
            (a < 0 && y >= 250 && y < 400)
          )
            continue;
          rect(x, y + 8, Math.min(b - x, 26), 32, "#e2e4dd");
          rect(
            x + 2,
            y + 10,
            Math.min(b - x, 26) - 5,
            14 + ((x + y) % 9),
            "#d6dad3",
          );
        }
    }
    park(-193, 222, 122, 49);
    park(218, 308, 153, 174);
    park(-394, 410, 172, 135);
    park(25, 76, 102, 92);
    park(-184, 550, 150, 119);
    park(-393, 22, 150, 162);
    rect(-199, 280, 174, 119, "#e0ebde", 10);
    for (const x of [-165, -105, -55]) {
      rect(x, 319, 30, 37, "#c1cfc8");
      rect(x + 3, 323, 24, 32, "#ced9d3");
    }
    rect(81, 407, 55, 46, "#f1dbbf");
    for (const [width, color] of [
      [47, "#d7e9db"],
      [29, "#abd9e9"],
    ] as const) {
      ctx.beginPath();
      ctx.moveTo(-505, -850);
      ctx.bezierCurveTo(-220, -370, -585, -300, -393, -95);
      ctx.bezierCurveTo(-286, 5, -270, -117, 45, -21);
      ctx.lineTo(620, 320);
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.stroke();
    }
  };
  map.on("moveend resize zoomend", draw);
  draw();
}
type Marker = (
  at: L.LatLngTuple,
  kind: keyof typeof icons,
  title: string,
  side?: string,
) => void;
// The delivery itself, not the whole city: routes, gates, the pin and its building.
function realBounds(result: Result, pinOnly: boolean) {
  const bounds = L.latLngBounds([]);
  const roles = pinOnly
    ? ["footprint", "customer_pin", "pin_offer", "entrance"]
    : ["to_pickup", "delivery", "walking", "footprint", "entrance"];
  for (const f of result.geojson.features)
    if (roles.includes(f.properties?.role))
      bounds.extend(L.geoJSON(f).getBounds());
  return bounds;
}
// Real streets and outlines on one canvas. Loaded from this server, never from tiles.
function drawBase(m: L.Map, base: Basemap, names: boolean, mode?: string) {
  const renderer = L.canvas({ padding: 0.3 });
  const walk = ["footway", "path", "steps", "pedestrian"];
  const main = ["primary", "secondary", "tertiary", "trunk"];
  const streets = base.features.filter((f) => f.properties?.role === "street");
  const add = (features: GeoJSON.Feature[], style: (p: any) => L.PathOptions) =>
    L.geoJSON({ type: "FeatureCollection", features } as any, {
      style: (f) => ({ renderer, ...style(f!.properties) }),
      interactive: false,
    }).addTo(m);
  add(
    base.features.filter((f) => f.properties?.role === "building"),
    () => ({
      color: "#cfd4cb",
      weight: 0.7,
      fillColor: "#dde0d8",
      fillOpacity: 1,
    }),
  );
  const width = (kind: string) =>
    walk.includes(kind) ? 1.5 : main.includes(kind) ? 7 : 4;
  add(streets, (p) => ({ color: "#bcc4bd", weight: width(p.kind) + 1.5 }));
  add(streets, (p) => ({
    color: main.includes(p.kind) ? "#fff2cd" : "#fff",
    weight: width(p.kind),
  }));
  if (mode)
    add(
      streets.filter((f) => f.properties!.barred.includes(mode)),
      () => ({ color: "#c55347", weight: 2.5, dashArray: "4 5" }),
    );
  if (!names) return;
  // One label per named street, on its longest piece.
  const longest = new Map<string, [number, L.LatLng]>();
  for (const f of streets) {
    const name = f.properties!.name;
    if (!name) continue;
    const line = (f.geometry as GeoJSON.LineString).coordinates.map((c) =>
      L.latLng(c[1], c[0]),
    );
    const length = line[0].distanceTo(line[line.length - 1]);
    if (length > (longest.get(name)?.[0] ?? 0))
      longest.set(name, [length, L.latLngBounds(line).getCenter()]);
  }
  const placed: L.Point[] = [];
  for (const [name, [, at]] of [...longest].sort((a, b) => b[1][0] - a[1][0])) {
    const point = m.latLngToLayerPoint(at);
    if (
      placed.some(
        (o) => Math.abs(o.x - point.x) < 135 && Math.abs(o.y - point.y) < 20,
      )
    )
      continue;
    placed.push(point);
    const text = document.createElement("div");
    text.textContent = name;
    L.marker(at, {
      interactive: false,
      keyboard: false,
      zIndexOffset: -2000,
      icon: L.divIcon({
        className: "roadLabel",
        iconSize: [130, 16],
        html: text,
      }),
    }).addTo(m);
  }
}
function drawStops(
  features: any[],
  paths: any[],
  plan: any,
  pinPage: boolean,
  marker: Marker,
) {
  const shut = (plan.dropoff.eliminated as any[])
    .filter((e) => e.reasons.includes("reported_closed"))
    .map((e) => e.entrance_id);
  for (const f of features.filter((f) => f.properties.role === "entrance")) {
    const { id, title } = f.properties,
      closed = shut.includes(id);
    marker(
      latlng(f.geometry.coordinates),
      closed ? "closed" : "gate",
      closed ? title + " · Closed" : title,
      "bottom",
    );
  }
  if (pinPage) return;
  const first = (role: string) =>
    paths.find((x) => x.properties.role === role)?.geometry.coordinates;
  const [ride, start, walk] = ["delivery", "to_pickup", "walking"].map(first);
  if (ride) marker(latlng(ride[0]), "pickup", "Pickup");
  if (start) marker(latlng(start[0]), "start", "Start");
  if (walk) marker(latlng(walk.at(-1)), "stop", "Building");
}
export function GeoMap({
  result,
  onPin,
  detailed,
  frames,
  index = 0,
  layer = "raw",
  alternate,
  privateTrip,
}: MapProps) {
  const host = useRef<HTMLDivElement>(null),
    map = useRef<L.Map | null>(null),
    reset = useRef(() => {}),
    cursor = useRef<L.LayerGroup | null>(null);
  const { site, base } = useContext(PlaceContext);
  const real = !!site && !privateTrip;
  const mode = result.data.mode;
  const [streets, setStreets] = useState(true),
    [large, setLarge] = useState(false);
  const action = useRef(onPin);
  action.current = onPin;
  useEffect(() => {
    const m = (map.current = L.map(host.current!, {
      zoomSnap: 0.1,
      minZoom: privateTrip ? 1 : real ? 13 : 15,
      maxZoom: 21,
      scrollWheelZoom: false,
      attributionControl: false,
      zoomControl: false,
      zoomAnimation: false,
      trackResize: false,
      fadeAnimation: false,
      markerZoomAnimation: false,
    }));
    L.control.zoom({ position: "bottomright" }).addTo(m);
    L.control.scale({ imperial: false, position: "bottomleft" }).addTo(m);
    m.on("click", (e) => {
      if (site) {
        const [west, south, east, north] = site.bounds;
        if (!L.latLngBounds([south, west], [north, east]).contains(e.latlng))
          return;
      }
      if (action.current)
        action.current([+e.latlng.lng.toFixed(6), +e.latlng.lat.toFixed(6)]);
    });
    reset.current = () => {
      if (privateTrip && frames) {
        m.fitBounds(L.latLngBounds(frames.map((f) => latlng(f.raw))), {
          padding: [36, 36],
          animate: false,
          maxZoom: 19,
        });
        return;
      }
      const bounds = real
        ? realBounds(result, !!onPin)
        : L.latLngBounds([xy(-245, 88), xy(196, 515)]);
      if (onPin) bounds.extend(latlng(result.data.pin));
      if (frames) frames.forEach((f) => bounds.extend(latlng(f.raw)));
      m.fitBounds(bounds, { padding: [35, 40], animate: false });
    };
    reset.current();
    if (!privateTrip) {
      if (!real) backdrop(m);
      else if (base) drawBase(m, base, streets, detailed ? mode : undefined);
      const features = result.geojson.features as any[];
      const roads = features.filter((x) => x.properties.role === "street");
      for (const casing of [true, false])
        for (const road of roads) {
          const p = road.properties,
            walk = ["walkway", "footpath", "stairs", "lift"].includes(p.kind);
          const width = walk
            ? 3
            : p.kind === "flyover"
              ? 12
              : p.kind === "arterial"
                ? 9
                : 8;
          const stroke = casing
            ? "#c6ccc6"
            : walk
              ? "#faf9f2"
              : p.kind === "arterial"
                ? "#fff2cd"
                : "#fff";
          const el = L.polyline(road.geometry.coordinates.map(latlng), {
            color: stroke,
            weight: width + (casing ? 2 : 0),
            dashArray: walk ? "3 4" : undefined,
            interactive: !casing,
          }).addTo(m);
          if (!casing) {
            const tip = document.createElement("span");
            tip.textContent =
              (p.name || label(p.id)) +
              " · " +
              label(p.access) +
              (p.access === "allowed" ? "" : " · " + label(p.reason));
            el.bindTooltip(tip);
            if (detailed && p.access === "prohibited" && !walk)
              L.polyline(el.getLatLngs() as L.LatLng[], {
                color: "#c55347",
                weight: 3,
                dashArray: "4 5",
              }).addTo(m);
          }
        }
      if (streets && !real) {
        for (const [x, y, name, angle] of [
          [-113, 498, "Mill Road", 0],
          [-242, 352, "West Lane", -90],
          [-105, 200, "Lotus Flyover", 0],
          [45, 178, "Banyan Road", -90],
          [83, 333, "Kite Galli", 0],
          [190, 412, "Tamarind Lane", -90],
          [-121, 426, "NEELKAMAL", 0],
          [282, 253, "KITE NAGAR", 0],
          [-282, 126, "Garden", 0],
        ] as const) {
          L.marker(xy(x, y), {
            interactive: false,
            keyboard: false,
            zIndexOffset: -2000,
            icon: L.divIcon({
              className: "roadLabel",
              iconSize: [120, 16],
              html:
                '<div style="transform:rotate(' +
                angle +
                'deg)">' +
                name +
                "</div>",
            }),
          }).addTo(m);
        }
      }
      if (onPin || real)
        for (const f of features.filter(
          (f) => f.properties.role === "footprint",
        ))
          L.geoJSON(f, {
            style: {
              color: "#007e73",
              weight: 1.5,
              dashArray: "4 3",
              fillOpacity: 0.12,
            },
            interactive: false,
          }).addTo(m);
      if (onPin)
        for (const f of features.filter(
          (f) => f.properties.role === "pin_offer",
        ))
          L.circleMarker(latlng(f.geometry.coordinates), {
            radius: 13,
            color: "#2463ce",
            weight: 2,
            dashArray: "3 4",
            fill: false,
            interactive: false,
          }).addTo(m);
      const paths = features.filter((f) =>
        ["to_pickup", "delivery", "walking"].includes(f.properties.role),
      );
      if (alternate && result.data.alternatives?.length)
        paths.push(result.data.alternatives[0].geometry);
      for (const path of paths) {
        const role = path.properties.role as keyof typeof colors,
          coords = path.geometry.coordinates.map(latlng);
        const muted = !!frames || (alternate && role === "delivery");
        L.polyline(coords, {
          color: "white",
          weight: 9,
          opacity: muted ? 0.35 : 0.94,
          interactive: false,
        }).addTo(m);
        L.polyline(coords, {
          color: colors[role],
          weight: role === "walking" ? 4 : 5.5,
          opacity: muted ? 0.35 : 1,
          dashArray: role === "walking" ? "4 7" : undefined,
          interactive: false,
        }).addTo(m);
      }
      function marker(
        loc: L.LatLngTuple,
        kind: keyof typeof icons,
        title: string,
        side = "top",
      ) {
        const Icon = icons[kind];
        const html = renderToStaticMarkup(
          <>
            <Icon size={16} strokeWidth={2.5} />
            <span className={side}>{title}</span>
          </>,
        );
        L.marker(loc, {
          title,
          icon: L.divIcon({
            className: "poi " + kind,
            iconSize: [30, 30],
            html,
          }),
          interactive: false,
          keyboard: false,
          zIndexOffset: 500,
        }).addTo(m);
      }
      const entrance = (id: string) =>
        features.find((f) => f.properties.id === id)?.geometry.coordinates;
      const p = result.data.plan;
      if (!frames) {
        if (real) {
          drawStops(features, paths, p, !!onPin, marker);
        } else if (p.pickup?.selected)
          marker(
            latlng(entrance(p.pickup.selected.entrance_id)),
            "pickup",
            "Tawa Junction",
          );
        if (!real) {
          const closed = p.dropoff?.eliminated?.some(
            (e: any) =>
              e.entrance_id === "west-gate" &&
              e.reasons.includes("reported_closed"),
          );
          marker(
            latlng(entrance("west-gate")),
            closed ? "closed" : "gate",
            closed ? "West · Closed" : "West gate",
            "bottom",
          );
          marker(
            latlng(entrance("east-gate")),
            "gate",
            "East gate",
            detailed ? "top" : "bottom",
          );
          const end = paths.find((x) => x.properties.role === "walking");
          if (end && !onPin)
            marker(
              latlng(end.geometry.coordinates.at(-1)),
              "stop",
              "Tower " + p.final_stop.building_id.at(-1).toUpperCase(),
            );
          const start = paths.find((x) => x.properties.role === "to_pickup");
          if (start && !onPin)
            marker(latlng(start.geometry.coordinates[0]), "start", "Start");
          if (detailed) {
            marker(xy(0, 260), "closed", "Divider", "right");
            marker(xy(0, 500), "closed", "Turn ban");
          }
        }
        if (onPin) {
          const pos = latlng(result.data.pin);
          L.circle(pos, {
            radius: result.data.accuracy_m,
            color: "#2463ce",
            fillOpacity: 0.18,
            interactive: false,
          }).addTo(m);
          marker(pos, "pin", "Pin", real ? "right" : "top");
        }
      }
    }
    if (frames) {
      // Points only. Never draw a line across missing time or unobserved movement.
      for (const f of frames) {
        const pt = f[layer];
        if (pt)
          L.circleMarker(latlng(pt), {
            radius: 3.1,
            color: "white",
            weight: 0.8,
            fillColor: colors[layer],
            fillOpacity: 1,
          })
            .bindTooltip(f.t + " s · " + label(layer))
            .addTo(m);
      }
      cursor.current = L.layerGroup().addTo(m);
    }
    const ro = new ResizeObserver(() => {
      if (map.current !== m) return;
      m.invalidateSize();
      reset.current();
    });
    ro.observe(host.current!);
    return () => {
      ro.disconnect();
      map.current = null;
      m.off("moveend resize zoomend");
      m.remove();
      cursor.current = null;
    };
  }, [
    result,
    streets,
    frames,
    layer,
    alternate,
    detailed,
    privateTrip,
    !!onPin,
    site,
    base,
  ]);
  const current = frames?.[index];
  useEffect(() => {
    const group = cursor.current;
    if (!group || !current) return;
    group.clearLayers();
    const pt = current[layer];
    if (!pt) return;
    const radius =
      layer === "kalman"
        ? current.uncertainty
        : layer === "raw"
          ? current.accuracy
          : null;
    if (radius)
      L.circle(latlng(pt), { radius, color: colors[layer], weight: 1 }).addTo(
        group,
      );
    L.circleMarker(latlng(pt), {
      radius: 7,
      fillColor: colors[layer],
      fillOpacity: 1,
      color: "white",
      weight: 3,
    })
      .addTo(group)
      .bindTooltip(current.t + " s · " + meters(radius));
  }, [current, layer, streets, frames, result]);
  return (
    <section
      className={"panel mapPanel " + (large ? "enlarged" : "")}
      onKeyDown={(e) => {
        if (e.key === "Escape") setLarge(false);
      }}
    >
      <div className="row paneltitle">
        <h2>
          {frames ? "Trip playback" : onPin ? "Customer location" : "Route map"}
        </h2>
        <div className="tools">
          {!privateTrip && (
            <button onClick={() => setStreets(!streets)} aria-pressed={streets}>
              <Layers />
              Labels
            </button>
          )}
          <button
            aria-label="Fit route"
            title="Fit route"
            onClick={() => reset.current()}
          >
            <Crosshair />
          </button>
          <button
            aria-label={large ? "Close expanded map" : "Expand map"}
            onClick={() => setLarge(!large)}
          >
            {large ? <Minimize2 /> : <Maximize2 />}
          </button>
        </div>
      </div>
      <div
        className={"map " + (onPin ? "choose" : "")}
        ref={host}
        role="region"
        aria-label="Interactive geographic map"
      />
      <div className="legend">
        {frames ? (
          <span>
            <i style={{ background: colors[layer] }} />
            {layer === "raw"
              ? "GPS fixes"
              : layer === "clean"
                ? "Cleaned fixes"
                : layer === "matched"
                  ? "HMM estimates"
                  : "Kalman estimates"}
          </span>
        ) : (
          <>
            <span>
              <i style={{ background: colors.to_pickup }} />
              To pickup
            </span>
            <span>
              <i />
              Delivery
            </span>
            <span>
              <i className="walk" />
              Walk
            </span>
          </>
        )}
        <small>
          {privateTrip
            ? "Private · no basemap"
            : !real
              ? "OpenTrace ML · Fictional map"
              : null}
          {real && (
            <a
              href="https://www.openstreetmap.org/copyright"
              target="_blank"
              rel="noreferrer"
            >
              {base?.attribution ?? result.provenance.attribution}
            </a>
          )}
        </small>
      </div>
    </section>
  );
}
