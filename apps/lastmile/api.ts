import { createContext } from "react";
export type Point = [number, number];
export type Operation =
  | "validate_pin"
  | "rank_entrances"
  | "plan_route"
  | "process_trace"
  | "audit_trip"
  | "benchmark";
export type Frame = {
  t: number;
  at: string;
  raw: Point;
  clean: Point | null;
  matched: Point | null;
  kalman: Point | null;
  uncertainty: number;
  accuracy: number;
  offline: boolean;
};
export type Layer = "raw" | "clean" | "matched" | "kalman";
export type Result = {
  schema_version: "1.0";
  status: "ok" | "needs_confirmation" | "unavailable" | "error";
  data: Record<string, any>;
  geojson: GeoJSON.FeatureCollection;
  provenance: Record<string, any>;
  warnings: string[];
  metrics: Record<string, unknown>;
};
export const defaults = {
  scenario: "base",
  mode: "scooter",
  pickup: "auto",
  destination: "auto",
  address_id: "fixture",
  accuracy_m: 12,
  position: null as Point | null,
  signal: "clean",
  card: {
    base: 3000,
    threshold_m: 500,
    first: 800,
    next: 1000,
    wait_rate: 100,
    wait_s: 300,
    incentive: 0,
    reported: 4000,
    basis: "matched_network",
  },
};
export type Inputs = typeof defaults;
// Set by the server when a real map answers. Null means the fictional fixture.
export type Site = {
  dataset_id: string;
  bounds: [number, number, number, number];
  place: string;
  badge: string;
  graph: string;
  scenarios: Record<string, string>;
  pickups: Record<string, string>;
  destinations: Record<string, string>;
  scenario_address: Record<string, string>;
};
export type Basemap = GeoJSON.FeatureCollection & { attribution: string };
export type Place = { site: Site | null; base: Basemap | null };
export const PlaceContext = createContext<Place>({ site: null, base: null });
export async function request(
  operation: Operation,
  inputs: Inputs,
  signal: AbortSignal,
  dataset?: string,
): Promise<Result> {
  const body = {
    schema_version: "1.0",
    operation,
    dataset_id:
      dataset ??
      (operation === "benchmark"
        ? "last_mile_synthetic"
        : "neelkamal-fixture/1"),
    inputs,
    options: {},
  };
  const response = await fetch("/api/case", {
    method: "POST",
    body: JSON.stringify(body),
    headers: { "Content-Type": "application/json" },
    signal,
  });
  const result = await response.json();
  if (!response.ok || result.status === "error")
    throw Error(result.warnings?.[0] || "Request unavailable");
  if (
    result.schema_version !== "1.0" ||
    result.geojson?.type !== "FeatureCollection" ||
    !result.data ||
    !Array.isArray(result.warnings)
  )
    throw Error("Unsupported response. Check the integration contract.");
  return result;
}
export const label = (s: string) =>
  s?.replace(/[_-]/g, " ").replace(/^./, (t) => t.toUpperCase()) ||
  "Unavailable";
export const named = (x: { entrance_id: string; title?: string }) =>
  x.title ?? label(x.entrance_id);
export const meters = (m?: number | null) =>
  m == null ? "—" : Math.round(m) + " m";
export const percent = (v?: number) =>
  v == null ? "—" : (100 * v).toFixed(1).replace(/\.0$/, "") + "%";
const currencyFormat = (currency: string) =>
  new Intl.NumberFormat("en", {
    style: "currency",
    currency,
    currencyDisplay: "narrowSymbol",
  });
/** 100 for INR and USD, 1 for JPY, 1000 for KWD. */
export const minorPerUnit = (currency: string) =>
  10 ** (currencyFormat(currency).resolvedOptions().maximumFractionDigits ?? 2);
/** An amount in minor units, such as 4089 paise or 500 yen, in its own currency. */
export const money = (minor: number | null | undefined, currency: string) =>
  minor == null
    ? "—"
    : currencyFormat(currency).format(minor / minorPerUnit(currency));
/** The sign for field labels, such as ₹ or $. */
export const currencySign = (currency: string) =>
  currencyFormat(currency)
    .formatToParts(0)
    .find((part) => part.type === "currency")?.value ?? currency;
