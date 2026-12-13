package opentrace

import (
	"math"
	"testing"
)

func TestScoreRoute(t *testing.T) {
	t.Parallel()
	score, err := ScoreRoute(RouteSignals{
		RouteID: "route-a", DistanceMeters: 1200, ShortestDistanceMeters: 1000,
		Potholes: 2, OtherHazards: 1, TrafficRatio: .4, UnmatchedRatio: .25,
	})
	if err != nil {
		t.Fatal(err)
	}
	if score.ReliabilityScore != 56 || score.Penalties.Damage != 17 || score.Penalties.Detour != 10 {
		t.Fatalf("score = %#v", score)
	}
	if _, err := ScoreRoute(RouteSignals{RouteID: "bad"}); err == nil {
		t.Fatal("expected invalid distances")
	}
}

func TestScoreRouteWithWeightsMatchesDefaultsAndPython(t *testing.T) {
	signals := RouteSignals{
		RouteID: "weighted", DistanceMeters: 1100, ShortestDistanceMeters: 1000,
		Potholes: 2, OtherHazards: 1, TrafficRatio: 0.5, UnmatchedRatio: 0.25,
	}
	defaults, err := ScoreRoute(signals)
	if err != nil {
		t.Fatal(err)
	}
	same, err := ScoreRouteWithWeights(signals, DefaultRouteScoreWeights())
	if err != nil || same != defaults {
		t.Fatalf("default weights changed the score: %+v vs %+v (%v)", same, defaults, err)
	}
	custom := RouteScoreWeights{Pothole: 10, OtherHazard: 1, DamageCap: 100, Traffic: 10,
		MapUncertainty: 4, Detour: 20, DetourCap: 1}
	got, err := ScoreRouteWithWeights(signals, custom)
	if err != nil {
		t.Fatal(err)
	}
	// Same inputs and weights as tests/test_route_weights.py.
	want := RouteScore{RouteID: "weighted", ReliabilityScore: 72,
		Penalties: RoutePenalties{Damage: 21, Traffic: 5, MapUncertainty: 1, Detour: 1}}
	if got != want {
		t.Fatalf("got %+v, want %+v", got, want)
	}
	custom.Traffic = math.NaN()
	if _, err := ScoreRouteWithWeights(signals, custom); err == nil {
		t.Fatal("expected invalid weights to fail")
	}
}
