package opentrace

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"
	_ "time/tzdata"
)

type lastMileFixture struct {
	ValidObservations   []json.RawMessage `json:"valid_observations"`
	InvalidObservations []json.RawMessage `json:"invalid_observations"`
	Access              []struct {
		Name     string         `json:"name"`
		Request  AccessRequest  `json:"request"`
		Expected AccessDecision `json:"expected"`
	} `json:"access"`
	ObservedDistance []struct {
		Name     string           `json:"name"`
		Points   []GeoPoint       `json:"points"`
		Duration float64          `json:"duration_s"`
		MaxGap   float64          `json:"max_gap_s"`
		Expected ObservedDistance `json:"expected"`
	} `json:"observed_distance"`
	Policies map[string]json.RawMessage `json:"policies"`
	Payouts  []struct {
		Name     string       `json:"name"`
		Policy   string       `json:"policy"`
		Meters   int64        `json:"eligible_distance_m"`
		Waiting  int64        `json:"waiting_s"`
		Expected []PayoutItem `json:"expected_items"`
	} `json:"payouts"`
	Reconciliations []struct {
		Name     string     `json:"name"`
		Policy   *string    `json:"policy"`
		Trip     PayoutTrip `json:"trip"`
		Expected struct {
			Status     string   `json:"status"`
			Expected   *int64   `json:"expected_paise"`
			Difference *int64   `json:"difference_paise"`
			Reasons    []string `json:"reasons"`
		} `json:"expected"`
	} `json:"reconciliations"`
	InvalidPolicies []json.RawMessage `json:"invalid_policies"`
}

func loadLastMile(t testing.TB) (lastMileFixture, map[string]PayoutPolicy) {
	t.Helper()
	payload, err := os.ReadFile("testdata/conformance/v1/lastmile.json")
	if err != nil {
		t.Fatal(err)
	}
	var fixture lastMileFixture
	if err := json.Unmarshal(payload, &fixture); err != nil {
		t.Fatal(err)
	}
	policies := map[string]PayoutPolicy{}
	for name, raw := range fixture.Policies {
		policy, err := DecodePayoutPolicy(bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		policies[name] = policy
	}
	return fixture, policies
}

func TestLastMileConformance(t *testing.T) {
	t.Parallel()
	fixture, policies := loadLastMile(t)
	for i, raw := range fixture.ValidObservations {
		if _, err := DecodeLocationObservation(bytes.NewReader(raw)); err != nil {
			t.Errorf("valid observation %d: %v", i, err)
		}
	}
	for i, raw := range fixture.InvalidObservations {
		if _, err := DecodeLocationObservation(bytes.NewReader(raw)); err == nil {
			t.Errorf("invalid observation %d accepted: %s", i, raw)
		} else if strings.Contains(err.Error(), "73.2") {
			t.Errorf("error leaks a coordinate: %v", err)
		}
	}
	for i, raw := range fixture.InvalidPolicies {
		if _, err := DecodePayoutPolicy(bytes.NewReader(raw)); err == nil {
			t.Errorf("invalid policy %d accepted: %s", i, raw)
		}
	}
	for _, test := range fixture.Access {
		got, err := ResolveAccess(test.Request)
		if err != nil || !reflect.DeepEqual(got, test.Expected) {
			t.Errorf("access %q: %+v, %v; want %+v", test.Name, got, err, test.Expected)
		}
	}
	for _, test := range fixture.ObservedDistance {
		got, err := MeasureObservedDistance(test.Points, test.Duration, test.MaxGap)
		if err != nil || !closeDistance(got, test.Expected) {
			t.Errorf("distance %q: %+v, %v; want %+v", test.Name, got, err, test.Expected)
		}
	}
	for _, test := range fixture.Payouts {
		got, err := CalculatePayout(policies[test.Policy], test.Meters, test.Waiting)
		if err != nil || !reflect.DeepEqual(got, test.Expected) {
			t.Errorf("payout %q: %+v, %v; want %+v", test.Name, got, err, test.Expected)
		}
	}
	for _, test := range fixture.Reconciliations {
		var policy *PayoutPolicy
		if test.Policy != nil {
			value := policies[*test.Policy]
			policy = &value
		}
		got, err := ReconcilePayout(policy, test.Trip)
		if err != nil || got.Status != test.Expected.Status ||
			!reflect.DeepEqual(got.ExpectedPaise, test.Expected.Expected) ||
			!reflect.DeepEqual(got.DifferencePaise, test.Expected.Difference) ||
			!reflect.DeepEqual(got.Reasons, test.Expected.Reasons) {
			t.Errorf("reconciliation %q: %+v, %v", test.Name, got, err)
		}
	}
}

func closeDistance(got, want ObservedDistance) bool {
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-6 }
	if !near(got.ObservedMeters, want.ObservedMeters) || !near(got.ObservedSeconds, want.ObservedSeconds) ||
		!near(got.Coverage, want.Coverage) || len(got.Missing) != len(want.Missing) {
		return false
	}
	for i, a := range got.Missing {
		b := want.Missing[i]
		if a.StartSeconds != b.StartSeconds || a.EndSeconds != b.EndSeconds ||
			(a.DisplacementMeters == nil) != (b.DisplacementMeters == nil) ||
			a.DisplacementMeters != nil && !near(*a.DisplacementMeters, *b.DisplacementMeters) {
			return false
		}
	}
	return true
}

func TestAccessIgnoresReportOrder(t *testing.T) {
	t.Parallel()
	fixture, _ := loadLastMile(t)
	random := rand.New(rand.NewSource(1))
	for _, test := range fixture.Access {
		reports := append([]AccessReport(nil), test.Request.Reports...)
		random.Shuffle(len(reports), func(i, j int) { reports[i], reports[j] = reports[j], reports[i] })
		test.Request.Reports = reports
		if got, err := ResolveAccess(test.Request); err != nil || !reflect.DeepEqual(got, test.Expected) {
			t.Errorf("%q after shuffling: %+v, %v", test.Name, got, err)
		}
	}
}

func TestLastMileRejectsBadInput(t *testing.T) {
	t.Parallel()
	now := time.Date(2026, 3, 2, 13, 0, 0, 0, time.UTC)
	if _, err := ResolveAccess(AccessRequest{TargetID: "g", At: now, Now: now, Standing: "open"}); err == nil {
		t.Error("unknown standing accepted")
	}
	for _, zone := range []string{"", "Local", "Mars/Base"} {
		if _, err := (WeeklySchedule{Timezone: zone}).IsOpen(now); err == nil {
			t.Errorf("zone %q accepted", zone)
		}
	}
	for _, window := range []OpenWindow{
		{[]int{0}, "9:00", "10:00"}, {[]int{7}, "09:00", "10:00"}, {[]int{0}, "24:00", "10:00"}, {nil, "09:00", "10:00"},
	} {
		if _, err := (WeeklySchedule{"UTC", []OpenWindow{window}}).IsOpen(now); err == nil {
			t.Errorf("window %+v accepted", window)
		}
	}
	unordered := []GeoPoint{{TimestampSeconds: 2}, {TimestampSeconds: 2}}
	if _, err := MeasureObservedDistance(unordered, 5, 5); err == nil {
		t.Error("duplicate timestamps accepted")
	}
	if _, err := MeasureObservedDistance(nil, math.NaN(), 5); err == nil {
		t.Error("NaN duration accepted")
	}
	if _, err := DecodePayoutPolicy(strings.NewReader("{} {}")); err == nil {
		t.Error("trailing document accepted")
	}
	if _, err := DecodePayoutPolicy(nil); err == nil {
		t.Error("nil reader accepted")
	}
}

func TestPayoutRefusesOverflow(t *testing.T) {
	t.Parallel()
	_, policies := loadLastMile(t)
	policy := policies["basic"]
	policy.Slabs = []DistanceSlab{{PaisePerKM: math.MaxInt64}}
	if _, err := CalculatePayout(policy, math.MaxInt64, 0); err == nil {
		t.Error("overflowing amount accepted")
	}
	policy.BaseFeePaise = math.MaxInt64
	meters, reported := int64(3000), int64(0)
	trip := PayoutTrip{CompletedAt: time.Date(2026, 3, 2, 0, 0, 0, 0, time.UTC), EligibleDistanceMeters: &meters, ReportedPaise: &reported}
	if _, err := ReconcilePayout(&policy, trip); err == nil {
		t.Error("overflowing total accepted")
	}
}

func TestObservationFormattingIsPrivate(t *testing.T) {
	t.Parallel()
	o := LocationObservation{Position: []float64{73.2, 22.3}, Source: "device_gps"}
	for _, verb := range []string{"%v", "%+v", "%#v", "%s"} {
		if text := fmt.Sprintf(verb, o); strings.Contains(text, "73.2") || strings.Contains(text, "22.3") {
			t.Errorf("%s leaks coordinates: %s", verb, text)
		}
	}
}

func FuzzDecodePayoutPolicy(f *testing.F) {
	fixture, _ := loadLastMile(f)
	for _, raw := range fixture.Policies {
		f.Add([]byte(raw), int64(3250), int64(60))
	}
	f.Fuzz(func(t *testing.T, payload []byte, meters, waiting int64) {
		policy, err := DecodePayoutPolicy(bytes.NewReader(payload))
		if err != nil {
			return
		}
		items, err := CalculatePayout(policy, meters, waiting)
		if err == nil && (len(items) == 0 || items[0].AmountPaise != policy.BaseFeePaise) {
			t.Fatalf("unexpected items: %+v", items)
		}
	})
}

func BenchmarkResolveAccess(b *testing.B) {
	fixture, _ := loadLastMile(b)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if _, err := ResolveAccess(fixture.Access[i%len(fixture.Access)].Request); err != nil {
			b.Fatal(err)
		}
	}
}
