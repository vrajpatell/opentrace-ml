package opentrace

import (
	"bytes"
	_ "embed" // for currencies.json
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/big"
	"regexp"
	"sort"
	"sync"
	"time"
)

// LastMileContract identifies the last-mile documents and decision rules that
// this package shares with the Python opentrace_ml.lastmile package.
//
// Go implements observation validation, access resolution, observed-distance
// accounting and payout arithmetic. Address parsing, routing, entrance ranking,
// tracking, cleaning and map matching exist only in Python.
const LastMileContract = "lastmile/v1"

// maxLastMileBytes bounds one decoded observation or policy document.
const maxLastMileBytes = 1 << 20

// LocationObservation is one position with a 68 % horizontal accuracy radius.
// Position is [longitude, latitude], the order GeoJSON requires.
type LocationObservation struct {
	Contract                  string    `json:"contract"`
	Position                  []float64 `json:"position"`
	AccuracyMeters            float64   `json:"accuracy_m"`
	ObservedAt                time.Time `json:"observed_at"`
	Source                    string    `json:"source"`
	HeadingDegrees            *float64  `json:"heading_deg"`
	SpeedMetersPerSecond      *float64  `json:"speed_m_s"`
	SpeedAccuracyMetersPerSec *float64  `json:"speed_accuracy_m_s"`
}

// String omits the coordinates so that logging an observation stays private.
func (o LocationObservation) String() string {
	return fmt.Sprintf("LocationObservation(source=%s, coordinates=redacted)", o.Source)
}

// GoString omits the coordinates from %#v output.
func (o LocationObservation) GoString() string { return o.String() }

// Validate checks the shared observation contract.
func (o LocationObservation) Validate() error {
	if o.Contract != LastMileContract {
		return errors.New("opentrace: unsupported location-observation contract")
	}
	if len(o.Position) != 2 && len(o.Position) != 3 {
		return errors.New("opentrace: position must be [longitude, latitude]")
	}
	if err := (GeoPoint{Latitude: o.Position[1], Longitude: o.Position[0]}).Validate(); err != nil {
		return err
	}
	if !isFinite(o.AccuracyMeters) || o.AccuracyMeters <= 0 {
		return errors.New("opentrace: accuracy must be positive and finite")
	}
	if o.ObservedAt.IsZero() {
		return errors.New("opentrace: observation time is required")
	}
	switch o.Source {
	case "device_gps", "customer_pin", "merchant_pin", "geocoder", "synthetic":
	default:
		return errors.New("opentrace: unknown observation source")
	}
	if h := o.HeadingDegrees; h != nil && (!isFinite(*h) || *h < 0 || *h >= 360) {
		return errors.New("opentrace: heading must be in [0, 360)")
	}
	if s := o.SpeedMetersPerSecond; s != nil && (!isFinite(*s) || *s < 0) {
		return errors.New("opentrace: speed cannot be negative")
	}
	if a := o.SpeedAccuracyMetersPerSec; a != nil && (!isFinite(*a) || *a <= 0) {
		return errors.New("opentrace: speed accuracy must be positive")
	}
	return nil
}

// DecodeLocationObservation reads and validates one observation document.
func DecodeLocationObservation(reader io.Reader) (LocationObservation, error) {
	var o LocationObservation
	err := decodeLastMile(reader, &o,
		[]string{"contract", "position", "accuracy_m", "observed_at", "source"},
		[]string{"heading_deg", "speed_m_s", "speed_accuracy_m_s"})
	if err == nil {
		err = o.Validate()
	}
	if err != nil {
		return LocationObservation{}, err
	}
	return o, nil
}

// decodeLastMile rejects oversized, trailing, unknown, missing and null fields.
// Errors never quote the document, which may hold private data.
func decodeLastMile(reader io.Reader, target any, required, nullable []string) error {
	if reader == nil {
		return errors.New("opentrace: nil reader")
	}
	payload, err := io.ReadAll(io.LimitReader(reader, maxLastMileBytes+1))
	if err != nil {
		return err
	}
	if len(payload) > maxLastMileBytes {
		return errors.New("opentrace: last-mile document is too large")
	}
	malformed := errors.New("opentrace: malformed last-mile document")
	var fields map[string]json.RawMessage
	if json.Unmarshal(payload, &fields) != nil {
		return malformed
	}
	for _, name := range required {
		if _, ok := fields[name]; !ok {
			return fmt.Errorf("opentrace: last-mile document lacks %s", name)
		}
	}
	for _, name := range nullable {
		delete(fields, name)
	}
	for _, value := range fields {
		if string(value) == "null" {
			return malformed
		}
	}
	decoder := json.NewDecoder(bytes.NewReader(payload))
	decoder.DisallowUnknownFields()
	if decoder.Decode(target) != nil {
		return malformed
	}
	return nil
}

// Access says what the evidence supports about using an edge or gate.
type Access string

// Access states. Unknown never means allowed.
const (
	AccessAllowed    Access = "allowed"
	AccessProhibited Access = "prohibited"
	AccessUnknown    Access = "unknown"
)

var clockPattern = regexp.MustCompile(`^([01][0-9]|2[0-3]):([0-5][0-9])$`)

func clockMinutes(value string) (int, error) {
	if value == "24:00" {
		return 1440, nil
	}
	if !clockPattern.MatchString(value) {
		return 0, errors.New("opentrace: clock times must be HH:MM")
	}
	digit := func(i int) int { return int(value[i] - '0') }
	return (digit(0)*10+digit(1))*60 + digit(3)*10 + digit(4), nil
}

// OpenWindow is open on Days (0 = Monday). A closing time at or before the
// opening time runs past midnight and belongs to the day it opens.
type OpenWindow struct {
	Days   []int  `json:"days"`
	Opens  string `json:"opens"`
	Closes string `json:"closes"`
}

// WeeklySchedule is closed outside every window.
type WeeklySchedule struct {
	Timezone string       `json:"timezone"`
	Windows  []OpenWindow `json:"windows"`
}

func loadZone(name string) (*time.Location, error) {
	// LoadLocation accepts "" and "Local", which would depend on the host.
	if name == "" || name == "Local" {
		return nil, errors.New("opentrace: unknown time zone name")
	}
	zone, err := time.LoadLocation(name)
	if err != nil {
		return nil, errors.New("opentrace: unknown time zone name")
	}
	return zone, nil
}

// IsOpen evaluates the schedule at one instant. The host must provide the IANA
// time-zone database, for example by importing time/tzdata.
func (s WeeklySchedule) IsOpen(at time.Time) (bool, error) {
	zone, err := loadZone(s.Timezone)
	if err != nil {
		return false, err
	}
	local := at.In(zone)
	minute := local.Hour()*60 + local.Minute()
	day := (int(local.Weekday()) + 6) % 7
	yesterday := (day + 6) % 7
	open := false
	for _, window := range s.Windows {
		opens, openErr := clockMinutes(window.Opens)
		closes, closeErr := clockMinutes(window.Closes)
		if openErr != nil || closeErr != nil || opens == 1440 || len(window.Days) == 0 {
			return false, errors.New("opentrace: invalid opening window")
		}
		today, before := false, false
		for _, value := range window.Days {
			if value < 0 || value > 6 {
				return false, errors.New("opentrace: weekdays must be 0-6")
			}
			today = today || value == day
			before = before || value == yesterday
		}
		if closes > opens {
			open = open || today && opens <= minute && minute < closes
		} else {
			open = open || today && minute >= opens || before && minute < closes
		}
	}
	return open, nil
}

// AccessReport is a dated claim that TargetID is open or closed. ReporterID is a
// pseudonym; distinct pseudonyms are not proof of distinct people.
type AccessReport struct {
	ReportID      string     `json:"report_id"`
	TargetID      string     `json:"target_id"`
	IsOpen        bool       `json:"is_open"`
	ObservedAt    time.Time  `json:"observed_at"`
	ExpiresAt     time.Time  `json:"expires_at"`
	Source        string     `json:"source"`
	ReporterID    string     `json:"reporter_id"`
	EffectiveFrom *time.Time `json:"effective_from"`
	Vehicles      []string   `json:"vehicles"`
}

// Validate checks one report.
func (r AccessReport) Validate() error {
	if r.ReportID == "" || r.TargetID == "" || r.ReporterID == "" {
		return errors.New("opentrace: access report identifiers cannot be empty")
	}
	switch r.Source {
	case "authority", "society", "merchant", "rider":
	default:
		return errors.New("opentrace: unknown access report source")
	}
	if r.ObservedAt.IsZero() || !r.ExpiresAt.After(r.start()) {
		return errors.New("opentrace: a report must expire after it takes effect")
	}
	return nil
}

func (r AccessReport) start() time.Time {
	if r.EffectiveFrom != nil {
		return *r.EffectiveFrom
	}
	return r.ObservedAt
}

func (r AccessReport) covers(vehicle string) bool {
	for _, value := range r.Vehicles {
		if value == vehicle {
			return true
		}
	}
	return r.Vehicles == nil
}

// AccessRequest asks about one target at the expected traversal time At, using
// only reports observed by Now.
type AccessRequest struct {
	TargetID string          `json:"target_id"`
	At       time.Time       `json:"at"`
	Now      time.Time       `json:"now"`
	Vehicle  string          `json:"vehicle"`
	Reports  []AccessReport  `json:"reports"`
	Schedule *WeeklySchedule `json:"schedule"`
	Standing Access          `json:"standing"`
}

// AccessDecision carries the state, machine-readable reasons and report IDs.
type AccessDecision struct {
	Access    Access   `json:"access"`
	Reasons   []string `json:"reasons"`
	ReportIDs []string `json:"report_ids"`
}

const (
	minRiderReports = 2
	conflictWindow  = 15 * time.Minute
)

// latestPerReporter keeps one claim per reporter, oldest first.
func latestPerReporter(reports []AccessReport) []AccessReport {
	ordered := append([]AccessReport(nil), reports...)
	sort.SliceStable(ordered, func(i, j int) bool {
		a, b := ordered[i], ordered[j]
		if !a.ObservedAt.Equal(b.ObservedAt) {
			return a.ObservedAt.Before(b.ObservedAt)
		}
		if a.IsOpen != b.IsOpen {
			return b.IsOpen
		}
		return a.ReportID < b.ReportID
	})
	latest := map[string]AccessReport{}
	for _, report := range ordered {
		latest[report.ReporterID] = report
	}
	kept := make([]AccessReport, 0, len(latest))
	for _, report := range latest {
		kept = append(kept, report)
	}
	sort.Slice(kept, func(i, j int) bool {
		if !kept[i].ObservedAt.Equal(kept[j].ObservedAt) {
			return kept[i].ObservedAt.Before(kept[j].ObservedAt)
		}
		return kept[i].ReportID < kept[j].ReportID
	})
	return kept
}

func reportIDs(reports []AccessReport) []string {
	ids := make([]string, len(reports))
	for i, report := range reports {
		ids[i] = report.ReportID
	}
	sort.Strings(ids)
	return ids
}

// ResolveAccess applies the same precedence as Python's resolve_access with its
// default policy: verified reports, corroborated rider closures, the schedule,
// then standing evidence. A lone rider closure gives unknown, and an expired
// closure is never evidence that a gate is open. It runs in O(n log n).
func ResolveAccess(request AccessRequest) (AccessDecision, error) {
	switch request.Standing {
	case AccessAllowed, AccessProhibited, AccessUnknown:
	default:
		return AccessDecision{}, errors.New("opentrace: unknown standing access")
	}
	var trusted, riders []AccessReport
	expiredClosure := false
	for i, report := range request.Reports {
		if err := report.Validate(); err != nil {
			return AccessDecision{}, fmt.Errorf("opentrace: report %d: %w", i, err)
		}
		if report.TargetID != request.TargetID || report.ObservedAt.After(request.Now) ||
			!report.covers(request.Vehicle) {
			continue
		}
		expired := !report.ExpiresAt.After(request.At)
		if expired && !report.IsOpen {
			expiredClosure = true
		}
		if expired || report.start().After(request.At) {
			continue
		}
		if report.Source == "rider" {
			riders = append(riders, report)
		} else {
			trusted = append(trusted, report)
		}
	}
	if trusted = latestPerReporter(trusted); len(trusted) > 0 {
		newest := trusted[len(trusted)-1]
		opposed := []AccessReport{newest}
		for _, report := range trusted {
			if report.IsOpen != newest.IsOpen && newest.ObservedAt.Sub(report.ObservedAt) <= conflictWindow {
				opposed = append(opposed, report)
			}
		}
		if len(opposed) > 1 {
			return AccessDecision{AccessUnknown, []string{"conflicting_reports"}, reportIDs(opposed)}, nil
		}
		if newest.IsOpen {
			return AccessDecision{AccessAllowed, []string{"reported_open"}, []string{newest.ReportID}}, nil
		}
		return AccessDecision{AccessProhibited, []string{"reported_closed"}, []string{newest.ReportID}}, nil
	}

	base := request.Standing
	reasons := []string{map[Access]string{
		AccessAllowed: "mapped_permission", AccessProhibited: "mapped_prohibition",
		AccessUnknown: "access_not_recorded",
	}[base]}
	if request.Schedule != nil {
		open, err := request.Schedule.IsOpen(request.At)
		if err != nil {
			return AccessDecision{}, err
		}
		base, reasons = AccessProhibited, []string{"scheduled_closed"}
		if open {
			base, reasons = AccessAllowed, []string{"scheduled_open"}
		}
	}
	if expiredClosure {
		reasons = append(reasons, "closure_report_expired")
	}

	riders = latestPerReporter(riders)
	closed := 0
	for _, report := range riders {
		if !report.IsOpen {
			closed++
		}
	}
	if closed > 0 && base != AccessProhibited {
		ids := reportIDs(riders)
		switch {
		case closed < len(riders):
			return AccessDecision{AccessUnknown, []string{"conflicting_reports"}, ids}, nil
		case closed >= minRiderReports:
			return AccessDecision{AccessProhibited, []string{"reported_closed"}, ids}, nil
		}
		return AccessDecision{AccessUnknown, []string{"report_unconfirmed"}, ids}, nil
	}
	return AccessDecision{base, reasons, []string{}}, nil
}

// MissingInterval is time without usable fixes. DisplacementMeters is the
// straight line between its ends, never travelled distance, and is nil at the
// start or end of a trip.
type MissingInterval struct {
	StartSeconds       float64  `json:"start_s"`
	EndSeconds         float64  `json:"end_s"`
	DisplacementMeters *float64 `json:"displacement_m"`
}

// ObservedDistance separates what fixes support from what is missing.
type ObservedDistance struct {
	// ObservedMeters joins consecutive fixes inside uninterrupted stretches. It is
	// not noise-corrected; Python's audit_distance also cleans and map-matches.
	ObservedMeters  float64           `json:"observed_m"`
	ObservedSeconds float64           `json:"observed_s"`
	Coverage        float64           `json:"coverage"`
	Missing         []MissingInterval `json:"missing"`
}

// MeasureObservedDistance sums distance only inside stretches whose fixes are at
// most maxGapSeconds apart; nothing is added across a gap. Points are strictly
// ordered and timed from the trip start. It runs in O(n).
func MeasureObservedDistance(points []GeoPoint, durationSeconds, maxGapSeconds float64) (ObservedDistance, error) {
	if !allFinite(durationSeconds, maxGapSeconds) || durationSeconds <= 0 || maxGapSeconds <= 0 {
		return ObservedDistance{}, errors.New("opentrace: duration and gap limit must be positive")
	}
	for i, point := range points {
		if err := point.Validate(); err != nil {
			return ObservedDistance{}, fmt.Errorf("opentrace: point %d: %w", i, err)
		}
		if point.TimestampSeconds > durationSeconds ||
			i > 0 && point.TimestampSeconds <= points[i-1].TimestampSeconds {
			return ObservedDistance{}, errors.New("opentrace: fixes must be strictly ordered within the trip")
		}
	}
	result := ObservedDistance{Missing: []MissingInterval{}}
	var last *GeoPoint
	from := 0.0
	missing := func(until float64, next *GeoPoint) {
		if until-from <= maxGapSeconds && (last != nil || next != nil) {
			return
		}
		interval := MissingInterval{StartSeconds: from, EndSeconds: until}
		if last != nil && next != nil {
			gap := haversineUnchecked(*last, *next)
			interval.DisplacementMeters = &gap
		}
		result.Missing = append(result.Missing, interval)
	}
	for start := 0; start < len(points); {
		end := start
		for end+1 < len(points) &&
			points[end+1].TimestampSeconds-points[end].TimestampSeconds <= maxGapSeconds {
			result.ObservedMeters += haversineUnchecked(points[end], points[end+1])
			end++
		}
		// A lone fix spans no time, so it neither adds coverage nor splits a gap.
		if end > start {
			missing(points[start].TimestampSeconds, &points[start])
			result.ObservedSeconds += points[end].TimestampSeconds - points[start].TimestampSeconds
			last, from = &points[end], points[end].TimestampSeconds
		}
		start = end + 1
	}
	missing(durationSeconds, nil)
	result.Coverage = result.ObservedSeconds / durationSeconds
	return result, nil
}

// metresPerUnit gives each distance unit's length as an exact ratio.
var metresPerUnit = map[string][2]int64{"km": {1000, 1}, "mi": {1609344, 1000}}

//go:embed currencies.json
var currencyTable []byte

// minorUnits holds the current ISO 4217 codes and their digits after the decimal
// point. scripts/world/build_countries.py writes the file.
var minorUnits = sync.OnceValue(func() map[string]int {
	table := map[string]int{}
	if err := json.Unmarshal(currencyTable, &table); err != nil {
		panic("opentrace: damaged currency table")
	}
	return table
})

// MinorUnits returns the digits after the decimal point of a current ISO 4217
// currency: 2 for USD, 0 for JPY, 3 for KWD.
func MinorUnits(currency string) (int, error) {
	digits, ok := minorUnits()[currency]
	if !ok {
		return 0, errors.New("opentrace: currency must be a current ISO 4217 code")
	}
	return digits, nil
}

// DistanceSlab is a marginal rate per distance unit for eligible metres up to UpToMeters; nil has
// no limit.
type DistanceSlab struct {
	UpToMeters *int64 `json:"up_to_m"`
	RateMinor  int64  `json:"rate_minor"`
}

// WaitingCharge pays per second beyond FreeSeconds.
type WaitingCharge struct {
	FreeSeconds    int64  `json:"free_seconds"`
	MinorPerMinute int64  `json:"minor_per_minute"`
	CapMinor       *int64 `json:"cap_minor"`
}

// Incentive is a fixed amount from MinEligibleMeters onwards.
type Incentive struct {
	IncentiveID       string `json:"incentive_id"`
	AmountMinor       int64  `json:"amount_minor"`
	MinEligibleMeters int64  `json:"min_eligible_m"`
}

// PayoutPolicy is a caller-supplied rate card in whole minor units of its
// currency (cents, pence, paise; yen has none). This package
// ships no company's rates.
type PayoutPolicy struct {
	Contract               string         `json:"contract"`
	PolicyID               string         `json:"policy_id"`
	Version                string         `json:"version"`
	EffectiveFrom          string         `json:"effective_from"`
	EffectiveTo            *string        `json:"effective_to"`
	Currency               string         `json:"currency"`
	Timezone               string         `json:"timezone"`
	DistanceUnit           string         `json:"distance_unit"`
	BaseFeeMinor           int64          `json:"base_fee_minor"`
	IncludedDistanceMeters int64          `json:"included_distance_m"`
	Slabs                  []DistanceSlab `json:"slabs"`
	DistanceCapMinor       *int64         `json:"distance_cap_minor"`
	Waiting                *WaitingCharge `json:"waiting"`
	Incentives             []Incentive    `json:"incentives"`
	Rounding               string         `json:"rounding"`
	RoundingUnitMinor      int64          `json:"rounding_unit_minor"`
	EligibleLegs           []string       `json:"eligible_legs"`
	DistanceBasis          string         `json:"distance_basis"`
	MinimumCoverage        float64        `json:"minimum_coverage"`
}

// DecodePayoutPolicy reads and validates a policy document. A missing fee or rate
// is an error, never zero.
func DecodePayoutPolicy(reader io.Reader) (PayoutPolicy, error) {
	policy := PayoutPolicy{
		DistanceUnit: "km", Rounding: "half_up", RoundingUnitMinor: 1, MinimumCoverage: 0.95,
	}
	err := decodeLastMile(reader, &policy,
		[]string{"contract", "policy_id", "version", "effective_from", "base_fee_minor",
			"included_distance_m", "slabs", "eligible_legs", "distance_basis", "currency", "timezone"},
		[]string{"effective_to", "distance_cap_minor", "waiting"})
	if err == nil {
		err = policy.Validate()
	}
	if err != nil {
		return PayoutPolicy{}, err
	}
	return policy, nil
}

// UnmarshalJSON requires the rate and the limit, which may be null but not absent.
func (s *DistanceSlab) UnmarshalJSON(payload []byte) error {
	type plain DistanceSlab
	return decodeLastMile(bytes.NewReader(payload), (*plain)(s),
		[]string{"up_to_m", "rate_minor"}, []string{"up_to_m"})
}

// UnmarshalJSON requires the free time and the rate.
func (w *WaitingCharge) UnmarshalJSON(payload []byte) error {
	type plain WaitingCharge
	return decodeLastMile(bytes.NewReader(payload), (*plain)(w),
		[]string{"free_seconds", "minor_per_minute"}, []string{"cap_minor"})
}

// UnmarshalJSON requires the identifier and the amount.
func (i *Incentive) UnmarshalJSON(payload []byte) error {
	type plain Incentive
	return decodeLastMile(bytes.NewReader(payload), (*plain)(i),
		[]string{"incentive_id", "amount_minor"}, nil)
}

func oneOf(value string, options ...string) bool {
	for _, option := range options {
		if value == option {
			return true
		}
	}
	return false
}

// Validate checks amounts, slab order, dates and codes.
func (p PayoutPolicy) Validate() error {
	if p.Contract != LastMileContract {
		return errors.New("opentrace: unsupported payout-policy contract")
	}
	if p.PolicyID == "" || p.Version == "" {
		return errors.New("opentrace: payout policy needs an ID and a version")
	}
	if _, err := MinorUnits(p.Currency); err != nil {
		return err
	}
	if !oneOf(p.DistanceUnit, "km", "mi") {
		return errors.New("opentrace: distance_unit must be km or mi")
	}
	if _, err := loadZone(p.Timezone); err != nil {
		return err
	}
	from, err := time.Parse(time.DateOnly, p.EffectiveFrom)
	if err != nil {
		return errors.New("opentrace: effective dates must be YYYY-MM-DD")
	}
	if p.EffectiveTo != nil {
		to, err := time.Parse(time.DateOnly, *p.EffectiveTo)
		if err != nil || to.Before(from) {
			return errors.New("opentrace: invalid effective_to date")
		}
	}
	amounts := []int64{p.BaseFeeMinor, p.IncludedDistanceMeters}
	if p.DistanceCapMinor != nil {
		amounts = append(amounts, *p.DistanceCapMinor)
	}
	if w := p.Waiting; w != nil {
		amounts = append(amounts, w.FreeSeconds, w.MinorPerMinute)
		if w.CapMinor != nil {
			amounts = append(amounts, *w.CapMinor)
		}
	}
	seen := map[string]bool{}
	for _, item := range p.Incentives {
		if item.IncentiveID == "" || seen[item.IncentiveID] {
			return errors.New("opentrace: incentive IDs must be unique and non-empty")
		}
		seen[item.IncentiveID] = true
		amounts = append(amounts, item.AmountMinor, item.MinEligibleMeters)
	}
	previous := int64(0)
	for i, slab := range p.Slabs {
		amounts = append(amounts, slab.RateMinor)
		if (slab.UpToMeters == nil) != (i == len(p.Slabs)-1) {
			return errors.New("opentrace: exactly the last distance slab must be open-ended")
		}
		if slab.UpToMeters != nil {
			if *slab.UpToMeters <= previous {
				return errors.New("opentrace: distance slab limits must increase")
			}
			previous = *slab.UpToMeters
		}
	}
	if len(p.Slabs) == 0 {
		return errors.New("opentrace: at least one distance slab is required")
	}
	for _, amount := range amounts {
		if amount < 0 {
			return errors.New("opentrace: payout amounts and distances cannot be negative")
		}
	}
	if !oneOf(p.Rounding, "half_up", "half_even", "down", "up") || p.RoundingUnitMinor <= 0 {
		return errors.New("opentrace: invalid payout rounding")
	}
	if len(p.EligibleLegs) == 0 {
		return errors.New("opentrace: eligible_legs cannot be empty")
	}
	for _, leg := range p.EligibleLegs {
		if !oneOf(leg, "to_pickup", "waiting", "delivery", "detour", "walking") {
			return errors.New("opentrace: unknown trip leg")
		}
	}
	if !oneOf(p.DistanceBasis, "cleaned_gps", "matched_network", "planned_route", "displayed") {
		return errors.New("opentrace: unknown distance basis")
	}
	if !isFinite(p.MinimumCoverage) || p.MinimumCoverage <= 0 || p.MinimumCoverage > 1 {
		return errors.New("opentrace: minimum_coverage must be in (0, 1]")
	}
	return nil
}

// PayoutItem is one line of a calculation. Quantity is metres or seconds.
type PayoutItem struct {
	Item        string `json:"item"`
	AmountMinor int64  `json:"amount_minor"`
	Quantity    int64  `json:"quantity"`
}

// prorate returns quantity*rate/(per[0]/per[1]) rounded to the policy's unit, exactly.
func (p PayoutPolicy) prorate(quantity, rate int64, per [2]int64) (int64, error) {
	numerator := new(big.Int).Mul(big.NewInt(quantity), big.NewInt(rate))
	numerator.Mul(numerator, big.NewInt(per[1]))
	denominator := new(big.Int).Mul(big.NewInt(per[0]), big.NewInt(p.RoundingUnitMinor))
	whole, rest := new(big.Int).QuoRem(numerator, denominator, new(big.Int))
	half := new(big.Int).Lsh(rest, 1).Cmp(denominator)
	up := false
	switch p.Rounding {
	case "up":
		up = rest.Sign() > 0
	case "half_up":
		up = half >= 0
	case "half_even":
		up = half > 0 || half == 0 && whole.Bit(0) == 1
	}
	if up {
		whole.Add(whole, big.NewInt(1))
	}
	whole.Mul(whole, big.NewInt(p.RoundingUnitMinor))
	if !whole.IsInt64() {
		return 0, errors.New("opentrace: payout amount is out of range")
	}
	return whole.Int64(), nil
}

// CalculatePayout itemizes a payout for whole metres and seconds without floating
// point. It matches Python calculate_payout.
func CalculatePayout(policy PayoutPolicy, eligibleMeters, waitingSeconds int64) ([]PayoutItem, error) {
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	if eligibleMeters < 0 || waitingSeconds < 0 {
		return nil, errors.New("opentrace: distance and waiting time cannot be negative")
	}
	items := []PayoutItem{{"base_fee", policy.BaseFeeMinor, min(eligibleMeters, policy.IncludedDistanceMeters)}}
	total, start := new(big.Int), policy.IncludedDistanceMeters
	for _, slab := range policy.Slabs {
		end := eligibleMeters
		if slab.UpToMeters != nil {
			end = min(end, *slab.UpToMeters)
		}
		if end > start {
			amount, err := policy.prorate(end-start, slab.RateMinor, metresPerUnit[policy.DistanceUnit])
			if err != nil {
				return nil, err
			}
			total.Add(total, big.NewInt(amount))
			items = append(items, PayoutItem{"distance", amount, end - start})
			start = end
		}
	}
	if limit := policy.DistanceCapMinor; limit != nil && total.Cmp(big.NewInt(*limit)) > 0 {
		over := new(big.Int).Sub(big.NewInt(*limit), total)
		if !over.IsInt64() {
			return nil, errors.New("opentrace: payout amount is out of range")
		}
		items = append(items, PayoutItem{"distance_cap", over.Int64(), 0})
	}
	if charge := policy.Waiting; charge != nil {
		billable := max(0, waitingSeconds-charge.FreeSeconds)
		amount, err := policy.prorate(billable, charge.MinorPerMinute, [2]int64{60, 1})
		if err != nil {
			return nil, err
		}
		if charge.CapMinor != nil {
			amount = min(amount, *charge.CapMinor)
		}
		if amount > 0 {
			items = append(items, PayoutItem{"waiting", amount, billable})
		}
	}
	for _, incentive := range policy.Incentives {
		if eligibleMeters >= incentive.MinEligibleMeters {
			items = append(items, PayoutItem{"incentive:" + incentive.IncentiveID, incentive.AmountMinor, 0})
		}
	}
	return items, nil
}

// PayoutTrip holds one trip's agreed facts. A nil field means not supplied.
type PayoutTrip struct {
	CompletedAt            time.Time `json:"completed_at"`
	EligibleDistanceMeters *int64    `json:"eligible_distance_m"`
	WaitingSeconds         *int64    `json:"waiting_s"`
	ReportedMinor          *int64    `json:"reported_minor"`
}

// PayoutReconciliation compares numbers only. DifferenceMinor is expected minus
// reported, so a positive value means less was reported.
type PayoutReconciliation struct {
	Status          string       `json:"status"`
	ExpectedMinor   *int64       `json:"expected_minor"`
	DifferenceMinor *int64       `json:"difference_minor"`
	Items           []PayoutItem `json:"items"`
	Reasons         []string     `json:"reasons"`
}

// ReconcilePayout compares a reported payout with the policy for a distance both
// sides accept. Missing evidence gives "indeterminate" with reasons. Reconciling
// from an audited GPS distance is available only in Python.
func ReconcilePayout(policy *PayoutPolicy, trip PayoutTrip) (PayoutReconciliation, error) {
	for _, value := range []*int64{trip.EligibleDistanceMeters, trip.WaitingSeconds, trip.ReportedMinor} {
		if value != nil && *value < 0 {
			return PayoutReconciliation{}, errors.New("opentrace: payout inputs cannot be negative")
		}
	}
	if trip.CompletedAt.IsZero() {
		return PayoutReconciliation{}, errors.New("opentrace: completion time is required")
	}
	result := PayoutReconciliation{Status: "indeterminate", Items: []PayoutItem{}, Reasons: []string{}}
	if policy == nil {
		result.Reasons = append(result.Reasons, "policy_missing")
	} else {
		if err := policy.Validate(); err != nil {
			return PayoutReconciliation{}, err
		}
		zone, err := loadZone(policy.Timezone)
		if err != nil {
			return PayoutReconciliation{}, err
		}
		// ISO dates order correctly as text.
		day := trip.CompletedAt.In(zone).Format(time.DateOnly)
		if day < policy.EffectiveFrom || policy.EffectiveTo != nil && day > *policy.EffectiveTo {
			result.Reasons = append(result.Reasons, "policy_not_effective")
		}
		if policy.Waiting != nil && trip.WaitingSeconds == nil {
			result.Reasons = append(result.Reasons, "waiting_time_missing")
		}
		if trip.EligibleDistanceMeters == nil {
			result.Reasons = append(result.Reasons, "distance_missing")
		}
	}
	if trip.ReportedMinor == nil {
		result.Reasons = append(result.Reasons, "reported_payout_missing")
	}
	if len(result.Reasons) > 0 {
		return result, nil
	}
	waiting := int64(0)
	if trip.WaitingSeconds != nil {
		waiting = *trip.WaitingSeconds
	}
	items, err := CalculatePayout(*policy, *trip.EligibleDistanceMeters, waiting)
	if err != nil {
		return PayoutReconciliation{}, err
	}
	sum := new(big.Int)
	for _, item := range items {
		sum.Add(sum, big.NewInt(item.AmountMinor))
	}
	if !sum.IsInt64() {
		return PayoutReconciliation{}, errors.New("opentrace: payout amount is out of range")
	}
	expected := sum.Int64()
	difference := expected - *trip.ReportedMinor
	result.Status = "differs"
	if difference == 0 {
		result.Status = "matches"
	}
	result.ExpectedMinor, result.DifferenceMinor, result.Items = &expected, &difference, items
	return result, nil
}
