package workerstatus

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestSharedFixtures(t *testing.T) {
	for _, group := range []string{"valid", "invalid-schema", "invalid-semantic"} {
		paths, err := filepath.Glob(filepath.Join("fixtures", group, "*.json"))
		if err != nil || len(paths) == 0 {
			t.Fatalf("missing fixture group %s: %v", group, err)
		}
		for _, path := range paths {
			t.Run(path, func(t *testing.T) {
				t.Parallel()
				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				got, err := Parse(data)
				if group != "valid" {
					if err == nil || got != nil {
						t.Fatal("invalid snapshot accepted or partially returned")
					}
					if group == "invalid-semantic" && !strings.Contains(err.Error(), "/runtimes/") {
						t.Fatalf("expected cross-field rejection, got %v", err)
					}
					return
				}
				if err != nil {
					t.Fatal(err)
				}
				var want map[string]any
				d := json.NewDecoder(bytes.NewReader(data))
				d.UseNumber()
				if err := d.Decode(&want); err != nil || !reflect.DeepEqual(got, want) {
					t.Fatalf("decoded fixture differs from input: %v", err)
				}
			})
		}
	}
}

func TestInputBoundary(t *testing.T) {
	for _, tc := range []struct{ input, reason string }{
		{`{"runtimes":false}`, "missing"},
		{`{"version":"private","runtimes":false}`, "unsupported"},
		{`{"version":1}`, "unsupported"},
		{`{"version":"v1","private":"private"}`, "invalid"},
		{`{"version":"v1","metrics":{"private":null,"priv\u0061te":1}}`, "duplicate"},
		{`{"version":"v1","version":"v1"}`, "duplicate"},
		{`{} {}`, "malformed"},
		{`{"version":`, "malformed"},
		{`{"private":1e999}`, "malformed"},
		{"\xff", "malformed"},
	} {
		got, err := Parse([]byte(tc.input))
		if got != nil || err == nil || !strings.Contains(err.Error(), tc.reason) || strings.Contains(err.Error(), "private") {
			t.Errorf("expected redacted %s error, got %v", tc.reason, err)
		}
	}
}

func TestSlotBoundaries(t *testing.T) {
	raw, err := os.ReadFile("fixtures/valid/linux-available.json")
	if err != nil {
		t.Fatal(err)
	}
	status, err := Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	slots := status["runtimes"].([]any)[0].(map[string]any)["slots"].(map[string]any)
	for _, tc := range []struct {
		total, occupied string
		valid           bool
	}{
		{"0", "0", true}, {"0", "1", false}, {"null", "1", true}, {"1", "null", true},
		{"2147483647", "2147483647", true}, {"2147483648", "0", false},
		{"1.0", "1e0", true}, {"1", "0.5", false}, {"true", "0", false},
	} {
		slots["total"] = json.RawMessage(tc.total)
		slots["occupied"] = json.RawMessage(tc.occupied)
		data, err := json.Marshal(status)
		if err != nil {
			t.Fatal(err)
		}
		_, err = Parse(data)
		if (err == nil) != tc.valid {
			t.Errorf("total=%s, occupied=%s: %v", tc.total, tc.occupied, err)
		}
	}
}
