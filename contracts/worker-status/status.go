// Package workerstatus validates a single worker observation without publishing capacity.
package workerstatus

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sync"
	"unicode/utf8"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

//go:embed v1.schema.json
var schemaV1 []byte

var validator = sync.OnceValues(func() (*jsonschema.Schema, error) {
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(schemaV1))
	if err != nil {
		return nil, err
	}
	const location = "file:///v1.schema.json"
	c := jsonschema.NewCompiler()
	c.AssertFormat()
	if err := c.AddResource(location, doc); err != nil {
		return nil, err
	}
	return c.Compile(location)
})

var errMalformed = errors.New("malformed worker status JSON")

// Parse returns a complete validated JSON object or nil on failure. Numbers
// remain json.Number so large byte counts survive a decode/encode round trip.
func Parse(payload []byte) (map[string]any, error) {
	if !utf8.Valid(payload) {
		return nil, errMalformed
	}
	d := json.NewDecoder(bytes.NewReader(payload))
	d.UseNumber()
	value, err := decode(d)
	if err != nil {
		return nil, err
	}
	if _, err := d.Token(); err != io.EOF {
		return nil, errMalformed
	}
	status, ok := value.(map[string]any)
	if !ok {
		return nil, errMalformed
	}
	if _, exists := status["version"]; !exists {
		return nil, errors.New("missing worker status version")
	}
	if status["version"] != "v1" {
		return nil, errors.New("unsupported worker status version")
	}
	schema, err := validator()
	if err != nil {
		return nil, fmt.Errorf("compile embedded worker status schema: %w", err)
	}
	if schema.Validate(status) != nil {
		// Validator errors can contain input values.
		return nil, errors.New("invalid worker status v1")
	}

	// The schema establishes types and bounds before these cross-field checks.
	seen := make(map[string]bool)
	for i, entry := range status["runtimes"].([]any) {
		runtime := entry.(map[string]any)
		id := runtime["runtime_id"].(string)
		if seen[id] {
			return nil, fmt.Errorf("duplicate runtime ID at /runtimes/%d", i)
		}
		seen[id] = true
		slots := runtime["slots"].(map[string]any)
		if slots["total"] != nil && slots["occupied"] != nil {
			// Valid slot counts are integers bounded by 2^31-1.
			total, _ := slots["total"].(json.Number).Float64()
			occupied, _ := slots["occupied"].(json.Number).Float64()
			if occupied > total {
				return nil, fmt.Errorf("occupied slots exceed total at /runtimes/%d/slots", i)
			}
		}
	}
	return status, nil
}

// decode rejects duplicate fields at every depth before any value is overwritten.
func decode(d *json.Decoder) (any, error) {
	token, err := d.Token()
	if err != nil {
		return nil, errMalformed
	}
	switch token {
	case json.Delim('{'):
		obj := make(map[string]any)
		for d.More() {
			key, err := d.Token()
			name, ok := key.(string)
			if err != nil || !ok {
				return nil, errMalformed
			}
			if _, exists := obj[name]; exists {
				return nil, errors.New("duplicate worker status field")
			}
			obj[name], err = decode(d)
			if err != nil {
				return nil, err
			}
		}
		if end, err := d.Token(); err != nil || end != json.Delim('}') {
			return nil, errMalformed
		}
		return obj, nil
	case json.Delim('['):
		arr := []any{}
		for d.More() {
			item, err := decode(d)
			if err != nil {
				return nil, err
			}
			arr = append(arr, item)
		}
		if end, err := d.Token(); err != nil || end != json.Delim(']') {
			return nil, errMalformed
		}
		return arr, nil
	default:
		if n, ok := token.(json.Number); ok {
			if _, err := n.Float64(); err != nil {
				return nil, errMalformed
			}
		}
		return token, nil
	}
}
