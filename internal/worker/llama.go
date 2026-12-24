package worker

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"strconv"
	"strings"
)

func llamaProbe(ctx context.Context, client *http.Client, cfg Config, counts bool) observation {
	base := "http://127.0.0.1:" + strconv.Itoa(cfg.LlamaPort)
	code, data := fetch(ctx, client, base+"/health", cfg.LlamaKey)
	if code == http.StatusServiceUnavailable {
		return observation{State: "loading"}
	}
	var health struct {
		Status string `json:"status"`
	}
	if code != http.StatusOK || json.Unmarshal(data, &health) != nil || health.Status != "ok" {
		return observation{State: "unavailable"}
	}
	result := observation{State: "ready"}
	if counts {
		code, data = fetch(ctx, client, base+"/metrics", cfg.LlamaKey)
		if code == 0 {
			return observation{State: "unavailable"}
		}
		if code == http.StatusOK {
			result.Active = processing(data)
		}
	}
	return result
}

// Use only the aggregate gauge. Slot details may contain prompt text.
func processing(data []byte) *int {
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 || fields[0] != "llamacpp:requests_processing" {
			continue
		}
		n, err := strconv.ParseFloat(fields[1], 64)
		if err != nil || n < 0 || n > math.MaxInt32 || math.Trunc(n) != n {
			return nil
		}
		count := int(n)
		return &count
	}
	return nil
}
