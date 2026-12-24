// Package worker serves local health and runtime readiness checks.
package worker

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"time"

	workerstatus "github.com/gordon-pusnik/inquiry-loop/contracts/worker-status"
)

const maxSnapshot = 1 << 20

type Config struct {
	Port       int
	FixtureURL string
	LlamaPort  int
	LlamaKey   string
	RuntimeID  string
	Timeout    time.Duration
}

// Listen binds only IPv4 loopback. Port zero lets the OS select a free port.
func Listen(port int) (net.Listener, error) {
	return net.Listen("tcp4", net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
}

func validateConfig(cfg Config) error {
	if cfg.Timeout <= 0 {
		return errors.New("positive probe timeout required")
	}
	if cfg.LlamaPort != 0 {
		if cfg.FixtureURL != "" || cfg.LlamaPort < 1 || cfg.LlamaPort > 65535 || cfg.LlamaPort == cfg.Port {
			return errors.New("use a distinct llama-server port without a fixture URL")
		}
		return nil
	}
	u, err := url.Parse(cfg.FixtureURL)
	if err != nil || u.Scheme != "http" || u.Hostname() != "127.0.0.1" ||
		u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return errors.New("fixture must be an HTTP URL on 127.0.0.1 without credentials, query or fragment")
	}
	port, err := strconv.Atoi(u.Port())
	if err != nil || port < 1 || port > 65535 || port == cfg.Port {
		return errors.New("fixture requires a valid port distinct from the worker")
	}
	if cfg.RuntimeID == "" {
		return errors.New("fixture runtime ID required")
	}
	return nil
}

// Handler probes a fixed loopback target, never an address supplied by a caller.
func Handler(cfg Config) (http.Handler, error) {
	if err := validateConfig(cfg); err != nil {
		return nil, err
	}
	client := &http.Client{
		Transport:     &http.Transport{DisableKeepAlives: true, MaxResponseHeaderBytes: 16384},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		reply(w, http.StatusOK, map[string]bool{"healthy": true})
	})
	observe := func(r *http.Request, counts bool) observation {
		ctx, cancel := context.WithTimeout(r.Context(), cfg.Timeout)
		defer cancel()
		var result observation
		if cfg.LlamaPort != 0 {
			result = llamaProbe(ctx, client, cfg, counts)
		} else {
			result = fixtureProbe(ctx, client, cfg)
		}
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			result = observation{State: "timeout"}
		}
		result.ObservedAt = time.Now().UTC().Format(time.RFC3339Nano)
		return result
	}
	mux.HandleFunc("GET /readyz", func(w http.ResponseWriter, r *http.Request) {
		state := observe(r, false).State
		code := http.StatusServiceUnavailable
		if state == "ready" {
			code = http.StatusOK
		}
		reply(w, code, map[string]any{"ready": state == "ready", "state": state})
	})
	mux.HandleFunc("GET /status", func(w http.ResponseWriter, r *http.Request) {
		reply(w, http.StatusOK, observe(r, true))
	})
	return mux, nil
}

func reply(w http.ResponseWriter, code int, body any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(body)
}

type observation struct {
	State      string `json:"state"`
	Active     *int   `json:"active"`
	ObservedAt string `json:"observed_at"`
}

func fetch(ctx context.Context, client *http.Client, address, key string) (int, []byte) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, address, nil)
	if err != nil {
		return 0, nil
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return resp.StatusCode, nil
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxSnapshot+1))
	if err != nil || len(data) > maxSnapshot {
		return 0, nil
	}
	return resp.StatusCode, data
}

func fixtureProbe(ctx context.Context, client *http.Client, cfg Config) observation {
	code, data := fetch(ctx, client, cfg.FixtureURL, "")
	if code != http.StatusOK {
		return observation{State: "unavailable"}
	}
	status, err := workerstatus.Parse(data)
	if err != nil || status["healthy"] != true {
		return observation{State: "unavailable"}
	}
	for _, entry := range status["runtimes"].([]any) {
		runtime := entry.(map[string]any)
		if runtime["runtime_id"] == cfg.RuntimeID {
			result := observation{State: runtime["readiness"].(string)}
			if n, ok := runtime["slots"].(map[string]any)["occupied"].(json.Number); ok && result.State == "ready" {
				value, _ := n.Float64()
				count := int(value)
				result.Active = &count
			}
			return result
		}
	}
	return observation{State: "unavailable"}
}

// Serve cancels in-flight probes on shutdown before draining HTTP connections.
func Serve(ctx context.Context, listener net.Listener, handler http.Handler) error {
	server := &http.Server{
		Handler:           handler,
		BaseContext:       func(net.Listener) context.Context { return ctx },
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       30 * time.Second,
	}
	done := make(chan error, 1)
	go func() { done <- server.Serve(listener) }()
	select {
	case err := <-done:
		return err
	case <-ctx.Done():
		drain, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		if err := server.Shutdown(drain); err != nil {
			server.Close()
			return err
		}
		if err := <-done; !errors.Is(err, http.ErrServerClosed) {
			return err
		}
		return nil
	}
}
