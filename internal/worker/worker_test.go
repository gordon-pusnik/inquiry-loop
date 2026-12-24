package worker

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func fixture(t *testing.T, name string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("../../contracts/worker-status/fixtures", name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func handler(t *testing.T, url string, timeout time.Duration) http.Handler {
	t.Helper()
	h, err := Handler(Config{FixtureURL: url, RuntimeID: "primary", Timeout: timeout})
	if err != nil {
		t.Fatal(err)
	}
	return h
}

func check(t *testing.T, h http.Handler, path string, code int, state string) {
	t.Helper()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", path, nil))
	if rec.Code != code || rec.Header().Get("Cache-Control") != "no-store" {
		t.Fatalf("%s: got %d %s", path, rec.Code, rec.Body.String())
	}
	var data map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &data); err != nil {
		t.Fatal(err)
	}
	if path == "/healthz" {
		if data["healthy"] != true {
			t.Fatal(data)
		}
	} else if len(data) != 2 || data["state"] != state || data["ready"] != (code == 200) {
		t.Fatal(data)
	}
}

func TestReadiness(t *testing.T) {
	available := fixture(t, "valid/linux-available")
	for _, tc := range []struct{ name, body, state string }{
		{"available", available, "ready"},
		{"busy", fixture(t, "valid/macos-busy"), "ready"},
		{"loading", fixture(t, "valid/loading"), "loading"},
		{"empty", fixture(t, "valid/no-runtimes"), "unavailable"},
		{"unhealthy", strings.Replace(available, "true", "false", 1), "unavailable"},
		{"unknown", strings.Replace(available, `"ready"`, `"unknown"`, 1), "unknown"},
		{"unavailable", strings.Replace(available, `"ready"`, `"unavailable"`, 1), "unavailable"},
		{"other-runtime", strings.Replace(available, "primary", "secondary", 1), "unavailable"},
		{"invalid", fixture(t, "invalid-semantic/duplicate-runtime-id"), "unavailable"},
		{"oversize", available + strings.Repeat(" ", maxSnapshot), "unavailable"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if r.Method != "GET" || r.URL.Path != "/status" {
					t.Error("unexpected probe")
				}
				io.WriteString(w, tc.body)
			}))
			defer ts.Close()
			h := handler(t, ts.URL+"/status", time.Second)
			check(t, h, "/healthz", 200, "")
			if calls.Load() != 0 {
				t.Fatal("health probed runtime")
			}
			code := 503
			if tc.state == "ready" {
				code = 200
			}
			check(t, h, "/readyz", code, tc.state)
		})
	}
}

func TestTimeoutAndRecovery(t *testing.T) {
	available := fixture(t, "valid/linux-available")
	var calls atomic.Int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch calls.Add(1) {
		case 2:
			w.WriteHeader(200)
			w.(http.Flusher).Flush()
			<-r.Context().Done()
		case 3:
			http.Error(w, "private", 500)
		default:
			io.WriteString(w, available)
		}
	}))
	defer ts.Close()
	h := handler(t, ts.URL, 250*time.Millisecond)
	check(t, h, "/readyz", 200, "ready")
	check(t, h, "/readyz", 503, "timeout")
	check(t, h, "/healthz", 200, "")
	check(t, h, "/readyz", 503, "unavailable")
	check(t, h, "/readyz", 200, "ready")
}

func TestLocalOnly(t *testing.T) {
	for _, url := range []string{"", "http://0.0.0.0:8080", "http://example.org:8080", "http://127.0.0.1:8790", "http://user@127.0.0.1:8080", "http://127.0.0.1:8080/?key=private"} {
		if _, err := Handler(Config{Port: 8790, FixtureURL: url, Timeout: time.Second, RuntimeID: "primary"}); err == nil {
			t.Error("accepted", url)
		}
	}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			t.Error("followed redirect")
		}
		http.Redirect(w, r, "/other", 302)
	}))
	defer ts.Close()
	h := handler(t, ts.URL, time.Second)
	check(t, h, "/readyz", 503, "unavailable")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("POST", "/readyz", nil))
	if rec.Code != 405 {
		t.Fatal(rec.Code)
	}
}

func TestShutdownCancelsProbe(t *testing.T) {
	started := make(chan struct{})
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(started)
		<-r.Context().Done()
	}))
	defer ts.Close()
	h := handler(t, ts.URL, 30*time.Second)
	listener, err := Listen(0)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(listener.Addr().String(), "127.0.0.1:") {
		t.Fatal(listener.Addr())
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- Serve(ctx, listener, h) }()
	client := http.Client{Timeout: 4 * time.Second}
	url := "http://" + listener.Addr().String()
	requestDone := make(chan struct{})
	go func() {
		defer close(requestDone)
		if resp, err := client.Get(url + "/readyz"); err == nil {
			resp.Body.Close()
		}
	}()
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("probe never started")
	}
	resp, err := client.Get(url + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatal(resp.StatusCode)
	}
	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("shutdown stalled")
	}
	<-requestDone
	if resp, err := client.Get(url + "/healthz"); err == nil {
		resp.Body.Close()
		t.Fatal("listener still open")
	}
}
