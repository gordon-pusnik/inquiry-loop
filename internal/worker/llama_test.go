package worker

import (
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

func status(t *testing.T, h http.Handler, state string, active any) {
	t.Helper()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", "/status", nil))
	var data map[string]any
	if rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &data) != nil || len(data) != 3 || data["state"] != state || data["active"] != active {
		t.Fatal(rec.Body.String())
	}
	if _, ok := data["active"]; !ok {
		t.Fatal("missing count")
	}
	if _, err := time.Parse(time.RFC3339Nano, data["observed_at"].(string)); err != nil {
		t.Fatal(err)
	}
}

func TestLlamaStatus(t *testing.T) {
	var mode atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "GET" || r.Header.Get("Authorization") != "Bearer private" {
			t.Error("unexpected probe")
		}
		switch r.URL.Path {
		case "/health":
			if mode.Load() == 1 {
				w.WriteHeader(503)
				return
			}
			io.WriteString(w, `{"status":"ok","prompt":"private"}`)
		case "/metrics":
			switch mode.Load() {
			case 2:
				w.WriteHeader(404)
			case 3:
				io.WriteString(w, "llamacpp:requests_processing 0")
			default:
				io.WriteString(w, "# private\nllamacpp:requests_processing 2.0\n")
			}
		default:
			t.Error("unexpected endpoint")
		}
	}))
	defer srv.Close()
	h, err := Handler(Config{LlamaPort: srv.Listener.Addr().(*net.TCPAddr).Port, LlamaKey: "private", Timeout: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	check(t, h, "/readyz", 200, "ready")
	status(t, h, "ready", 2.0)
	mode.Store(1)
	status(t, h, "loading", nil)
	mode.Store(2)
	status(t, h, "ready", nil)
	mode.Store(3)
	status(t, h, "ready", 0.0)
	srv.Close()
	status(t, h, "unavailable", nil)
	check(t, h, "/readyz", 503, "unavailable")
}
func TestFixtureStatus(t *testing.T) {
	data := fixture(t, "valid/linux-available")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, data) }))
	defer srv.Close()
	status(t, handler(t, srv.URL, time.Second), "ready", 1.0)
}
func TestInvalidLlamaSettings(t *testing.T) {
	for _, cfg := range []Config{{LlamaPort: -1}, {LlamaPort: 65536}, {LlamaPort: 8790, Port: 8790}, {LlamaPort: 8080, FixtureURL: "http://127.0.0.1:8791"}} {
		cfg.Timeout = time.Second
		if _, err := Handler(cfg); err == nil {
			t.Fatal(cfg)
		}
	}
	for _, value := range []string{"NaN", "-1", "0.1", "inf", "bad"} {
		if processing([]byte("llamacpp:requests_processing "+value)) != nil {
			t.Fatal(value)
		}
	}
}
