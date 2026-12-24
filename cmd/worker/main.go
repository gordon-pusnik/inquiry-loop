// Command worker observes a local runtime without starting an inference engine.
package main

import (
	"context"
	"flag"
	"log"
	"net"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/gordon-pusnik/inquiry-loop/internal/worker"
)

func main() {
	var cfg worker.Config
	flag.IntVar(&cfg.Port, "port", 8790, "loopback listener port (0 selects a free port)")
	flag.StringVar(&cfg.FixtureURL, "fixture-url", "", "loopback URL serving a worker status v1 fixture")
	flag.IntVar(&cfg.LlamaPort, "llama-port", 0, "existing single-model llama-server port on 127.0.0.1 (instead of -fixture-url)")
	flag.StringVar(&cfg.RuntimeID, "runtime-id", "primary", "runtime ID in the fixture")
	flag.DurationVar(&cfg.Timeout, "timeout", 2*time.Second, "deadline for each readiness probe")
	flag.Parse()
	if cfg.LlamaPort != 0 {
		cfg.LlamaKey = os.Getenv("INQUIRY_WORKER_LLAMA_KEY")
	}
	listener, err := worker.Listen(cfg.Port)
	if err != nil {
		log.Fatal(err)
	}
	cfg.Port = listener.Addr().(*net.TCPAddr).Port
	handler, err := worker.Handler(cfg)
	if err != nil {
		listener.Close()
		log.Fatal(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	log.Printf("Worker listening at http://%s", listener.Addr())
	if err := worker.Serve(ctx, listener, handler); err != nil {
		log.Fatal(err)
	}
}
