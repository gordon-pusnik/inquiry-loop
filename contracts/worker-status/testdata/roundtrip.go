// Test-only bridge. Read exactly one raw snapshot so duplicate fields and
// encoding errors reach the production reader intact. Null means rejection.
package main

import (
	"encoding/json"
	"io"
	"log"
	"os"

	workerstatus "github.com/gordon-pusnik/inquiry-loop/contracts/worker-status"
)

func main() {
	payload, err := io.ReadAll(os.Stdin)
	if err != nil {
		log.Fatal(err)
	}
	status, err := workerstatus.Parse(payload)
	if err != nil && status != nil {
		log.Fatal("partial snapshot returned on error")
	}
	if err := json.NewEncoder(os.Stdout).Encode(status); err != nil {
		log.Fatal(err)
	}
}
