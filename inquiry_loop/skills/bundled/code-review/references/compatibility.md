# Compatibility checks

- Can a new reader open the last released format? Check missing fields,
  explicit nulls and unknown values separately.
- Can an older client still use newly written data during a rolling upgrade?
  Identify which writer and reader versions must coexist.
- If a migration stops halfway, what happens on retry? Check the point where
  the version marker changes relative to the data write.
- Look for a fixture from the previous release. A round trip through the new
  writer and reader alone cannot establish backward compatibility.
