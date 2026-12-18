# Engineering guide: API conventions

This document describes fictional Northstar Works conventions for the local portal sample.

## Request and response shape

Use resource-oriented paths and standard HTTP methods. Return JSON with stable field names. Validate request fields at the API boundary and return a clear client error for invalid input. Do not silently reinterpret a malformed request.

## Errors

Use a consistent error object containing a short code, a user-readable message, and a request identifier when available. Keep internal stack traces in service logs. An error message should give the caller a next step when one is known.

## Pagination

Collection endpoints should use explicit pagination parameters and return continuation information. Set a reasonable maximum page size. Document the sort order so clients can safely request the next page.

## Compatibility

Prefer additive changes to response fields. If a field must be removed or its meaning must change, publish a deprecation period and coordinate with known clients. Version a breaking API contract deliberately.

## Idempotent operations

For operations that may be retried by clients, define whether repeating the same request creates duplicate work. Use an idempotency key where an operation must be safely repeated. Document how long the key is retained.

## Documentation and tests

Keep the API schema, examples, and tests aligned with runtime behavior. Include an example request and response for new endpoints and cover both a successful request and invalid input.
