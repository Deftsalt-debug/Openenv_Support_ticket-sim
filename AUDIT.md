# Support triage review

At `e30becd` this is a seeded support-ticket simulator with local, HTTP and WebSocket entry points, three graded tasks and two optional model runners. I reviewed the client, models, data, graders, server, inference programs, tests and build metadata. The 57 original tests passed under Python 3.14. They exercised local behavior but missed these cases.

## Reproduced defects

- Two independent HTTP clients shared one global episode. Resetting client B changed the task seen by A. The remote client discarded cookies. Invalid JSON reset an episode with a 200 response. An unknown priority returned 500 with a Python traceback. The socket could close on a non-object message.
- Across seeds 0–99, task 3 only sampled the first 10 of 15 templates. The README and metadata claimed 16. Template labels were shared by reference. Draft grading with the default empty customer name raised `IndexError`. Whitespace could evade empty-action scoring.
- The model runners duplicated response parsing. JSON arrays could crash the next step. One client initialized at import with a dummy key and printed raw provider errors. No evidence accompanied the advertised model scores.
- Two different container recipes, three port conventions, duplicated dependency ranges and no Docker ignore file made deployments hard to reproduce. The wheel lacked a named package for its advertised exports. The core imported no OpenEnv SDK code but installed a large optional stack. No CI or type/lint checks existed.

## Plan and compatibility

1. Fix sampling and grading without changing task sizes, scoring weights, the easy and medium queues or the local API. The same hard seed now yields a different, deterministic sample. Compare runs only within the same generator version.
2. Isolate HTTP clients with random, expiring session cookies, a bounded in-memory store and one server worker. Keep flat and wrapped responses, empty reset, direct and wrapped actions and per-socket episodes. Stateless scripts must keep cookies across requests. Decline malformed input before mutating state. Restrict browser access to same-origin by default.
3. Share model parsing, remove import-time network configuration and test with fake responses. Make the SDK an optional extra. Keep both CLI entry points. Use one container definition, build a wheel, test its imports and smoke-test the container in CI.
4. Replace speculative baseline percentages with runnable examples. Both metadata files declare BSD-3-Clause but no license file or verified copyright holder was supplied. Confirm ownership and license text before redistribution. This review adds no license grant.

Use synthetic data only. Cookie isolation does not authenticate people. Sessions expire on restart, and exposing a public multi-worker service would require a shared store, authentication and deployment-level limits. Live model billing, a hosted Space and compatibility with external training orchestration remain separate checks.
