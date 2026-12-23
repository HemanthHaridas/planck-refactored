# What does a Planck binary need before it will run?

Answered 2026-09-28 (updated 2026-12-22 for B4 build isolation, B5 unlicensed unit tests, and the Boys-blob Worker note). Status lives in `vault/Status/`.

## Answer

Every production Planck executable (`hartree-fock`, `planck-dft`, `planck-mpi`) and every Boys-dependent test binary needs a valid license file, and — on a cold cache, see [Caching](#caching) — network access at startup. If the license is missing or invalid, the binary exits before it reads its input. Unit tests that do not call the Boys function (the 13-test unlicensed native subset in CI, B5/#194; see `docs/CI.md`) run without a license. This page explains what the license gate checks, where the license and cache go in build-tree vs installed runs, and what to do when the check fails.

## Why the check exists

Planck computes the Boys function with a tuned implementation that is not
part of this repository. The compiled library is distributed separately,
in encrypted form. A license contains the key that decrypts it. The source
code here is readable and buildable without a license, but running a
binary requires one.

The repository itself is licensed under PolyForm Noncommercial 1.0.0 (see
`LICENSE`), a source-available (non-OSI) license permitting noncommercial
research, educational, and personal use. A runtime license is a separate
thing: it lets you run the binaries, and it does not change the terms under
which you can use the source.

## Getting a license (academic, student, and peer-review access)

Licenses are issued free of charge for noncommercial academic research,
coursework, and manuscript peer review, one per person, group, or review
assignment. To ask for one, contact the maintainer listed in `CITATION.cff`,
say what you intend to use Planck for, and give the machines or cluster you
will run it on. A license is a single `license.json` file.

- **Academic and classroom licenses:** Issued for the duration of a course or
  research project (typically 12 months) and renewable on request to the
  maintainer with no change to terms for noncommercial use.
- **Peer-review licenses:** Upon editorial request during journal submission,
  reviewers receive a dedicated `license.json` valid for the entire review and
  revision cycle (renewable on request if review extends further), paired with
  the pinned `library_version` (e.g. `1.2.1`) and archived encrypted binary
  blobs so all numerical tables and tests can be reproduced without altering
  the source build.

Treat `license.json` like a credential. Don't commit it or pass it on to
anyone else. The repository's `.gitignore` already ignores it at any depth.

## Numerical validation and upward-recurrence stability

Because the optimized Boys evaluator is distributed in encrypted binary form,
its mathematical accuracy is independently audited by `planck-boys-validation`
(`tests/boys_validation.cpp`) against a ~31-digit double-double reference
across $T = 0$ ($F_m(0) = 1/(2m+1)$), small $T$, intermediate spline
intervals, asymptotic/underflow regimes ($T$ up to $10^{12}$), and angular
momentum orders $0 \le m \le 40$ (covering beyond $g/h/i$ shells and ERI
derivatives; `planck_boys` returns values up to `m_max = 65`, with
downward-recurrence boundary columns $m > 55$ losing precision at moderate
$T$). The test also demonstrates why naive upward recurrence
$F_{m+1}(T) = [(2m+1)F_m(T) - e^{-T}]/(2T)$ cannot be used at small $T$:
subtracting nearly equal terms amplifies rounding error by $(2T)^{-m}$,
reaching a relative error of $\sim 3.4\times 10^{27}$ by $m=12$ at $T=10^{-3}$.

## Where the license goes

Since B4 (`docs/BUILD_ISOLATION.md`, #196), runtime resource lookup is handled by `src/base/resource_paths.h` and depends on whether you run from an install tree or a build tree:

| Mode | License goes at | Cache goes at |
|---|---|---|
| **Installed binary** (`<prefix>/bin/...`) | `<prefix>/license.json` (resolved relative to the executable) | `<prefix>/boys_cache/` |
| **Build-tree binary** (`<build>/...`) | `<PLANCK_BUILD_RUNTIME_DIR>/license.json` (default `<build>/runtime/license.json`) | `<PLANCK_BUILD_RUNTIME_DIR>/boys_cache/` |

Binaries refuse to run if moved outside both their configured build directory and a valid install tree's `bin/`. No runtime environment variable overrides the license or cache path; `PLANCK_BUILD_RUNTIME_DIR` is a configure-time CMake cache variable.

Separately, basis sets are found under `<prefix>/share/basis-sets` (installed) or `<source>/basis-sets` (build tree), and setting `BASIS_PATH` overrides that. The two are independent: setting `BASIS_PATH` has no effect on where the license is looked for.

## What happens at startup

1. The license is read and its signature is checked against a public key
   built into the binary. A missing file, an edited file, or an expired
   license stops the run here.
2. The encrypted Boys-function library matching the license's
   `library_version` and your platform is obtained — from the local cache if
   a fresh-enough entry exists (see [Caching](#caching) below), otherwise
   downloaded over HTTPS using `curl`.
3. The library is decrypted with the key in the license, and loaded
   directly from memory. It is never written anywhere you'd find it later:
   Linux keeps it in an anonymous in-memory file, and macOS uses a
   temporary file that is deleted immediately.
4. The calculation starts.

This happens once per process start. A geometry optimization or frequency
run fetches once, not once per step.

## Caching

The encrypted library blob (step 2 above) is cached in `boys_cache/` next to
`license.json` (`<prefix>/boys_cache/` when installed, or
`<PLANCK_BUILD_RUNTIME_DIR>/boys_cache/` from a build tree). This is public
ciphertext — the same bytes anyone can already download without a license —
so caching it doesn't weaken anything; only decrypting it needs your license's key.

A cache entry is used as long as it's no more than a week old. Past that,
the next run re-fetches and refreshes it, even if your license itself is
still valid for much longer — this keeps some periodic network contact
happening rather than letting a long-lived license mean "never touches the
network again." If a cached entry fails to decrypt (a corrupted or
truncated file on disk), it's deleted and fetched again automatically,
once, before the run gives up.

There's no environment variable or flag for this — the cache always lives
at the fixed path above, the same non-overridable pattern as
`license.json` itself. If you need to clear it, delete the directory; it's
recreated on the next fetch.

Practical effect: after a first successful run, machines without reliable
outbound network access can keep working for up to a week (or until the
license itself would have expired anyway, whichever is sooner) as long as
the cache directory persists between runs.

### Under MPI

`planck-mpi` checks the license on every rank. If any rank's license is
missing or invalid, the whole job exits, cleanly and without hanging. Only
rank 0 downloads the library, and it passes the bytes to the other ranks
over MPI. Each rank then decrypts and loads its own copy. Every node in
the job therefore needs `license.json` at the configured prefix, but only
the node running rank 0 needs outbound network access.

## Requirements

- **Network access at startup, on a cold cache.** The binary has to be able
  to reach the library host over HTTPS the first time, and again roughly
  weekly thereafter (see [Caching](#caching)). Air-gapped machines and
  sandboxes with no outbound network can only run Planck by first warming
  the cache elsewhere and copying `<prefix>/boys_cache/` over.
- **`curl`** on your `PATH`.
- **OpenSSL 3** (`libcrypto`), found at configure time. On macOS, the
  Homebrew `openssl@3` works.
- **A supported platform:** `macos-arm64` or `linux-x86_64`. Building on
  any other OS/architecture combination fails at compile time with a
  clear error, rather than at runtime.

## Troubleshooting

Every failure is reported as a single `License Error` line naming what
went wrong, and the binary exits with a non-zero status.

| Message mentions | Likely cause | Fix |
|---|---|---|
| the license path / cannot open | No `license.json` at `<prefix>/license.json` (installed) or `<PLANCK_BUILD_RUNTIME_DIR>/license.json` (build tree) | Put `license.json` at the expected runtime directory (see `docs/BUILD_ISOLATION.md`) |
| signature, license JSON, base64 | The file was edited, truncated, or is not a Planck license | Use the file exactly as you received it |
| expired | The license's expiry date has passed | Ask for a renewal |
| fetch / curl | No network, a proxy blocking the host, or `curl` missing | Check outbound HTTPS from that machine (from rank 0's node under MPI) |
| decrypt | The license doesn't match this library version, or a fetched/cached blob was corrupted | A corrupted cache entry is retried automatically once (fetched fresh, cache entry replaced). If it still fails after that, the license and the library version don't match, so contact the maintainer |
| resolve `planck_boys` | The library loaded but has an unexpected layout | Report it; this should not happen with a matching license |
| resolve `planck_boys_batch` | The license is for library version 1.1.0 or earlier; this build needs 1.2.0 or later | Ask for a 1.2.0 license |

When you report a problem, include the full `License Error` line, the
platform, and `library_version` from your `license.json`. Don't send the
whole file: it contains the decryption key.

## For developers

- Production binaries and Boys-dependent test binaries go through the license check, so full `ctest` and `tests/run_regressions.py` need `license.json` in the runtime directory and network access on a cold cache. Unlicensed unit tests (13 native tests in CI, B5/#194) do not link or invoke the Boys loader and run without a license. There is deliberately no build option that skips the check in licensed binaries.
- The loader is in `src/lookup/loader/`. `boys()` and `boys_vec()` in `HartreeFock::Lookup` are thin calls into the loaded library. Calling them before startup has loaded it is a programming error, and fails an `assert` rather than returning wrong integrals.
- `src/lookup/keys/` holds the public verification key. `src/lookup/loader/signing_key.cpp` is generated from it by `generate_embedded_key.py`; don't edit it by hand.
- `src/lookup/loader/cache.{h,cpp}` implement the blob cache mechanics (read/write/evict) as pure functions over a directory; `orchestrator.cpp` owns the policy (when a cached entry is fresh enough, the decrypt-failure retry). Configure-time path headers (`cache_path.h`, `license_path.h`, `basis.h`) are generated into `<build>/generated/include/planck/config/` (B4, `docs/BUILD_ISOLATION.md`), never into `src/`.
- **Blob hosting note (maintainer):** The encrypted Boys core blobs are served by a Cloudflare Worker (`../planck-boys-core/worker/`) proxying the private repository's releases with a fine-grained GitHub PAT. If that PAT expires, every fetch returns HTTP 404 (`GitHub returned 401` in the body) and licensed runs fail once their 7-day cache ages out — renew the Worker PAT before expiry.
