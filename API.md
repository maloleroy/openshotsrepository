# OSR 0.2 client extensions

The README and existing high-level functions are preserved: OSRClient, results/results_int, filter/concat/all/first/count and SamplerCache. Python 3.13+, Qiskit 2.3+ and PostgreSQL-backed OSR 0.2 are supported. The editable package and wheel build use hatchling.

## Your account and your data

Anyone can read the public data of a server. To store results, and to read your own, you need an API key, which the operator of the server gives you.

```python
import openshots as osr

client = osr.OSRClient("https://osr.example")                   # the key of OSR_API_KEY
client = osr.OSRClient("https://osr.example", api_key=my_key)   # or this one
client = osr.OSRClient("https://osr.example", api_key="")       # no key: public data only
```

**What you store is meant to be public.** You can read it, search it and reuse it at once. Everyone can once a moderator has approved it, and nobody else is told that it exists before. You have nothing more to do. By storing it, you accept the licence [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), with credit to your public name, and confirm that you have the right to publish it.

**With `private=True`, only you can read it.** All the methods that store something have this option, and so does [SamplerCache](#where-results-are-kept-and-who-can-see-them).

```python
counts = {"00": 500, "11": 500}
shot = client.store_shot(counts, backend="ibm_boston", circuit=qc, n_qubits=2)
shot.metadata.state           # "pending", then "public"
mine = client.store_shot(counts, backend="ibm_boston", circuit=qc, n_qubits=2, private=True)
mine.metadata.state           # "private"
client.keep_private([shot.id])   # change your mind, before the review

collection = client.get_collection(shot.id)
collection.state, collection.contributor

for record in client.my_records(kind="collections"):
    print(record.id, record.state, record.created_at, record.bytes)
client.record(some_id)        # the same, for one record of any kind

client.delete_record(mine.id, unused=True)   # for good, with the circuit that only it used
client.account()              # public name, role, and storage used and allowed
client.my_uploads()           # uploads that were interrupted, which use your storage too
client.delete_upload(upload_id)
```

A public record cannot be deleted, and neither can one that a moderator is reviewing or that another one uses. What will be public cannot refer to a private record: the server names it, and you can store both in the same way.

Take care of your key:

- It is sent to this server only, over https unless the server is this machine. Redirections are not followed. An address that would show the key to others raises ValueError.
- It is never in `repr`, errors or logs, nor in the local file of SamplerCache. Do not write it in your scripts: use `OSR_API_KEY`.
- If `OSR_SERVER_URL` is set, `OSR_API_KEY` is the key of that server, and is not sent to another one.
- `client.create_key("laptop")` returns a new key of your account, in `.key`, which can only be read then. `client.list_keys()` lists them, and `client.revoke_key(id)` stops one at once.

A server that refuses a request raises `OSRError`, a subclass of `httpx.HTTPStatusError`, with its explanation. `AuthenticationError` means that the key is missing, wrong, expired or revoked. A wrong key is never treated like no key, not even to read public data. `NotAllowedError` means that your account does not have a right, and `WithdrawnError` that a public record was withdrawn, for the reason in `.reason`.

## Making your data public

What you stored without `private=True` waits for a review. When a moderator starts one, the server puts all of it in one request, which you can follow. What you store after that is for the next one.

```python
for request in client.my_publications():      # newest first
    request.state, request.reason             # "pending", "approved", "rejected" or "withdrawn"
request = client.publication(request.id)      # with its records
request.left_out                              # IDs of what the moderator did not approve

client.withdraw_publication(request.id)       # change your mind while it is pending
```

- **Everything that your results refer to is published with them**: circuits, problems, executions with their job IDs, calibrations and source files. Metadata can hold dates, paths and names, so check it before you store it.
- **What is approved is exactly what was reviewed.** During the review, you can use the records, but not delete or complete them.
- **A publication cannot be undone.** Public records cannot be edited or deleted. To correct a result, store a new one with `supersedes_id` in its metadata: until it is approved, only you see the correction.
- What was rejected or left out is private again, and so is what refers to it. You can use it, delete it or ask for its publication as below.

A moderator can withdraw a public record, for example if its data turn out to be wrong. Reading it then raises `WithdrawnError`, with the `.reason`, and SamplerCache does not get its shots any more. If one of your private records refers to it, you can still use it, but not publish it.

### Publishing private data later

```python
preview = client.preview_publication([collection.id])
print(preview)                       # everything that would be public: read it

request = client.request_publication(
    preview,
    licence="CC-BY-4.0",             # anyone can reuse it, with credit to your public name
    confirms_rights=True,            # you have the right to publish it
    note="Bell states of figure 2",  # for the moderators
)
```

The preview includes everything that your records refer to. Your private solutions of the same problems are only included with `include_solutions=True`. If your records changed since the preview, `request_publication` raises an error. The request is then reviewed like the others.

### For moderators

```python
for request in client.submitted_publications():       # pending ones, of all the accounts
    review = client.review(request.id)
    print(review.publication)                         # who, why, and the list of records
    for record in review.publication.records:
        content = review.read(record)                 # Collection, bytes or dict

    client.approve(review)                            # all of it, or without some records:
    client.approve(review, leave_out=[record_id], reason="Its circuit is missing")
    client.reject(request.id, reason="Not measured on this device")

client.withdraw_records([record_id], reason="Wrong device")
list(client.moderation_log())                         # who decided what, when and why
```

Listing the pending requests first makes one for each account that stored something to be public, unless its last one still waits for your decision. `approve` publishes what `review` read, or raises an error. The records that refer to those in `leave_out` are left out as well. The records of a request can only be read through its review, and only while it is pending. You can approve your own requests, but everyone can see that you did. If other public records refer to one that you withdraw, the error names them: withdraw them as well, or use `leave_dependents=True`.

`snippets/publishing.py` has an example for each side.

## Typed collections and streaming

```python
from openshots import OSRClient

with OSRClient() as client:
    for collection in client.iter_collections(result_kind="hardware_counts", backend="ibm_boston"):
        print(collection.id, collection.metadata["shots"])
        for state, occurrences in collection.iter_entries():
            pass  # state is an integer with up to 256 bits
```

`query_shots()` and `.all()` materialize Shot objects as before. Query iteration loads one collection at a time; `Collection.iter_entries()` loads only one binary block. `Collection.values(as_int=True)` explicitly materializes a distribution. Float collections stay accessible through the collection API and are never silently converted to counts. `ShotMetadata.timestamp` is ingestion time; `executed_at` is separate and can be unknown.

Use `store_collection(values, metadata=...)` for count/float mappings, or `store_entries(sorted_entries, metadata=..., idempotency_key=...)` for bounded-memory uploads. Entries must be unique and numerically sorted, states must fit the declared width, and counts must be positive u32. Retries verify the uploaded chunks; changed content under the same key fails. For resumable custom importers, use start_upload/upload_status/put_chunk/finalize_upload.

`store_entries` supplies the expected chunk count at atomic finalization, preventing shorter retries from storing leftover staged chunks. Custom upload workflows should also use `finalize_upload(id, expected_chunks=N)`; omitting the assertion stores all staged chunks.

`store_circuit(qc, problem_id=..., qaoa_p=..., data=...)` fingerprints bound QASM3 bytes. Circuits unsupported by QASM3 export (for example initialize) use an explicit artifact-sha256-v1 QPY fingerprint. Use `store_artifact`, `create_resource`, `get_resource` and `iter_resources` for original circuit archives, sources, problems, solutions, calibration and executions. `get_artifact` validates the content checksum. Every server resource ID is UUIDv4; fingerprints are separate content hashes.

## Equivalent problems

Two problems can be the same up to a variable change: relabelled variables, complemented bits, a positive scale or a constant. The server finds them and says how to translate the states of one into the states of the other. State the objective as a QUBO or an Ising problem; for an unconstrained `maxcut` with weighted `edges`, it is derived.

```python
problem = client.create_resource("problems", {
    "kind": "portfolio",
    "n_variables": 3,
    "data": {"quadratic_objective": {
        "form": "qubo",  # or "ising", with spin = 1 - 2 * bit
        "sense": "minimize",
        "linear": [[0, -1.5], [2, 3]],
        "quadratic": [[0, 1, 0.1], [1, 2, 4]],
    }},
})
found = client.equivalent_problems(problem["id"])
for other in found.problems:
    other.problem["id"]
    other.mapping.apply("011")                    # state of the other problem
    other.mapping.objective(-1.5)                 # its objective, as an exact Fraction
    other.mapping.inverse().apply("110")          # back to a state of this problem
```

`StateMapping.apply` takes an integer or a bitstring and returns the same type. Bit i is variable i, bit 0 is the least significant, and strings show the most significant bit first. `first.then(second)` composes two mappings. To translate counts, apply the mapping to each key: `{mapping.apply(state): n for state, n in counts.items()}`.

The list covers the problems that you can read. An empty one is only conclusive if `found.complete` is true: otherwise, problems of the same size are still undecided, or `limit=` was reached. `equivalent_problems` raises ValueError when the problem itself is undecided (`unknown`) or states no quadratic objective (`not_applicable`); `problem["equivalence"]` holds the status, the reason and the `canonical_hash`, which `iter_resources("problems", canonical_hash=...)` accepts as a filter.

Coefficients are compared exactly, as the decimals that Python prints: `0.1 + 0.2` and `0.3` are different, and so is a copy scaled by a rounded factor. Prefer integers when you can. The full definition and its limits are in the server's `docs/api.md`.

Equivalence relates ideal problems. Equivalent problems run on different qubits, with different noise, so their counts are not interchangeable and SamplerCache never uses it.

## SamplerCache

```python
import openshots as osr

sampler = osr.SamplerCache(qiskit_sampler)
job = sampler.run(circuit, shots=1024)  # stored shots, or a real job
job.from_cache                          # True if nothing was executed
job.result()                            # a miss is stored when its result is read
```

The wrapper supports V2 PUB batches, parameter sweeps and classical registers, plus legacy V1 samplers. Reused V2 results are normal Qiskit PrimitiveResult/SamplerPubResult/DataBin/BitArray objects, with joint register correlations. The methods of real jobs stay available on delegated ones.

### Where results are kept, and who can see them

| Setting | Looks up | Stores |
| --- | --- | --- |
| `SamplerCache(sampler)` | this machine | this machine |
| `SamplerCache(sampler, client)` | this machine, then the server of `client` | this machine |
| `SamplerCache(sampler, client, upload=True)` | this machine, then the server | this machine, and the server, where it will be **public once it is approved** |
| `SamplerCache(sampler, client, upload=True, private=True)` | the same | this machine, and the server, where it is **private to your account** |
| `auto_store=False` with any of these | the same | nothing on this machine |

With `auto_store=False`, the local file is read if it exists, and never written. The runs received from a server stay in memory as long as the object, so that no shot is returned twice. **A replay then depends on the server**: it must answer, and runs added in the meantime can change which shots you get.

A server gives the runs of your account, if the client has an API key, and the public ones. It never gives the private runs of someone else. `upload=True` needs a key, and shares the circuits, options, dates and job IDs with the counts. Nothing is sent without it.

Without `client`, no server is contacted, whatever `OSR_SERVER_URL` says: even a lookup tells a server which circuits you are working on. A lookup on a server sends the hash of the circuit, the backend, the sampler options and the width.

The local store is an SQLite file that only you can read: `openshots/runs.sqlite3` in the user's cache directory, or the file given by the environment variable `OSR_CACHE_PATH` or by `store=`. Several processes can use it at once, on a local disk; SQLite's locks are not reliable on some network drives.

```python
store = osr.LocalStore()                  # or osr.LocalStore(Path("project.sqlite3"))
store.path, store.count()
store.clear()                             # erase every result of the file
osr.SamplerCache(sampler, store=store)
```

A damaged file raises `LocalStoreError` instead of returning doubtful results, and so does a file written by a newer version. The file is not encrypted. It never holds your API key.

### What is reused

A stored run answers a request only if all of these are the same:

- the backend, by name, and the measured width;
- the sampler options that can change the distribution (below);
- the circuit, at the chosen [match level](#match-levels).

Only raw hardware counts are reused. The kind of counts comes from the backend: simulators and mock devices are never reused, nor are samplers whose backend does not tell. Declare `result_kind="hardware_counts"` if yours does not. V1 samplers can reuse stored shots, but return quasi-probabilities, which are never reused. `executed_after`, `executed_before` (ISO 8601 with a time zone) and `calibration_id` narrow the reuse; runs whose execution time is not known do not pass the time limits.

**Options.** They are read from the samplers of `qiskit-ibm-runtime`. Dynamical decoupling, twirling, `rep_delay`, `init_qubits` and `meas_type` must be equal, as well as the calibration and the fractional gates of the loaded backend. An option that is not set is left to the provider: it differs from an explicit value, even if this value is the default today. The options that cannot change the distribution, such as job tags, are ignored: `openshots.samplers.IGNORED_OPTIONS` lists them with the reasons. The cache steps aside, with a warning, when it cannot be sure: experimental options, a runtime image, an option that this version does not know, or another sampler class. For the latter, declare the options yourself, and list everything that can change the distribution:

```python
osr.SamplerCache(my_sampler, options={"twirling": True, "mitigation": "none"})
```

A call with other run options than `shots` always goes to the sampler, and is not recorded.

### Repeated requests

Within one object, no shot is returned twice. If 3000 shots of a circuit are stored, three requests for 1000 get three disjoint parts, and the fourth is executed. A call is answered as a whole: if one circuit of a batch or one point of a sweep misses, the sampler runs the whole call, and no stored shot is used up.

A new object starts again from the beginning, so a script that is run again gets the same shots in the same order, and costs nothing. Results stored later, by this script or another, do not change what it gets.

Shots are drawn without replacement, in an order fixed by the identifier of the run (`osr-shot-order-v1`: shot `i` of the histogram, sorted by state, gets the `i`-th 64-bit little-endian word of SHAKE-256 of `osr-shot-order-v1:<run id>`, and shots are used by increasing word). This is not the order of the measurements, which is not stored: results say `shot_order: "reconstructed_from_counts"`.

Limits to keep in mind when you compute error bars:

- Parts of one run share its calibration and its drift. They differ by shot noise only, unlike jobs submitted at different times.
- Two objects, two processes or two people get **the same** shots for the same requests. Use one object for the repetitions of an experiment.
- A replay is identical if the results were read in the order of the calls. If other programs stored the same circuits while the script was first running, a later replay can group the runs differently.

### Origin of a result

```python
job.result()[0].metadata["osr"]
# {"reused": True, "match": "physical", "shot_order": "reconstructed_from_counts",
#  "collection_ids": [[...]],
#  "runs": [[{"run_id": ..., "server": None, "match": "physical", "shots": [0, 1000],
#             "run_shots": 3000, "executed_from": ..., "executed_to": ...,
#             "state": None, "contributor": None}]]}
```

`runs` and `collection_ids` have one list per point of the sweep. `server` is None for a run that was measured on this machine. For the others, `state` and `contributor` are those of the time when the run was copied. V1 results have the same fields in their metadata.

### Results from a server

The client checks that the circuit has the hash that was asked for, that backend, options and width are the same, and that the counts match their checksums and total. Records that fail are skipped, and a server that does not answer only causes a warning. A wrong API key raises an error before any job is submitted. Runs that are used are copied to the local store, unless `auto_store=False`, so that a replay does not depend on the server. They are only used again by objects that are given the same server, and copies of private runs only with a key of the same account. **A later correction or withdrawal does not reach these copies**: call `store.clear()` to forget them.

**These checks cannot tell whether a result was really measured.** Public results are as trustworthy as their contributors.

## Match levels

SamplerCache and searches accept the same `match`:

| `match` | Two circuits are the same if | Default for |
| --- | --- | --- |
| `"exact"` | they are identical, including the names of the registers and the place of their bits | searches |
| `"physical"` | they ask the hardware to do the same | SamplerCache |
| `"ideal"` | they have the same results on a perfect machine | nothing |

```python
osr.results().filter(backend=backend, circuit=qc, match="physical")
osr.SamplerCache(sampler, match="ideal")
```

**physical** ignores the names of circuits and registers, labels, metadata, the global phase, the order of instructions that share no qubit, and which classical bit receives which result: counts come back [in the bits of your circuit](#order-of-the-bits). It also ignores `rz` and other diagonal gates directly before the last measurement of a qubit, if the target of the backend says that they take no time on this qubit. Everything else matters: qubits, angles to the last digit, barriers, delays and their units, the direction of symmetric gates, the size of the circuit. Circuits with control flow, custom gates or a classical bit that is measured twice have no physical form, and are matched exactly.

It is the default of SamplerCache because it cannot mix circuits that a device would treat differently, and avoids needless jobs. Searches keep `exact`, so that existing scripts return the same results. In a search, give the Qiskit backend itself instead of its name to ignore the gates that take no time.

Each level includes the previous one.

**ideal** compares the exact distributions of the classical bits from |0...0>, with a tolerance of 1e-9 on their total variation distance. Two compilations of a circuit match, and so does a circuit whose gates were folded to amplify its noise. **On hardware, such circuits give different results.** Use this level to gather data about a distribution, not to compare noise. SamplerCache only uses it if you ask, on the same backend with the same options, and says so in the metadata.

A comparison has three outcomes: match, no match, or undecided, which never counts as a match. Circuits are undecided when more than 20 qubits matter for their results (idle ones are removed, and ancillas count), when they need too many operations, or when they have no physical form. At most 200 circuits are compared with one, within a fixed number of operations, about 20 seconds. A search looks at the 1000 newest results that meet its other filters, in addition to those of circuits that are the same at the `physical` level. Searches at both levels report what they left out:

```python
query = osr.results().filter(circuit=qc, match="ideal")
shots = query.all()
query.report           # SearchReport(matched=3, rejected=12, undecided=1, unchecked=0, ...)
query.report.complete  # False: results may have been missed
```

`iter_collections`, `iter_shots` and `query_shots` accept `match=` too, and `report=osr.SearchReport()`.

### Order of the bits

Circuits that are the same at the `physical` level can put the same measurements in different classical bits. SamplerCache and searches move the bits of their results to those of the circuit you give, for counts and for weights. The rest of the record still describes the circuit that was measured, and says so:

```python
collection = next(client.iter_collections(circuit=qc, match="physical"))
collection.bit_order    # None: the states are those stored on the server
                        # (2, 0, 1): bit 0 of a state is the stored bit 2, and so on
collection.metadata     # the stored record, with the hash of the circuit that was measured
query.all()[0].metadata.bit_order                # the same, for a Shot
client.get_collection(collection.id).values()    # the states as they are stored
```

Checksums, order and totals are checked on the stored data, before the bits are moved. Bits that no measurement sets go to bits that no measurement sets. `iter_entries()` still reads one block at a time, but moved states are not sorted.

A result whose bits cannot be placed for sure is left out with a warning, and counted in `query.report`: its circuit has no valid physical form on the server, or it comes after the limits on what one search reads (1000 circuits, 100 MB).

`client.iter_collections(physical_hash=...)`, without a circuit, is the raw filter of the server: each result keeps the bits of its own circuit. Read their `outputs` before you add them up.

Circuits stored by older versions have no physical form. Searches find them with `exact` only, and `ideal` counts them as undecided.

The physical form is a text, hashed with SHA-256 (`osr-physical-v1`): a line `osr-physical-v1`, a line `qubits N`, then one instruction per line, `name qubit qubit | angle angle`, with angles as hexadecimal floating-point numbers and a unit before the duration of a delay. The order is the smallest one, by name and qubits, among those that keep the sequence of every qubit.

### Changes from earlier versions of 0.2

- The hash of a circuit changes if its registers do not follow the order of its bits, as with `ClassicalRegister(bits=[b1, b0])`. It was the hash of a circuit with other counts. A comment with the positions now ends the OpenQASM text.
- Searches with `match="physical"` or `"ideal"` return counts in the bits of the circuit that is given.
- SamplerCache used the server of `OSR_SERVER_URL` by default, and published every new result. It now works on this machine only. Give `client` to look up on a server, and `upload=True` as well to store new results there.
- Storing anything on a server needs an API key. What is stored is public once a moderator has approved it, or never with `private=True`. It was public at once.
- The errors of a server are `OSRError`, with its explanation. They are still `httpx.HTTPStatusError`.
- The file of the local store has a new format, with the account of private runs. Older files are upgraded when they are opened, and older versions refuse the new ones.
- `auto_store` only controls the local store.
- Sampler options are part of the match. Results stored until now have no recorded options: they can be searched, but are not reused. `sample_cache` requires `sampler_options`, and draws from one exact circuit.
- Repeated requests return new shots, then run the sampler. They returned the same shots.
- Samplers whose options or kind of backend cannot be read are not reused any more, unless you declare them.
- Inconsistent data from a server is skipped with a warning. It raised an error.
- `executed_after` and `executed_before` need a time zone, and are checked when the object is created.
- Storing circuits requires a server that knows physical forms: update the server first.

## Filters and server setup

`results([fields.solution(int), fields.estimate])` also supports the field descriptors already exposed by the package. The solution projection means the most frequent observed outcome; it does not assert problem optimality. Missing estimates remain None. Metadata filters such as problem_id, qaoa_p, result_kind, execution time and include_superseded can be passed to `.filter()`; typed distributions use the collection API.

Both the unchanged README expression and ordinary parenthesized `&` expressions work. Python `and` raises an explicit error because it would otherwise drop a condition. Prefer `(backend == name) & (n_qubits == width)`.

The functions in `snippets/` show mitigation callbacks, combined counts, expression filters, field projections, sampler caching and publication. They accept your bound circuit and provider objects explicitly and perform no network calls at module import. These examples are included in the formatting and lint checks.

The server now requires DATABASE_URL for PostgreSQL. See `../server/docs/deployment.md`, `api.md`, `database-design.md` and `importing.md` for startup, immutable versions, binary encoding and historical-data imports. No public deployment is performed by the local test suite.
