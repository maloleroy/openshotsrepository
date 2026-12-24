"""Wrap an existing Qiskit sampler without executing jobs at module import."""

from qiskit import QuantumCircuit

import openshots as osr


def run_cached(qiskit_sampler, qc: QuantumCircuit, *, shots: int = 1024):
    """Provide a bound measured circuit appropriate for the sampler's backend.

    Results are kept on this machine. No server is contacted.
    """
    sampler = osr.SamplerCache(qiskit_sampler)
    job = sampler.run(qc, shots=shots)
    # A hit uses raw hardware counts of the same circuit, backend and options.
    # A miss calls the provider; .result() stores the returned result once.
    return job, job.result()


def repeat(qiskit_sampler, qc: QuantumCircuit, *, times: int, shots: int = 1024):
    """Repeat an experiment: the same object never returns the same shots twice.

    Calling this function again replays the same results without any new job.
    """
    sampler = osr.SamplerCache(qiskit_sampler)
    return [sampler.run(qc, shots=shots).result() for _ in range(times)]


def run_shared(
    qiskit_sampler, qc: QuantumCircuit, server: str, *, upload=False, private=False
):
    """Use the results of a server as well, and store new ones there if asked.

    The server gives the public results, which are as trustworthy as their contributors,
    and those of your account if OSR_API_KEY holds its key. What you upload is for
    everyone once it is approved, unless it is private.
    """
    with osr.OSRClient(server) as client:
        sampler = osr.SamplerCache(
            qiskit_sampler, client, upload=upload, private=private
        )
        result = sampler.run(qc).result()
    return result, result[0].metadata.get("osr")  # None if it was just measured
