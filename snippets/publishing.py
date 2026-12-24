"""Share your results with everyone, and review those of the others."""

from collections.abc import Iterable

from qiskit import QuantumCircuit

import openshots as osr


def share(server: str, counts: dict[str, int], qc: QuantumCircuit, backend: str):
    """Store counts and their circuit, for everyone once a moderator approves them.

    OSR_API_KEY must hold the key of your account. You accept the licence CC-BY-4.0, and
    must have the right to publish them. With private=True, only you could read them.
    """
    with osr.OSRClient(server) as client:
        return client.store_shot(
            counts, backend=backend, circuit=qc, n_qubits=qc.num_clbits
        )


def follow_reviews(server: str):
    """Print what the moderators decided about your results."""
    with osr.OSRClient(server) as client:
        for request in client.my_publications():
            print(request, request.reason or "")


def publish_private_results(server: str, collection_ids: Iterable[str], note: str):
    """Ask for the publication of results that you stored with private=True."""
    with osr.OSRClient(server) as client:
        preview = client.preview_publication(collection_ids)
        # Metadata can hold job IDs, dates and paths: read what will be public.
        print(preview)
        if input(f"Publish them for good, under {osr.LICENCE}? [y/N] ") != "y":
            return None
        return client.request_publication(
            preview,
            licence=osr.LICENCE,
            confirms_rights=True,  # you have the right to publish them
            note=note,
        )


def review_requests(server: str):
    """Decide about each pending request. OSR_API_KEY must be the key of a moderator."""
    with osr.OSRClient(server) as client:
        for request in client.submitted_publications():
            review = client.review(request.id)
            print(review.publication)
            for record in review.publication.records or []:
                content = review.read(record)
                if isinstance(content, osr.Collection):
                    print(content.metadata, content.values())
            if input("Reject all of it? [y/N] ") == "y":
                client.reject(request.id, reason=input("Reason: "))
                continue
            wrong = input("IDs of records to leave out, if any: ").split()
            reason = input("Reason: ") if wrong else None
            client.approve(review, leave_out=wrong, reason=reason)
