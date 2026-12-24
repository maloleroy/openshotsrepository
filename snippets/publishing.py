"""Make your own results public, and review those of the others."""

from collections.abc import Iterable

import openshots as osr


def ask_for_publication(server: str, collection_ids: Iterable[str], note: str):
    """Ask the moderators of a server to publish some of your private results.

    OSR_API_KEY must hold the key of your account.
    """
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
            reason = input("Reason to reject it, or nothing to approve: ")
            if reason:
                client.reject(request.id, reason=reason)
            else:
                client.approve(review)
