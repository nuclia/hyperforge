from __future__ import annotations

import hashlib
import re
from collections.abc import AsyncIterator
from datetime import datetime

from nucliadb_models.conversation import (
    Conversation,
    InputMessage,
    InputMessageContent,
    Message,
    MessageFormat,
)
from nucliadb_models.filters import CatalogFilterExpression, Label
from nucliadb_models.metadata import UserClassification, UserMetadata
from nucliadb_sdk import NucliaDBAsync, exceptions

# Every resource the harness writes carries a `hyperforge/{namespace}:{kind}`
# label. Listings filter on it alone; the whole labelset marks agent data.
LABELSET = "hyperforge"
SAFE_ID = re.compile(r"^[a-zA-Z0-9:_-]+$")
CATALOG_PAGE_SIZE = 200


def safe_id(value: str) -> str:
    if SAFE_ID.match(value) and len(value) <= 100:
        return value
    return hashlib.sha256(value.encode()).hexdigest()[:32]


def json_message(ident: str, timestamp: datetime, text: str) -> InputMessage:
    return InputMessage(
        ident=ident,
        timestamp=timestamp,
        content=InputMessageContent(text=text, format=MessageFormat.JSON),
    )


class NucliaDBNamespace:
    """A harness namespace in a NucliaDB knowledge box, via an explicit client."""

    def __init__(
        self, client: NucliaDBAsync, kbid: str, *, namespace: str = "harness"
    ) -> None:
        if not SAFE_ID.match(namespace):
            raise ValueError(f"Invalid namespace: {namespace!r}")
        self.client = client
        self.kbid = kbid
        self.namespace = namespace

    def label(self, kind: str) -> str:
        return f"{self.namespace}:{kind}"

    def labelled(self, kind: str) -> UserMetadata:
        return UserMetadata(
            classifications=[
                UserClassification(labelset=LABELSET, label=self.label(kind))
            ]
        )

    def label_filter(self, kind: str) -> CatalogFilterExpression:
        return CatalogFilterExpression(
            resource=Label(labelset=LABELSET, label=self.label(kind))
        )

    async def get_conversation_page(
        self, slug: str, field_id: str, page: int
    ) -> Conversation | None:
        try:
            field = await self.client.get_resource_field_by_slug(
                kbid=self.kbid,
                slug=slug,
                field_type="conversation",
                field_id=field_id,
                query_params={"show": ["value"], "page": page},
            )
        except exceptions.NotFoundError:
            return None
        return field.value if isinstance(field.value, Conversation) else None

    async def iter_messages(
        self, slug: str, field_id: str, *, recent_first: bool = False
    ) -> AsyncIterator[Message]:
        first = await self.get_conversation_page(slug, field_id, 1)
        if first is None:
            return
        pages = max(1, first.pages or 0)
        order = range(pages, 0, -1) if recent_first else range(1, pages + 1)
        for page in order:
            value = (
                first
                if page == 1
                else await self.get_conversation_page(slug, field_id, page)
            )
            if value is None:
                return
            messages = value.messages or []
            for message in reversed(messages) if recent_first else messages:
                # Deleted messages are kept as tombstones with empty content.
                if message.content is None or not message.content.text:
                    continue
                yield message
