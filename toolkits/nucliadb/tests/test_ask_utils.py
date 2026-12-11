from types import SimpleNamespace

import pytest
from nucliadb_models import filters as ndb_filters

from hyperforge_nucliadb.ask_utils import (
    combine_catalog_filter_expressions,
    combine_filter_expressions,
    get_chunk_text,
    spit_by_filter_type,
    split_head_and_tail,
    to_field_filter_expression,
    to_resource_filter_expression,
)


def test_spit_by_filter_type():
    # Using full name
    assert spit_by_filter_type("classification.labels/foo/bar") == (
        "classification.labels",
        "/foo/bar",
    )
    # Using alias
    assert spit_by_filter_type("l/foo/bar") == ("classification.labels", "/foo/bar")
    # Alias should not strip characters from the value (regression test)
    assert spit_by_filter_type("classification.labels/lang/en") == (
        "classification.labels",
        "/lang/en",
    )
    assert spit_by_filter_type("l/lang/en") == ("classification.labels", "/lang/en")
    # Icon filter
    assert spit_by_filter_type("icon/application/pdf") == ("icon", "/application/pdf")
    assert spit_by_filter_type("n/i/application/pdf") == ("icon", "/application/pdf")
    # Language filters
    assert spit_by_filter_type("metadata.language/en") == ("metadata.language", "/en")
    assert spit_by_filter_type("s/p/en") == ("metadata.language", "/en")
    assert spit_by_filter_type("metadata.languages/en") == ("metadata.languages", "/en")
    # Origin tags
    assert spit_by_filter_type("origin.tags/mytag") == ("origin.tags", "/mytag")
    assert spit_by_filter_type("t/mytag") == ("origin.tags", "/mytag")
    # Entities
    assert spit_by_filter_type("entities/person/John") == ("entities", "/person/John")
    assert spit_by_filter_type("e/person/John") == ("entities", "/person/John")
    # No match
    assert spit_by_filter_type("unknown/foo") is None


def test_split_head_and_tail():
    assert split_head_and_tail("/topic/tech") == ("topic", "tech")
    assert split_head_and_tail("topic/sub/tech") == ("topic", "sub/tech")
    assert split_head_and_tail("singleton") == ("singleton", None)


def test_to_field_filter_expression():
    assert to_field_filter_expression("/l/topic/tech") == ndb_filters.Label(
        labelset="topic", label="tech"
    )
    assert to_field_filter_expression("/n/i/application/pdf") == (
        ndb_filters.FieldMimetype(type="application", subtype="pdf")
    )
    assert to_field_filter_expression("/s/p/en") == ndb_filters.Language(
        language="/en", only_primary=True
    )
    assert to_field_filter_expression("/metadata.languages/fr") == ndb_filters.Language(
        language="/fr", only_primary=False
    )
    assert to_field_filter_expression("/origin.tags/release") == ndb_filters.OriginTag(
        tag="/release"
    )
    assert to_field_filter_expression("/origin.path/docs/v2") == ndb_filters.OriginPath(
        prefix="/docs/v2"
    )
    assert to_field_filter_expression(
        "/origin.metadata/team/core"
    ) == ndb_filters.OriginMetadata(field="team", value="core")
    assert to_field_filter_expression("/e/PERSON/Ada") == ndb_filters.Entity(
        subtype="PERSON", value="Ada"
    )
    assert to_field_filter_expression("/field/text/body") == ndb_filters.Field(
        type="text", name="body"
    )
    assert to_field_filter_expression(
        "/generated.data-augmentation/x"
    ) == ndb_filters.Generated(by="data-augmentation")
    # Unhandled alias / invalid prefix returns None
    assert to_field_filter_expression("/u/s/src-1") is None
    assert to_field_filter_expression("/invalid/filter") is None


def test_to_resource_filter_expression():
    assert to_resource_filter_expression("/l/topic/ai") == ndb_filters.Label(
        labelset="topic", label="ai"
    )
    assert to_resource_filter_expression("/icon/application/pdf") == (
        ndb_filters.ResourceMimetype(type="application", subtype="pdf")
    )
    assert to_resource_filter_expression("/s/p/es") == ndb_filters.Language(
        language="/es", only_primary=True
    )
    assert to_resource_filter_expression(
        "/origin.tags/internal"
    ) == ndb_filters.OriginTag(tag="/internal")
    # Entity filters are field-level only, not resource-level
    assert to_resource_filter_expression("/e/PERSON/Ada") is None
    assert to_resource_filter_expression("/unknown/filter") is None


def test_combine_filter_expressions():
    with pytest.raises(ValueError, match="At least one filter expression"):
        combine_filter_expressions([])

    expr_a = ndb_filters.FilterExpression(
        field=ndb_filters.Label(labelset="topic", label="ai")
    )
    assert combine_filter_expressions([expr_a]) is expr_a

    expr_b = ndb_filters.FilterExpression(
        field=ndb_filters.FieldMimetype(type="application", subtype="pdf"),
        paragraph=ndb_filters.Label(labelset="topic", label="science"),
    )
    combined = combine_filter_expressions([expr_a, expr_b], operator="and")
    assert isinstance(combined.field, ndb_filters.And)
    assert len(combined.field.operands) == 2
    assert combined.paragraph == ndb_filters.Label(labelset="topic", label="science")

    expr_or = combine_filter_expressions([expr_a, expr_b], operator="or")
    assert isinstance(expr_or.field, ndb_filters.Or)

    mismatched = ndb_filters.FilterExpression(
        operator="or",
        field=ndb_filters.Label(labelset="topic", label="ml"),
    )
    with pytest.raises(ValueError, match="different operators"):
        combine_filter_expressions([expr_a, mismatched])


def test_combine_catalog_filter_expressions():
    with pytest.raises(ValueError, match="At least one filter expression"):
        combine_catalog_filter_expressions([])

    cat_a = ndb_filters.CatalogFilterExpression(
        resource=ndb_filters.Label(labelset="topic", label="ai")
    )
    assert combine_catalog_filter_expressions([cat_a]) is cat_a

    cat_b = ndb_filters.CatalogFilterExpression(
        resource=ndb_filters.ResourceMimetype(type="application", subtype="pdf")
    )
    merged = combine_catalog_filter_expressions([cat_a, cat_b], operator="and")
    assert isinstance(merged.resource, ndb_filters.And)
    assert len(merged.resource.operands) == 2


def test_get_chunk_text_main_and_augmented_fallback():
    main_chunk_id = "res1/t/body/0-10"
    aug_chunk_id = "res1/t/body/10-20"
    missing_chunk_id = "res1/t/body/20-30"

    ask_resp = SimpleNamespace(
        retrieval_results=SimpleNamespace(
            resources={
                "res1": SimpleNamespace(
                    fields={
                        "/t/body": SimpleNamespace(
                            paragraphs={
                                main_chunk_id: SimpleNamespace(text="Main paragraph")
                            }
                        )
                    }
                )
            }
        ),
        augmented_context=SimpleNamespace(
            paragraphs={aug_chunk_id: SimpleNamespace(text="Augmented paragraph")}
        ),
    )

    assert get_chunk_text(ask_resp, main_chunk_id) == "Main paragraph"  # type: ignore[arg-type]
    assert get_chunk_text(ask_resp, aug_chunk_id) == "Augmented paragraph"  # type: ignore[arg-type]
    assert get_chunk_text(ask_resp, missing_chunk_id) == ""  # type: ignore[arg-type]
