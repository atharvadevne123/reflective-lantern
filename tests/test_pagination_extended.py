"""Extended tests for pagination module."""

from __future__ import annotations

from app.pagination import (
    CursorPage,
    Page,
    PageInfo,
    cursor_paginate,
    decode_cursor,
    encode_cursor,
    is_last_page,
    last_page_items,
    page_range,
)


def test_page_info_basic() -> None:
    info = PageInfo(total=100, page=1, per_page=10)
    assert info.total_pages == 10
    assert info.has_next is True
    assert info.has_prev is False


def test_page_info_last_page() -> None:
    info = PageInfo(total=25, page=3, per_page=10)
    assert info.has_next is False
    assert info.has_prev is True


def test_page_info_single_page() -> None:
    info = PageInfo(total=5, page=1, per_page=10)
    assert info.total_pages == 1
    assert info.has_next is False
    assert info.has_prev is False


def test_page_item_count() -> None:
    info = PageInfo(total=5, page=1, per_page=10)
    page = Page(items=[1, 2, 3], info=info)
    assert page.item_count == 3


def test_page_range_basic() -> None:
    info = PageInfo(total=100, page=5, per_page=10)
    result = page_range(info, window=3)
    assert 5 in result
    assert len(result) >= 1


def test_page_range_clipped() -> None:
    info = PageInfo(total=50, page=1, per_page=10)
    result = page_range(info, window=3)
    assert 1 in result
    assert min(result) >= 1


def test_last_page_items_exact() -> None:
    assert last_page_items(total=20, per_page=10) == 10


def test_last_page_items_remainder() -> None:
    assert last_page_items(total=25, per_page=10) == 5


def test_is_last_page_true() -> None:
    assert is_last_page(page=3, total_pages=3) is True


def test_is_last_page_false() -> None:
    assert is_last_page(page=2, total_pages=3) is False


def test_encode_decode_cursor_roundtrip() -> None:
    cursor = encode_cursor({"id": 42, "ts": "2026-01-01"})
    decoded = decode_cursor(cursor)
    assert decoded["id"] == 42
    assert decoded["ts"] == "2026-01-01"


def test_encode_cursor_base64() -> None:
    cursor = encode_cursor({"offset": 10})
    import base64

    decoded_bytes = base64.urlsafe_b64decode(cursor + "==")
    assert b"offset" in decoded_bytes


def test_cursor_paginate_basic() -> None:
    items = list(range(100))
    result = cursor_paginate(items, cursor=None, per_page=10)
    assert isinstance(result, CursorPage)
    assert len(result.items) == 10


def test_cursor_paginate_with_cursor() -> None:
    items = list(range(50))
    first = cursor_paginate(items, cursor=None, per_page=5)
    assert first.next_cursor is not None
    second = cursor_paginate(items, cursor=first.next_cursor, per_page=5)
    assert second.items[0] != first.items[0]
