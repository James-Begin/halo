"""Decode independent flat Parquet text pages in parallel with Arrow's existing decoder."""

import mmap
import struct
from collections.abc import Iterator
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq

# Thrift compact types used by the Parquet page headers and projected footer.
_TRUE, _FALSE, _BYTE, _I16, _I32, _I64, _DOUBLE, _BINARY, _LIST, _SET, _MAP, _STRUCT = range(1, 13)
_DATA_PAGE, _DICTIONARY_PAGE = 0, 2
_PLAIN, _PLAIN_DICTIONARY, _RLE, _RLE_DICTIONARY = 0, 2, 3, 8
_CODECS = {"UNCOMPRESSED": 0, "SNAPPY": 1, "GZIP": 2, "BROTLI": 4, "ZSTD": 6}
_DECODE_WINDOW_BYTES = 32 << 20
_MAX_UNCOMPRESSED_WINDOW = 4 * _DECODE_WINDOW_BYTES


class _UnsupportedPages(ValueError):
    """The stock reader must handle this layout."""


class _CompactPageHeader:
    def __init__(self, source: mmap.mmap, limit: int):
        self.source = source
        self.limit = limit

    def byte(self) -> int:
        if self.source.tell() == self.limit:
            raise _UnsupportedPages("incomplete compact header")
        return self.source.read_byte()

    def advance(self, size: int) -> None:
        if size < 0 or self.source.tell() + size > self.limit:
            raise _UnsupportedPages("page range outside column")
        self.source.seek(size, 1)

    def varint(self) -> int:
        value = 0
        for shift in range(0, 70, 7):
            byte = self.byte()
            if shift == 63 and byte > 1:
                break
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise _UnsupportedPages("oversized compact integer")

    def integer(self) -> int:
        value = self.varint()
        return (value >> 1) ^ -(value & 1)

    def fields(self) -> Iterator[tuple[int, int]]:
        field = 0
        while tag := self.byte():
            delta = tag >> 4
            field = field + delta if delta else self.integer()
            yield field, tag & 15

    def skip(self, kind: int, depth: int = 0) -> None:
        if depth == 16:
            raise _UnsupportedPages("nested compact header")
        if kind in (_TRUE, _FALSE):
            return  # struct field boolean value is encoded in its tag
        if kind in (_BYTE, _DOUBLE):
            self.advance(1 if kind == _BYTE else 8)
        elif kind in (_I16, _I32, _I64):
            self.varint()
        elif kind == _BINARY:
            self.advance(self.varint())
        elif kind == _STRUCT:
            for _, inner in self.fields():
                self.skip(inner, depth + 1)
        else:
            # The recognized page layouts use no containers other than structs.
            raise _UnsupportedPages("unsupported compact header field")

    def page(self) -> tuple[int, int, int, int, int]:
        page_type = compressed = uncompressed = rows = encoding = -1
        for field, kind in self.fields():
            if field == 1 and kind == _I32:
                page_type = self.integer()
            elif field == 2 and kind == _I32:
                uncompressed = self.integer()
            elif field == 3 and kind == _I32:
                compressed = self.integer()
            elif field == 5 and kind == _STRUCT:
                for data_field, data_kind in self.fields():
                    if data_field == 1 and data_kind == _I32:
                        rows = self.integer()
                    elif data_field == 2 and data_kind == _I32:
                        encoding = self.integer()
                    else:
                        self.skip(data_kind)
            else:
                self.skip(kind)
        return page_type, compressed, uncompressed, rows, encoding


def _varint(value: int) -> bytes:
    encoded = bytearray()
    while value >= 128:
        encoded.append((value & 127) | 128)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def _uint(value: int) -> bytes:
    return _varint(value << 1)


def _binary(value: bytes) -> bytes:
    return _varint(len(value)) + value


def _list(kind: int, values: list[bytes]) -> bytes:
    size = len(values)
    header = bytes([(size << 4) | kind]) if size < 15 else bytes([240 | kind]) + _varint(size)
    return header + b"".join(values)


def _struct(*fields: tuple[int, int, bytes]) -> bytes:
    encoded = bytearray()
    previous = 0
    for field, kind, value in fields:
        encoded.append(((field - previous) << 4) | kind)
        encoded.extend(value)
        previous = field
    encoded.append(0)
    return bytes(encoded)


@dataclass(frozen=True)
class _PageWindow:
    data_offset: int
    dictionary_offset: int | None
    compressed: int
    uncompressed: int
    rows: int
    codec: int


def _window_bytes(metadata: pq.FileMetaData, leaf: int, windows: int) -> int:
    # Up to one window per decoder, so the first wave decodes the whole file and the first window lands sooner.
    total = sum(metadata.row_group(i).column(leaf).total_compressed_size for i in range(metadata.num_row_groups))
    return min(_DECODE_WINDOW_BYTES, max(1, -(-total // windows)))


def _column_windows(source: mmap.mmap, column, footer_offset: int, rows: int, budget: int) -> Iterator[_PageWindow]:
    codec = _CODECS.get(column.compression)
    if codec is None or column.file_path or column.num_values != rows:
        raise _UnsupportedPages("unsupported column chunk")
    dictionary = column.dictionary_page_offset if column.has_dictionary_page else None
    start = column.data_page_offset if dictionary is None else dictionary
    end = start + column.total_compressed_size
    if not 4 <= start < end <= footer_offset:
        raise _UnsupportedPages("column range outside file")

    source.seek(start)
    reader = _CompactPageHeader(source, end)
    data_offset = column.data_page_offset
    compressed = uncompressed = count = observed = 0
    while (offset := source.tell()) < end:
        page_type, comp, raw, num_rows, encoding = reader.page()
        header = source.tell() - offset
        if raw < 0:
            raise _UnsupportedPages("negative page size")
        reader.advance(comp)
        if page_type == _DICTIONARY_PAGE and offset == dictionary and source.tell() == data_offset:
            pass
        elif page_type == _DATA_PAGE and num_rows > 0 and encoding in (_PLAIN, _PLAIN_DICTIONARY, _RLE_DICTIONARY):
            if encoding != _PLAIN and dictionary is None:
                raise _UnsupportedPages("dictionary page outside its window")
            # Keep dictionary-dependent pages together. Every PLAIN page of a flat column starts a new row.
            if (
                encoding == _PLAIN
                and count
                and (compressed + comp + header > budget or uncompressed + raw + header > _MAX_UNCOMPRESSED_WINDOW)
            ):
                yield _PageWindow(data_offset, dictionary, compressed, uncompressed, count, codec)
                data_offset, dictionary = offset, None
                compressed = uncompressed = count = 0
            count += num_rows
            observed += num_rows
        else:
            raise _UnsupportedPages("unsupported Parquet page")
        compressed += comp + header
        uncompressed += raw + header
        if uncompressed > _MAX_UNCOMPRESSED_WINDOW:
            raise _UnsupportedPages("dictionary or page too large for a single window")
    if observed != rows or source.tell() != end or not count:
        raise _UnsupportedPages("page row counts do not cover the column")
    yield _PageWindow(data_offset, dictionary, compressed, uncompressed, count, codec)


def _row_group(window: _PageWindow, field: bytes) -> bytes:
    # Parquet ColumnMetaData / ColumnChunk / RowGroup; offsets address the original input file.
    fields = [
        (1, _I32, _uint(6)),  # BYTE_ARRAY
        (2, _LIST, _list(_I32, [_uint(e) for e in (_PLAIN, _RLE, _RLE_DICTIONARY, _PLAIN_DICTIONARY)])),
        (3, _LIST, _list(_BINARY, [field])),
        (4, _I32, _uint(window.codec)),
        (5, _I64, _uint(window.rows)),
        (6, _I64, _uint(window.uncompressed)),
        (7, _I64, _uint(window.compressed)),
        (9, _I64, _uint(window.data_offset)),
    ]
    if window.dictionary_offset is not None:
        fields.append((11, _I64, _uint(window.dictionary_offset)))
    chunk = _struct((2, _I64, _uint(0)), (3, _STRUCT, _struct(*fields)))
    return _struct(
        (1, _LIST, _list(_STRUCT, [chunk])),
        (2, _I64, _uint(window.uncompressed)),
        (3, _I64, _uint(window.rows)),
    )


def read_text_page_metadata(path: str, reader: pq.ParquetFile, name: str, workers: int) -> pq.FileMetaData | None:
    """Project a flat text column into independently decodable page windows of every row group, at most about one
    window per worker, without rewriting any pages."""
    if workers < 2 or "." in name:
        return None  # A dotted name can be indistinguishable from a nested leaf in the Parquet schema.
    schema = reader.schema
    leaf = next((i for i in range(len(schema)) if schema.column(i).path == name), None)
    if leaf is None:
        return None
    field = schema.column(leaf)
    if field.max_repetition_level or field.max_definition_level > 1 or field.physical_type != "BYTE_ARRAY":
        return None
    metadata = reader.metadata
    budget = _window_bytes(metadata, leaf, workers)
    try:
        with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as source:
            if source[:4] != b"PAR1" or source[-4:] != b"PAR1":
                return None
            footer_offset = len(source) - 8 - int.from_bytes(source[-8:-4], "little")
            windows = []
            for index in range(metadata.num_row_groups):
                group = metadata.row_group(index)
                windows.extend(_column_windows(source, group.column(leaf), footer_offset, group.num_rows, budget))
    except _UnsupportedPages:
        return None
    if len(windows) < 2:
        return None

    field_name = _binary(name.encode())
    root = _struct((4, _BINARY, _binary(b"schema")), (5, _I32, _uint(1)))
    leaf_schema = _struct(
        (1, _I32, _uint(6)),  # BYTE_ARRAY
        (3, _I32, _uint(field.max_definition_level)),  # REQUIRED or OPTIONAL
        (4, _BINARY, field_name),
        (6, _I32, _uint(0)),  # UTF8
    )
    footer = _struct(
        (1, _I32, _uint(1)),
        (2, _LIST, _list(_STRUCT, [root, leaf_schema])),
        (3, _I64, _uint(metadata.num_rows)),
        (4, _LIST, _list(_STRUCT, [_row_group(window, field_name) for window in windows])),
    )
    return pq.read_metadata(pa.BufferReader(b"PAR1" + footer + struct.pack("<I", len(footer)) + b"PAR1"))


def row_group_windows(metadata: pq.FileMetaData, name: str, workers: int) -> list[list[int]] | None:
    """Consecutive row groups merged up to a decode window of ``name``'s bytes, about one per worker at most, so a file
    of many small row groups is not encoded in as many small calls; ``None`` when one row group alone decodes past a
    window."""
    schema = metadata.schema
    leaf = next(i for i in range(len(schema)) if schema.column(i).path == name)
    budget = _window_bytes(metadata, leaf, workers)
    windows: list[list[int]] = []
    compressed = uncompressed = 0
    for index in range(metadata.num_row_groups):
        column = metadata.row_group(index).column(leaf)
        if column.total_uncompressed_size > _MAX_UNCOMPRESSED_WINDOW:
            return None
        if (
            not windows
            or compressed + column.total_compressed_size > budget
            or uncompressed + column.total_uncompressed_size > _MAX_UNCOMPRESSED_WINDOW
        ):
            windows.append([])
            compressed = uncompressed = 0
        windows[-1].append(index)
        compressed += column.total_compressed_size
        uncompressed += column.total_uncompressed_size
    return windows
