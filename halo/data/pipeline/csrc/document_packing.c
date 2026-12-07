// TRL's best-fit decreasing packing of document_packing.py in one pass: documents by length, longest first and stable;
// each into the open row with the least room that fits it, the oldest such row first, else a new row.
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// sizes[d] (0 to seq) tokens of document d go to the packed rows: values[offsets[d], offsets[d] + raw[d]) and, where
// raw[d] < sizes[d], eos. Fills order (documents row by row), row_docs and row_lens per row and packed (sum of sizes),
// and returns the row count (or -1 on invalid inputs or allocation failure); *n_packed gets the number of documents
// packed (those of nonzero size).
int64_t bfd_pack(const int64_t* sizes, const int64_t* raw, const int64_t* offsets, const int32_t* values, int64_t n,
                 int64_t seq, int32_t eos, int64_t* order, int32_t* row_docs, int32_t* row_lens, int32_t* packed,
                 int64_t* n_packed) {
    if (!n_packed || seq < 1 || seq > INT32_MAX || n < 0) return -1;
    if (n == 0) {
        *n_packed = 0;
        return 0;
    }
    if (!sizes || !raw || !offsets || !order || !row_docs || !row_lens || !packed) return -1;
    for (int64_t d = 0; d < n; ++d) {
        if (sizes[d] < 0 || sizes[d] > seq || raw[d] < 0 || raw[d] > sizes[d] || sizes[d] - raw[d] > 1 ||
            offsets[d] < 0) {
            return -1;
        }
        if (raw[d] > 0 && !values) return -1;
    }

    int64_t words = seq / 64 + 1;
    int64_t* start = calloc((size_t)(seq + 2), sizeof(int64_t));  // a stable counting sort by descending size
    int64_t* sorted = malloc((size_t)(n + 1) * sizeof(int64_t));
    uint64_t* open = calloc((size_t)words, sizeof(uint64_t));
    int64_t* head = malloc((size_t)(seq + 1) * sizeof(int64_t));
    int64_t* tail = malloc((size_t)(seq + 1) * sizeof(int64_t));
    int64_t* next_row = malloc((size_t)(n + 1) * sizeof(int64_t));
    int64_t* first = malloc((size_t)(n + 1) * sizeof(int64_t));
    int64_t* last = malloc((size_t)(n + 1) * sizeof(int64_t));
    int64_t* next_doc = malloc((size_t)(n + 1) * sizeof(int64_t));
    if (!start || !sorted || !open || !head || !tail || !next_row || !first || !last || !next_doc) {
        free(start); free(sorted); free(open); free(head); free(tail);
        free(next_row); free(first); free(last); free(next_doc);
        return -1;
    }

    for (int64_t d = 0; d < n; ++d) ++start[seq - sizes[d]];
    for (int64_t v = 0, s = 0; v <= seq; ++v) { int64_t c = start[v]; start[v] = s; s += c; }
    for (int64_t d = 0; d < n; ++d) sorted[start[seq - sizes[d]]++] = d;
    // Rows with room r queue first-in first-out from head[r]; bit r of `open` marks a nonempty queue.
    int64_t rows = 0, packed_docs = 0;
    for (int64_t k = 0; k < n; ++k) {
        int64_t d = sorted[k], size = sizes[d], w = size >> 6, row, room;
        if (!size) break;
        uint64_t bits = open[w] & (~0ull << (size & 63));
        while (!bits && ++w < words) bits = open[w];
        if (bits) {
            room = w * 64 + __builtin_ctzll(bits);
            row = head[room];
            head[room] = next_row[row];
            if (head[room] < 0) open[room >> 6] &= ~(1ull << (room & 63));
        } else {
            room = seq;
            row = rows++;
            row_docs[row] = row_lens[row] = 0;
            first[row] = -1;
        }
        next_doc[d] = -1;
        if (first[row] < 0) first[row] = d; else next_doc[last[row]] = d;
        last[row] = d;
        ++row_docs[row];
        row_lens[row] += (int32_t)size;
        ++packed_docs;
        int64_t left = room - size;
        if (left) {
            next_row[row] = -1;
            if (open[left >> 6] & (1ull << (left & 63))) next_row[tail[left]] = row;
            else { head[left] = row; open[left >> 6] |= 1ull << (left & 63); }
            tail[left] = row;
        }
    }
    int64_t k = 0, t = 0;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t d = first[r]; d >= 0; d = next_doc[d]) {
            order[k++] = d;
            if (raw[d] > 0) memcpy(packed + t, values + offsets[d], (size_t)raw[d] * sizeof(int32_t));
            if (raw[d] < sizes[d]) packed[t + raw[d]] = eos;
            t += sizes[d];
        }
    *n_packed = packed_docs;
    free(start); free(sorted); free(open); free(head); free(tail);
    free(next_row); free(first); free(last); free(next_doc);
    return rows;
}
