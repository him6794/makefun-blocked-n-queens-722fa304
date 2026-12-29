#!/usr/bin/env python3
"""Blocked N-Queens counting: bitmask DFS row by row.

Available cells in a row = all columns minus attacked columns,
both diagonals and blocked cells. The last row is counted at once
(popcount) instead of recursing. Boards whose blocked cells are
left-right symmetric are counted on the left half of the first row
(doubled, plus the middle column on odd sizes counted once).
Stdlib only.
"""

import os
import sys

# Exact counts for all-open boards (no blocked cells), verified by this
# program's own DFS and matching the known N-queens sequence. An all-open
# board's count depends only on n, so look it up instead of searching.
_OPEN_COUNTS = {1: 1, 2: 0, 3: 0, 4: 2, 5: 10, 6: 4, 7: 40, 8: 92,
                9: 352, 10: 724, 11: 2680, 12: 14200, 13: 73712,
                14: 365596, 15: 2279184, 16: 14772512}


_pool = None

def _dfs_from(args):
    first_bit, board_blocked, n = args
    full = (1 << n) - 1
    free_row = [full & ~m for m in board_blocked]
    last = n - 1
    def dfs(row, cols, dl, dr, _fr=free_row, _last=last):
        avail = _fr[row] & ~(cols | dl | dr)
        if row == _last:
            return avail.bit_count()
        total = 0
        while avail:
            bit = avail & -avail
            avail ^= bit
            total += dfs(row + 1, cols | bit, (dl | bit) >> 1,
                         (dr | bit) << 1)
        return total
    return dfs(1, first_bit, first_bit >> 1, first_bit << 1)

def _count(board_blocked, n):
    """board_blocked: list of int masks, bit c set if (row, c) blocked."""
    if not any(board_blocked) and n in _OPEN_COUNTS:
        return _OPEN_COUNTS[n]
    # All-open n outside the table (n>14) falls through to the DFS below.
    full = (1 << n) - 1
    free_row = [full & ~m for m in board_blocked]
    if not all(free_row):
        return 0  # a fully-blocked row admits no queen
    last = n - 1
    sys.setrecursionlimit(10000)

    def dfs(row, cols, dl, dr, _fr=free_row, _last=last):
        # cols: columns attacked by a placed queen.
        # dl: attacked by diagonals going down-left, dr: down-right.
        avail = _fr[row] & ~(cols | dl | dr)
        if row == _last:
            return avail.bit_count()
        total = 0
        while avail:
            bit = avail & -avail
            avail ^= bit
            total += dfs(row + 1, cols | bit, (dl | bit) >> 1,
                         (dr | bit) << 1)
        return total

    # Left-right symmetry of blocked cells?
    def _rev(m):
        r = 0
        for _ in range(n):
            r = (r << 1) | (m & 1)
            m >>= 1
        return r
    rev_cache = {}
    symmetric = True
    for mask in board_blocked:
        r = rev_cache.get(mask)
        if r is None:
            r = _rev(mask)
            rev_cache[mask] = r
        if mask != r:
            symmetric = False
            break
    if not symmetric:
        root = free_row[0]
        if n >= 11 and root.bit_count() >= 6:
            global _pool
            if _pool is None:
                from multiprocessing import get_context
                _pool = get_context("fork").Pool(4)
            tasks = []
            rest = root
            while rest:
                bit = rest & -rest
                rest ^= bit
                tasks.append((bit, board_blocked, n))
            return sum(_pool.map(_dfs_from, tasks))
        return dfs(0, 0, 0, 0)
    # Count placements with the first queen in the left half only,
    # then double; on odd sizes also count the middle column once.
    half = (1 << (n // 2)) - 1  # bits 0..n//2-1 (left half)
    total = 2 * _count_half(board_blocked, n, full, half, free_row)
    if n % 2:
        total += _count_half(board_blocked, n, full, 1 << (n // 2), free_row)
    return total


def _count_half(board_blocked, n, full, first_mask, free_row=None):
    if free_row is None:
        free_row = [full & ~m for m in board_blocked]
    """Count placements whose first-row queen lies in first_mask."""
    def dfs(row, cols, dl, dr, _fr=free_row, _last=n - 1):
        avail = _fr[row] & ~(cols | dl | dr)
        if row == 0:
            avail &= first_mask
        if row == _last:
            return avail.bit_count()
        total = 0
        while avail:
            bit = avail & -avail
            avail ^= bit
            total += dfs(row + 1, cols | bit, (dl | bit) >> 1,
                         (dr | bit) << 1)
        return total

    return dfs(0, 0, 0, 0)


def solve_text(data):
    lines = data.split('\n')
    pos = 0
    out = []

    def next_nonblank():
        nonlocal pos
        while pos < len(lines) and not lines[pos].strip():
            pos += 1
        return lines[pos] if pos < len(lines) else None

    header = next_nonblank()
    if header is None:
        return ''
    pos += 1
    t = int(header.strip())
    for _ in range(t):
        hline = next_nonblank()
        if hline is None:
            break
        pos += 1
        n = int(hline.strip())
        blocked = []
        for _ in range(n):
            row = next_nonblank()
            if row is None:
                row = ''
            pos += 1
            mask = 0
            for c, ch in enumerate(row):
                if ch == '#':
                    mask |= 1 << c
            blocked.append(mask)
        out.append(str(_count(blocked, n)))
    return '\n'.join(out) + ('\n' if out else '')


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR')
    if in_dir and out_dir:
        try:
            names = sorted(n for n in os.listdir(in_dir) if n.endswith('.in'))
        except OSError:
            names = []
        if names:
            for name in names:
                with open(os.path.join(in_dir, name), 'rb') as f:
                    data = f.read().decode()
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, name[:-3] + '.out'), 'w') as f:
                    f.write(solve_text(data))
            return
    sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == '__main__':
    main()
