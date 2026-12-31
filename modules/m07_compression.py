"""Module 7: Nén không mất mát RLE, Huffman, LZW và giải nén."""
import heapq
import struct

import numpy as np

HEAD = "<IIB"  # cao, rộng, tham số phụ


def rle_encode(img):
    """Ảnh nhị phân 0/255: bit đầu + các độ dài loạt (mã độ dài thay đổi)."""
    bits = (img.ravel() > 0).astype(np.int8)
    cuts = np.concatenate(([0], np.nonzero(np.diff(bits))[0] + 1, [bits.size]))
    body = bytearray()
    for n in np.diff(cuts).tolist():
        while n >= 128:
            body.append((n & 127) | 128)
            n >>= 7
        body.append(n)
    return struct.pack(HEAD, *img.shape, int(bits[0])) + bytes(body)


def rle_decode(data):
    h, w, val = struct.unpack_from(HEAD, data)
    out, n, shift = [], 0, 0
    for b in data[struct.calcsize(HEAD):]:
        n |= (b & 127) << shift
        if b & 128:
            shift += 7
            continue
        out.append(np.full(n, val * 255, np.uint8))
        val ^= 1
        n, shift = 0, 0
    return np.concatenate(out).reshape(h, w)


def code_lengths(freq):
    heap = [(int(f), i, [i]) for i, f in enumerate(freq) if f]
    length = [0] * 256
    if len(heap) == 1:
        length[heap[0][1]] = 1
    heapq.heapify(heap)
    tie = 256
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        for s in a[2] + b[2]:
            length[s] += 1
        heapq.heappush(heap, (a[0] + b[0], tie, a[2] + b[2]))
        tie += 1
    return length


def canonical(length):
    """Mã Huffman chính tắc: chỉ cần lưu độ dài mã của 256 ký hiệu."""
    codes, code, prev = {}, 0, 0
    for n, s in sorted((n, s) for s, n in enumerate(length) if n):
        code <<= n - prev
        codes[s] = format(code, f"0{n}b")
        code += 1
        prev = n
    return codes


def huffman_encode(img):
    flat = img.ravel()
    length = code_lengths(np.bincount(flat, minlength=256))
    codes = canonical(length)
    bits = "".join(codes[v] for v in flat.tolist())
    pad = -len(bits) % 8
    body = int(bits + "0" * pad, 2).to_bytes((len(bits) + pad) // 8, "big")
    return struct.pack(HEAD, *img.shape, pad) + bytes(length) + body


def huffman_decode(data):
    h, w, pad = struct.unpack_from(HEAD, data)
    k = struct.calcsize(HEAD)
    inv = {c: s for s, c in canonical(list(data[k:k + 256])).items()}
    body = data[k + 256:]
    bits = bin(int.from_bytes(body, "big"))[2:].zfill(len(body) * 8)
    out, cur = [], ""
    for b in bits[:len(bits) - pad]:
        cur += b
        if cur in inv:
            out.append(inv[cur])
            cur = ""
    return np.array(out, np.uint8).reshape(h, w)


def lzw_encode(img):
    table = {bytes([i]): i for i in range(256)}
    w, codes = b"", []
    for v in img.tobytes():
        wc = w + bytes([v])
        if wc in table:
            w = wc
        else:
            codes.append(table[w])
            table[wc] = len(table)
            w = bytes([v])
    codes.append(table[w])
    width = max(codes).bit_length() or 1
    bits = "".join(format(c, f"0{width}b") for c in codes)
    bits += "0" * (-len(bits) % 8)
    body = int(bits, 2).to_bytes(len(bits) // 8, "big")
    return struct.pack(HEAD, *img.shape, width) + struct.pack("<I", len(codes)) + body


def lzw_decode(data):
    h, w, width = struct.unpack_from(HEAD, data)
    k = struct.calcsize(HEAD)
    (count,) = struct.unpack_from("<I", data, k)
    body = data[k + 4:]
    bits = bin(int.from_bytes(body, "big"))[2:].zfill(len(body) * 8)
    codes = [int(bits[i * width:(i + 1) * width], 2) for i in range(count)]
    table = [bytes([i]) for i in range(256)]
    prev = table[codes[0]]
    out = [prev]
    for c in codes[1:]:
        entry = table[c] if c < len(table) else prev + prev[:1]
        out.append(entry)
        table.append(prev + entry[:1])
        prev = entry
    return np.frombuffer(b"".join(out), np.uint8).reshape(h, w)


def ratios(original, packed):
    cr = original / packed
    return {"bytes": packed, "Cr": cr, "Dr": 1 - 1 / cr}


def run(sharp, edges, mask, out):
    gray_options = {b"H": huffman_encode(sharp), b"L": lzw_encode(sharp)}
    best = min(gray_options, key=lambda t: len(gray_options[t]))
    blocks = [(best, gray_options[best], sharp),
              (b"R", rle_encode(edges), edges), (b"R", rle_encode(mask), mask)]
    archive = b"".join(t + struct.pack("<I", len(d)) + d for t, d, _ in blocks)
    path = out / "07_archive.bin"
    path.write_bytes(archive)

    # đọc lại từ file và kiểm chứng
    raw, pos, decoded = path.read_bytes(), 0, []
    dec = {b"H": huffman_decode, b"L": lzw_decode, b"R": rle_decode}
    while pos < len(raw):
        tag = raw[pos:pos + 1]
        (n,) = struct.unpack_from("<I", raw, pos + 1)
        decoded.append(dec[tag](raw[pos + 5:pos + 5 + n]))
        pos += 5 + n
    ok = all(np.array_equal(src, d) for (_, _, src), d in zip(blocks, decoded))
    assert ok and len(decoded) == 3, "Giải nén không khớp!"

    return {"xam_Huffman": ratios(sharp.size, len(gray_options[b"H"])),
            "xam_LZW": ratios(sharp.size, len(gray_options[b"L"])),
            "bien_RLE": ratios(edges.size, len(blocks[1][1])),
            "matna_RLE": ratios(mask.size, len(blocks[2][1])),
            "archive": ratios(sharp.size + edges.size + mask.size, len(archive)),
            "khop": bool(ok)}


def self_test():
    a = np.array([[5, 5, 5, 9], [9, 5, 5, 5]], np.uint8)
    assert np.array_equal(huffman_decode(huffman_encode(a)), a)
    assert np.array_equal(lzw_decode(lzw_encode(a)), a)
    b = np.where(a > 5, 255, 0).astype(np.uint8)
    assert np.array_equal(rle_decode(rle_encode(b)), b)
    z = np.zeros((300, 300), np.uint8)
    for enc, dec in ((rle_encode, rle_decode), (huffman_encode, huffman_decode),
                     (lzw_encode, lzw_decode)):
        assert np.array_equal(dec(enc(z)), z)
