// SEF's patch to UTIF (web/vendor/UTIF.js, unchanged): a TIFF LZW decoder that also reads the LZW that
// libtiff-compatible writers other than Pillow produce (UTIF's own misread tifffile/imagecodecs strips).
// TIFF LZW: codes 9 to 12 bits, most significant bit first, 256 = clear, 257 = end, code width grows one code early.
UTIF.decode._decodeLZW = function (data, off, tgt, toff) {
  var prefix = new Int32Array(4096), suffix = new Uint8Array(4096), len = new Int32Array(4096), first = new Uint8Array(4096);
  for (var i = 0; i < 256; i++) { prefix[i] = -1; suffix[i] = i; len[i] = 1; first[i] = i; }
  var bit = off * 8, end = data.length * 8, width = 9, next = 258, old = -1, o = toff, n = tgt.length;
  function write(code) { // the string for code, written back to front from its last byte
    var k = len[code], c = code;
    for (var j = k - 1; j >= 0; j--) { if (o + j < n) tgt[o + j] = suffix[c]; c = prefix[c]; }
    o += k;
  }
  while (bit + width <= end) {
    var p = bit >>> 3, word = ((data[p] << 16) | ((data[p + 1] | 0) << 8) | (data[p + 2] | 0)) >>> 0;
    var code = (word >>> (24 - (bit & 7) - width)) & ((1 << width) - 1);
    bit += width;
    if (code === 257) break;
    if (code === 256) { width = 9; next = 258; old = -1; continue; }
    if (old === -1) { if (code > 255) break; if (o < n) tgt[o] = code; o++; old = code; continue; }
    var c;
    if (code < next) { write(code); c = first[code]; }
    else if (code === next) { write(old); if (o < n) tgt[o] = first[old]; o++; c = first[old]; }
    else break; // corrupt stream
    if (next < 4096) { prefix[next] = old; suffix[next] = c; len[next] = len[old] + 1; first[next] = first[old]; next++; }
    if (next >= (1 << width) - 1 && width < 12) width++;
    old = code;
    if (o >= n) break;
  }
};
