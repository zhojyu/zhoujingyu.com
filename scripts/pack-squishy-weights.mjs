// node scripts/pack-squishy-weights.mjs (Node with native Float16Array)
import { readFileSync, writeFileSync } from "node:fs";
import { gunzipSync, gzipSync } from "node:zlib";
import {
    packDenseWeights,
    WEIGHT_OFFSETS,
} from "../src/content/papers/nedo/simulation/assets.ts";

const assets = new URL(
    "../src/content/papers/nedo/simulation/assets/",
    import.meta.url,
);
const source = gunzipSync(readFileSync(new URL("weights_9d.nedo", assets)));
const count = source.readUInt32LE(8);
if (
    source.toString("ascii", 0, 4) !== "NEDW" ||
    source.readUInt32LE(4) !== 1 ||
    count !== WEIGHT_OFFSETS.totalParams ||
    source.length !== 20 + 4 * count
) {
    throw new Error("Unexpected 9D checkpoint format");
}
const weights = new Float32Array(source.buffer, source.byteOffset + 20, count);
const half = new Float16Array(packDenseWeights(weights));
const header = Buffer.from(source.subarray(0, 20));
header.writeUInt32LE(2, 4); // FP16, already packed in shader order
writeFileSync(
    new URL("weights_9d_f16.nedo", assets),
    gzipSync(Buffer.concat([header, Buffer.from(half.buffer)]), { level: 9 }),
);
