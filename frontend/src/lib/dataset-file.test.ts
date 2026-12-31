import { expect, it } from "vitest";
import { checkDatasetLength, MAX_DATASET_CHARS, readDatasetFile } from "./dataset-file";

function file(content: BlobPart, size?: number): File {
  const result = new File([content], "data.jsonl");
  if (size !== undefined) Object.defineProperty(result, "size", { value: size });
  return result;
}

it("reads UTF-8", async () => {
  await expect(readDatasetFile(file('{"prompt": "Größe?"}'))).resolves.toBe(
    '{"prompt": "Größe?"}'
  );
});

it("refuses text in another encoding instead of changing it", async () => {
  const latin1 = new Uint8Array([0x22, 0x47, 0x72, 0xf6, 0xdf, 0x65, 0x22]);
  await expect(readDatasetFile(file(latin1))).rejects.toThrow(/UTF-8/);
});

it("refuses a huge file without reading it", async () => {
  const huge = file("", 900 * 1024 * 1024);
  huge.arrayBuffer = () => Promise.reject(new Error("was read"));
  await expect(readDatasetFile(huge)).rejects.toThrow(/900 MB/);
});

it("accepts exactly the limit", () => {
  expect(() => checkDatasetLength("x".repeat(MAX_DATASET_CHARS))).not.toThrow();
  expect(() => checkDatasetLength("x".repeat(MAX_DATASET_CHARS + 1))).toThrow(
    /too large/
  );
});
