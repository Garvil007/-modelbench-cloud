// The limits of the API (backend/app/schemas/evaluations.py). Checked here too, so
// a large file is refused at once instead of after the upload.
export const MAX_DATASET_CHARS = 5_000_000;
/** A character takes up to 4 bytes, so a larger file is over the limit for sure. */
const MAX_FILE_BYTES = 4 * MAX_DATASET_CHARS;

export class DatasetFileError extends Error {}

export function checkDatasetLength(text: string): void {
  if (text.length > MAX_DATASET_CHARS) {
    throw new DatasetFileError(
      `The dataset is too large: ${text.length.toLocaleString("en-US")} characters. The limit is ${MAX_DATASET_CHARS.toLocaleString("en-US")}.`
    );
  }
}

export async function readDatasetFile(file: File): Promise<string> {
  if (file.size > MAX_FILE_BYTES) {
    const megabytes = Math.round(file.size / 1024 / 1024);
    throw new DatasetFileError(
      `That file is too large (${megabytes} MB). The limit is ${MAX_DATASET_CHARS.toLocaleString("en-US")} characters.`
    );
  }
  const bytes = await file.arrayBuffer();
  let text: string;
  try {
    // file.text() would silently replace what it cannot read with "\uFFFD".
    text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    throw new DatasetFileError(
      "That file is not UTF-8 text. Save it as UTF-8 and try again."
    );
  }
  checkDatasetLength(text);
  return text;
}
