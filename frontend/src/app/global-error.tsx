"use client";

// Replaces the root layout, so none of the app's styles are available here.
export default function GlobalError({ retry }: { error: unknown; retry: () => void }) {
  return (
    <html lang="en">
      <body style={{ fontFamily: "system-ui, sans-serif", padding: "4rem", textAlign: "center" }}>
        <title>ModelBench Cloud</title>
        <h1>ModelBench could not be loaded</h1>
        <button onClick={() => retry()}>Try again</button>
      </body>
    </html>
  );
}
