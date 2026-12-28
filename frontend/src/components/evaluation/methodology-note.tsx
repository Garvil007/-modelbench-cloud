export function MethodologyNote() {
  return (
    <details className="rounded-lg border p-4 text-sm">
      <summary className="cursor-pointer font-medium">How to read these results</summary>
      <ul className="mt-3 flex list-disc flex-col gap-2 pl-5 text-muted-foreground">
        <li>
          An example passes or fails only on checks with a definite answer: exact match,
          valid structure and a non-empty response. Everything else is &ldquo;no check
          applies&rdquo;.
        </li>
        <li>
          Semantic similarity measures whether two texts are about the same thing.
          &ldquo;Air scatters blue light more than red&rdquo; and &ldquo;air scatters red
          light more than blue&rdquo; score as nearly identical, so a high score is not
          proof of a correct answer.
        </li>
        <li>
          ROUGE-L counts shared words in order. A correct answer in different words scores
          low.
        </li>
        <li>
          Consistency measures whether repeated answers agree. A model can be consistently
          wrong.
        </li>
        <li>
          A judge score is another model&apos;s opinion and has not been checked against
          human ratings here. It is never used to call one run better than another.
        </li>
        <li>
          A comparison is only as good as its dataset. A handful of examples can reveal a
          large regression, but can&apos;t rule out a small one.
        </li>
      </ul>
    </details>
  );
}
